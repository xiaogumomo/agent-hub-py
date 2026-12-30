"""FastAPI 应用主入口：路由注册、Pydantic 自动校验、常量时间鉴权、SSE 流式转发与 LangGraph Agent 接口。"""

import hmac
import json
import os
from collections.abc import AsyncIterator, Callable
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.schemas import (
    AgentRunRequest,
    AgentRunResponse,
    ChatEchoResponse,
    ChatRequest,
    HealthResponse,
)
from app.sse_client import stream_llm_deltas

app = FastAPI(title="agent-hub-py", version="0.1.0")


def verify_api_key(authorization: str | None = Header(default=None)) -> str:
    """Bearer Token 鉴权依赖函数（使用 hmac.compare_digest 常量时间比对防时序攻击）。"""
    expected = os.getenv("API_KEY","dev-secret-key")
    if authorization is  None or not authorization.startswith("Bearer "):   
        raise HTTPException(status_code=401,detail="Unauthorized")
    token = authorization[7:].strip()
    if not token or not hmac.compare_digest(token,expected):   
        raise HTTPException(status_code=401,detail="Unauthorized")
    return token 
        

@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """服务健康检查接口。"""
    return HealthResponse(
        status="ok",
        service="agent-hub-py",
        version="0.1.0"
    )

   


@app.post("/v1/chat/echo", response_model=ChatEchoResponse)
async def chat_echo(req: ChatRequest) -> ChatEchoResponse:
    """聊天入参校验与回显接口。"""
    user_message = [
        m for m in req.messages 
        if m.role == 'user'
    ]

    if not user_message :   
        raise HTTPException(status_code=400,detail="至少需要一条 user 消息")
    last_user_content = user_message[-1].content
    return ChatEchoResponse(model=req.model,temperature=req.temperature,max_steps=req.max_steps,last_user_content=last_user_content,message_count=len(req.messages))


@app.get("/v1/secure/ping")
async def secure_ping(_token: str = Depends(verify_api_key)) -> dict[str, object]:
    """受 Bearer Token 鉴权保护的探测接口。"""
    return {
        "ok": True,
        "message": "pong",
    }


# ==================== SSE 流式对话路由与断连取消 ====================


def get_delta_stream() -> Callable[[ChatRequest], AsyncIterator[str]]:
    """提供默认上游 LLM 流工厂（方便测试用 app.dependency_overrides 注入假流）。"""

    async def _default_stream(req: ChatRequest) -> AsyncIterator[str]:
        api_key = os.getenv("DEEPSEEK_API_KEY", "")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY 未配置")
        msgs = [m.model_dump() for m in req.messages]
        async for delta in stream_llm_deltas(
            base_url=base_url,
            api_key=api_key,
            model=req.model,
            messages=msgs,
            temperature=req.temperature,
        ):
            yield delta

    return _default_stream


@app.post("/v1/chat/stream")
async def chat_stream(
    req: ChatRequest,
    request: Request,
    stream_fn: Callable[[ChatRequest], AsyncIterator[str]] = Depends(get_delta_stream),
) -> StreamingResponse:
    """SSE 流式对话接口：支持客户端断连实时停止拉取与异常脱敏输出。"""
    async def event_generator() -> AsyncIterator[str]:   
        try:    
            async  for text in stream_fn(req):   
                if await request.is_disconnected():   
                    return 
                yield f"event: delta\ndata: {json.dumps({'content':text},ensure_ascii=False)}\n\n"
            yield f"event: done\ndata: {json.dumps({"ok":True})}\n\n"
        except Exception:       
            yield f"event: error\ndata: {json.dumps({"message":'上游模型服务暂时不可用'},ensure_ascii=False)}\n\n"
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache","X-Accel-Buffering":'no'},
    )


# ==================== LangGraph 受控 Agent 执行路由 ====================


def get_agent_graph():
    """提供编译好的 LangGraph 实例（测试可通过 app.dependency_overrides 注入假图或定制图）。"""
    raise RuntimeError("请配置真实 LLM 依赖或在测试中覆盖 get_agent_graph")


@app.post("/v1/agent/run", response_model=AgentRunResponse)
async def run_agent(
    req: AgentRunRequest,
    graph=Depends(get_agent_graph),
) -> AgentRunResponse:
    """运行受控 LangGraph Agent（支持工具循环与高风险写操作人工审批拦截）。"""
    initial_state = {
        "messages" : [{"role":"user", "content": req.prompt}],
        "steps": 0,
        "max_steps": req.max_steps,
        "final_answer" : "",
        "needs_human_approval": False,
        "pending_tool_names": [],
    }  
    out = await graph.ainvoke(initial_state)
    return AgentRunResponse(
        answer=out["final_answer"],
        steps = out["steps"],
        needs_human_approval=out["needs_human_approval"],
        pending_tool_names=out["pending_tool_names"],
    )
    

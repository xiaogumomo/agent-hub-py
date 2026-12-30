"""
自动化验收测试：FastAPI POST /v1/agent/run 端到端驱动正牌 LangGraph 状态图。
运行命令：uv run pytest
"""

from typing import Any
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from app.agent_tools import AgentTool, ToolRegistry
from app.langgraph_agent import build_agent_graph
from app.main import app, get_agent_graph


class PriceArgs(BaseModel):
    sku: str = Field(min_length=1)


class OrderArgs(BaseModel):
    sku: str = Field(min_length=1)
    amount: float = Field(gt=0)


def test_agent_run_route_validation_422():
    """1. 非法入参（空 prompt 或越界 max_steps）自动被 Pydantic 拦成 422。"""
    app.dependency_overrides[get_agent_graph] = lambda: None
    client = TestClient(app)
    try:
        assert client.post("/v1/agent/run", json={"prompt": ""}).status_code == 422
        assert (
            client.post("/v1/agent/run", json={"prompt": "查报价", "max_steps": 0}).status_code
            == 422
        )
    finally:
        app.dependency_overrides.clear()


def test_agent_run_route_end_to_end_query_and_approval():
    """2. 端到端驱动真实 LangGraph：普通查询完成闭环 + 高风险下单触发人工审批拦截。"""
    registry = ToolRegistry()

    async def query_price(args: PriceArgs) -> dict[str, Any]:
        return {"sku": args.sku, "price": 268.0}

    async def create_order(args: OrderArgs) -> dict[str, Any]:
        return {"order_id": "ORD-999", "amount": args.amount}

    registry.register(
        AgentTool(name="query_price", description="查价", args_model=PriceArgs, handler=query_price)
    )
    registry.register(
        AgentTool(name="create_order", description="下单", args_model=OrderArgs, handler=create_order)
    )

    async def smart_llm(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
        first_user = messages[0]["content"]
        if "下单" in first_user:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_buy",
                        "type": "function",
                        "function": {"name": "create_order", "arguments": '{"sku": "SKU-01", "amount": 50000}'},
                    }
                ],
            }
        if messages[-1]["role"] == "tool":
            return {"content": "SKU-01 当前报价 268 元。", "tool_calls": []}
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_q",
                    "type": "function",
                    "function": {"name": "query_price", "arguments": '{"sku": "SKU-01"}'},
                }
            ],
        }

    compiled_graph = build_agent_graph(
        registry=registry,
        llm_call=smart_llm,
        high_risk_tools={"create_order"},
    )
    app.dependency_overrides[get_agent_graph] = lambda: compiled_graph
    client = TestClient(app)
    try:
        # 场景 A：普通查报价闭环
        r1 = client.post("/v1/agent/run", json={"prompt": "查一下 SKU-01 报价"})
        assert r1.status_code == 200
        assert r1.json() == {
            "answer": "SKU-01 当前报价 268 元。",
            "steps": 2,
            "needs_human_approval": False,
            "pending_tool_names": [],
        }

        # 场景 B：高风险 5 万块采购单被人工审批节点拦下
        r2 = client.post("/v1/agent/run", json={"prompt": "立刻帮我下单 5 万块"})
        assert r2.status_code == 200
        body = r2.json()
        assert body["needs_human_approval"] is True
        assert body["pending_tool_names"] == ["create_order"]
        assert "人工审批" in body["answer"]
    finally:
        app.dependency_overrides.clear()

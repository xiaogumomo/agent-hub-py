# agent-hub-py

> **Python 3.12 + FastAPI + Pydantic v2 + LangGraph 双栈 AI Agent 服务网关**  
> 作为主项目 [`agent-hub`](https://github.com/xiaogumomo/agent-hub)（Node.js / TypeScript）的 Python 异步工程同构实现，覆盖声明式参数校验、常量时间鉴权、原生增量 UTF-8 SSE 流式解析与客户端断连止损、Pydantic 自动派生工具 Schema、受控 ReAct 循环以及基于 **LangGraph `StateGraph`** 的高风险写操作人工审批（Human-in-the-loop）拦截，配套 **18 项 `pytest` 自动化测试全绿**。

---

## 核心工程特性

- **FastAPI + Pydantic v2 声明式接口与安全边界**
  - 基于 Pydantic v2 `BaseModel` / `Field` / `Literal` 强类型约束对话入参（保留合法低温度 `temperature=0.0`，越界或非法入参自动拦截返回 `422`）；
  - 通过 FastAPI `Depends` 依赖注入封装 Bearer Token 鉴权，底层采用 `hmac.compare_digest` 常量时间比对防范时序攻击。
- **原生异步 SSE 流式网关与断连取消**
  - 基于标准库 `codecs.getincrementaldecoder("utf-8")` 实现抗多字节中文汉字跨包劈断、TCP 粘包/半包与 CRLF 归一化的 SSE 帧解析器；
  - 基于 `httpx.AsyncClient` 流式请求上游 OpenAI / DeepSeek 兼容接口，FastAPI `StreamingResponse` 配合 `await request.is_disconnected()` 在客户端中途断连时立即终止拉取止损 Token，异常统一脱敏为 `event: error` 不泄露内部细节。
- **Pydantic 工具注册中心与受控 ReAct 循环**
  - `ToolRegistry` 通过 `model_json_schema()` 自动导出 OpenAI `tools` 定义，通过 `model_validate()` 执行运行期强校验；
  - 未知工具、坏 JSON、参数校验失败以及 `asyncio.wait_for` 单工具超时均不导致服务崩溃，统一包装为 `{"ok": False, "error": ...}` 走 `role: "tool"` 回喂模型自纠；
  - 内置并发交错 `tool_calls` 按 `index` 分桶升序拼装器与 `max_steps` 步数熔断。
- **LangGraph `StateGraph` 编排与 Human-in-the-loop 人工审批**
  - 基于 `langgraph` 构建包含 `agent` / `tools` / `approval` 三节点的有向循环状态图，使用 `Annotated[list[dict], operator.add]` 归约器维护对话状态；
  - 通过 `add_conditional_edges` 在每次模型决策后路由：普通查询工具走 `tools -> agent` 闭环，步数达上限熔断走 `END`，命中高风险写工具（如大额下单/退款）直接拦截切入 `approval` 人工审批节点，绝不自动执行高风险变更，并已端到端接入 `POST /v1/agent/run`。

---

## 系统架构

```mermaid
flowchart LR
    Client["HTTP / SSE 客户端"] --> API["FastAPI + Pydantic v2\n自动校验 + Depends hmac 鉴权"]
    API --> Stream["POST /v1/chat/stream\nStreamingResponse + is_disconnected()"]
    API --> Agent["POST /v1/agent/run\nLangGraph CompiledStateGraph"]
    Stream --> Httpx["httpx.AsyncClient\n增量 UTF-8 SSE 解析"]
    Agent --> GraphAgent["agent_node\nLLM 推理决策"]
    GraphAgent -->|"普通工具"| GraphTools["tool_node\nToolRegistry + wait_for 超时自纠"]
    GraphTools --> GraphAgent
    GraphAgent -->|"高风险写工具"| GraphApproval["approval_node\nHuman-in-the-loop 审批拦截"]
    GraphAgent -->|"无工具 / max_steps 熔断"| EndNode["END"]
```

---

## 快速启动与测试（基于 `uv`）

```bash
# 1. 安装依赖（自动创建 .venv）
uv sync

# 2. 运行全量 18 项自动化测试
uv run pytest

# 3. 启动本地 FastAPI 开发服务（自带 /docs Swagger 交互文档）
uv run uvicorn app.main:app --reload --port 8000
```

---

## 项目目录结构

```text
app/
├── schemas.py          # Pydantic v2 请求与响应模型定义
├── sse_client.py       # 增量 UTF-8 SSE 解析器与 httpx 异步流式客户端
├── agent_tools.py      # ToolRegistry（model_json_schema + model_validate + 超时熔断）
├── agent_loop.py       # 并发 tool_calls 分桶拼装与原生受控 ReAct 循环
├── langgraph_agent.py  # LangGraph StateGraph + 条件边路由 + Human-in-the-loop 审批拦截
└── main.py             # FastAPI 应用入口与全部业务路由
tests/
├── conftest.py         # anyio asyncio 测试后端配置
├── test_api.py         # 健康检查、Pydantic 422 校验、temperature=0 与 Bearer 鉴权测试
├── test_sse.py         # UTF-8 汉字劈断、httpx MockTransport 与 SSE 异常脱敏测试
├── test_agent_loop.py  # ToolRegistry 容错超时、并发分桶拼装与 ReAct 自纠熔断测试
├── test_langgraph.py   # LangGraph 状态图循环、高风险拦截与步数熔断测试
└── test_agent_route.py # POST /v1/agent/run 端到端集成测试
```

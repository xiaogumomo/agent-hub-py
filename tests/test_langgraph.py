"""
自动化验收测试：正牌 LangGraph StateGraph + 工具循环 + 高风险人工审批拦截 + 步数熔断。
运行命令：uv run pytest
"""

import json
from typing import Any
from pydantic import BaseModel, Field
import pytest

from app.agent_tools import AgentTool, ToolRegistry
from app.langgraph_agent import build_agent_graph


class QueryArgs(BaseModel):
    sku: str = Field(min_length=1)


class OrderArgs(BaseModel):
    sku: str = Field(min_length=1)
    amount: float = Field(gt=0)


def _initial_state(user_text: str, max_steps: int = 5) -> dict[str, Any]:
    return {
        "messages": [{"role": "user", "content": user_text}],
        "steps": 0,
        "max_steps": max_steps,
        "final_answer": "",
        "needs_human_approval": False,
        "pending_tool_names": [],
    }


@pytest.mark.anyio
async def test_langgraph_two_step_react_loop():
    """1. 普通查询工具走 agent -> tools -> agent -> END 完整状态图闭环。"""
    registry = ToolRegistry()

    async def query_price(args: QueryArgs) -> dict[str, Any]:
        return {"sku": args.sku, "price": 199.0}

    registry.register(
        AgentTool(name="query_price", description="查商品报价", args_model=QueryArgs, handler=query_price)
    )

    calls = 0

    async def fake_llm(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "query_price", "arguments": '{"sku": "SKU-889"}'},
                    }
                ],
            }
        # 验证第 2 轮已收到 tool 回喂结果
        assert messages[-1]["role"] == "tool"
        assert json.loads(messages[-1]["content"]) == {"ok": True, "data": {"sku": "SKU-889", "price": 199.0}}
        return {"content": "SKU-889 当前报价为 199 元。", "tool_calls": []}

    graph = build_agent_graph(registry=registry, llm_call=fake_llm, high_risk_tools={"create_order"})
    out = await graph.ainvoke(_initial_state("帮我查 SKU-889 报价"))

    assert out["steps"] == 2
    assert out["needs_human_approval"] is False
    assert "199" in out["final_answer"]


@pytest.mark.anyio
async def test_langgraph_human_in_the_loop_blocks_high_risk_tool():
    """2. 命中高风险写工具时路由切至 approval 节点拦截，绝不自动执行 handler！"""
    registry = ToolRegistry()
    executed = False

    async def create_order(args: OrderArgs) -> dict[str, Any]:
        nonlocal executed
        executed = True
        return {"order_id": "ORD-001", "amount": args.amount}

    registry.register(
        AgentTool(name="create_order", description="创建采购单", args_model=OrderArgs, handler=create_order)
    )

    async def llm_wants_order(_m: list[dict[str, Any]], _t: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_order",
                    "type": "function",
                    "function": {"name": "create_order", "arguments": '{"sku": "SKU-889", "amount": 50000}'},
                }
            ],
        }

    graph = build_agent_graph(registry=registry, llm_call=llm_wants_order, high_risk_tools={"create_order"})
    out = await graph.ainvoke(_initial_state("直接帮我下 5 万块采购单"))

    assert executed is False
    assert out["needs_human_approval"] is True
    assert out["pending_tool_names"] == ["create_order"]
    assert "人工审批" in out["final_answer"]


@pytest.mark.anyio
async def test_langgraph_max_steps_guard():
    """3. 模型死循环调普通工具时，条件边触发 max_steps 熔断直接走 END。"""
    registry = ToolRegistry()

    async def query_price(args: QueryArgs) -> dict[str, Any]:
        return {"sku": args.sku}

    registry.register(
        AgentTool(name="query_price", description="查价", args_model=QueryArgs, handler=query_price)
    )

    async def infinite_llm(_m: list[dict[str, Any]], _t: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_loop",
                    "type": "function",
                    "function": {"name": "query_price", "arguments": '{"sku": "X"}'},
                }
            ],
        }

    graph = build_agent_graph(registry=registry, llm_call=infinite_llm)
    out = await graph.ainvoke(_initial_state("死循环测试", max_steps=2))

    assert out["steps"] == 2
    assert out["needs_human_approval"] is False
    assert out["final_answer"] == ""

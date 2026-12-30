"""
自动化验收测试：ToolRegistry + 并发 tool_calls 拼装 + 受控 ReAct 自纠与熔断。
运行命令：uv run pytest
"""

import asyncio
import json
from typing import Any
from pydantic import BaseModel, Field
import pytest

from app.agent_loop import assemble_tool_calls, run_agent_loop
from app.agent_tools import AgentTool, ToolRegistry


class SearchArgs(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


@pytest.mark.anyio
async def test_tool_registry_schema_and_safe_execution():
    """1. 自动派生 JSON Schema，并优雅拦截未知工具/坏 JSON/参数非法/超时不崩溃。"""
    registry = ToolRegistry()

    async def slow_handler(args: SearchArgs) -> dict[str, Any]:
        if args.query == "hang":
            await asyncio.sleep(0.2)
        return {"hits": [f"doc:{args.query}"]}

    tool = AgentTool(
        name="search_kb",
        description="检索企业知识库",
        args_model=SearchArgs,
        handler=slow_handler,
    )
    registry.register(tool)

    # 重名注册抛 ValueError
    with pytest.raises(ValueError):
        registry.register(tool)

    # 自动导出 OpenAI tools Schema
    exported = registry.to_openai_tools()
    assert len(exported) == 1
    assert exported[0]["type"] == "function"
    assert exported[0]["function"]["name"] == "search_kb"
    assert "query" in exported[0]["function"]["parameters"]["properties"]

    # 未知工具 / 坏 JSON / 参数校验失败 / 超时均返回 ok=False 不崩溃
    r_unknown = await registry.execute("no_such_tool", "{}")
    assert r_unknown["ok"] is False

    r_bad_json = await registry.execute("search_kb", "{bad json")
    assert r_bad_json["ok"] is False

    r_invalid = await registry.execute("search_kb", json.dumps({"query": "", "top_k": 99}))
    assert r_invalid["ok"] is False

    r_timeout = await registry.execute(
        "search_kb", json.dumps({"query": "hang"}), timeout_sec=0.03
    )
    assert r_timeout["ok"] is False
    assert "timed out" in r_timeout["error"]

    # 正常执行成功
    r_ok = await registry.execute("search_kb", json.dumps({"query": "ERR_42P01"}))
    assert r_ok == {"ok": True, "data": {"hits": ["doc:ERR_42P01"]}}


def test_assemble_tool_calls_interleaved_and_sorted():
    """2. 多个并发 tool_calls 碎片交错到达时按 index 升序拼装不串台。"""
    chunks = [
        {"index": 1, "id": "call_b", "function": {"name": "get_weather", "arguments": '{"city":'}},
        {"index": 0, "id": "call_a", "function": {"name": "search_kb", "arguments": '{"q":'}},
        {"index": 1, "function": {"arguments": '"杭州"}'}},
        {"index": 0, "function": {"arguments": '"SKU-01"}'}},
    ]
    assembled = assemble_tool_calls(chunks)
    assert assembled == [
        {
            "id": "call_a",
            "type": "function",
            "function": {"name": "search_kb", "arguments": '{"q":"SKU-01"}'},
        },
        {
            "id": "call_b",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"杭州"}'},
        },
    ]

    with pytest.raises(ValueError):
        assemble_tool_calls([{"index": -1}])


@pytest.mark.anyio
async def test_run_agent_loop_two_step_react_and_self_correction():
    """3. 模型第 1 步传错参数 -> role=tool 回喂错误 -> 第 2 步自纠成功 -> 第 3 步总结回答。"""
    registry = ToolRegistry()

    async def search_handler(args: SearchArgs) -> dict[str, Any]:
        return {"found": f"命中 {args.query}"}

    registry.register(
        AgentTool(
            name="search_kb",
            description="查知识库",
            args_model=SearchArgs,
            handler=search_handler,
        )
    )

    calls = 0

    async def fake_llm(history: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            # 故意传空 query 触发 Pydantic 报错
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "search_kb", "arguments": '{"query": ""}'},
                    }
                ],
            }
        if calls == 2:
            # 验证上一轮错误已走 role="tool" 回喂
            last_msg = history[-1]
            assert last_msg["role"] == "tool"
            assert last_msg["tool_call_id"] == "call_1"
            assert json.loads(last_msg["content"])["ok"] is False
            # 模型自纠重调
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "search_kb", "arguments": '{"query": "ERR_42P01"}'},
                    }
                ],
            }
        return {"content": "已查明 ERR_42P01 是表不存在错误。", "tool_calls": []}

    result = await run_agent_loop(
        messages=[{"role": "user", "content": "查一下 ERR_42P01"}],
        registry=registry,
        llm_call=fake_llm,
        max_steps=5,
    )
    assert result["stopped_by_max_steps"] is False
    assert result["steps"] == 3
    assert "ERR_42P01" in result["answer"]


@pytest.mark.anyio
async def test_run_agent_loop_max_steps_guard():
    """4. 模型死循环调工具时触发 max_steps 熔断，非法 max_steps 抛 ValueError。"""
    registry = ToolRegistry()

    async def noop(args: SearchArgs) -> str:
        return args.query

    registry.register(
        AgentTool(name="search_kb", description="查库", args_model=SearchArgs, handler=noop)
    )

    with pytest.raises(ValueError):
        await run_agent_loop(
            messages=[{"role": "user", "content": "hi"}],
            registry=registry,
            llm_call=lambda _h, _t: asyncio.sleep(0),  # type: ignore[arg-type]
            max_steps=0,
        )

    async def infinite_llm(_h: list[dict[str, Any]], _t: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_loop",
                    "type": "function",
                    "function": {"name": "search_kb", "arguments": '{"query": "again"}'},
                }
            ],
        }

    result = await run_agent_loop(
        messages=[{"role": "user", "content": "死循环测试"}],
        registry=registry,
        llm_call=infinite_llm,
        max_steps=2,
    )
    assert result["stopped_by_max_steps"] is True
    assert result["steps"] == 2

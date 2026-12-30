"""流式并发 tool_calls 分桶拼装器与受控 ReAct Agent 执行循环。"""

from collections.abc import Awaitable, Callable
import json
from typing import Any

from app.agent_tools import ToolRegistry

LlmCallFn = Callable[
    [list[dict[str, Any]], list[dict[str, Any]]],
    Awaitable[dict[str, Any]],
]


def assemble_tool_calls(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 index 分桶拼装流式交错到达的 tool_calls 碎片，并按数字升序输出。"""
    buckets : dict[int,dict[str,Any]] = {} 
    for chunk in chunks:   
        idx = chunk["index"]
        if not isinstance(idx,int) or  idx < 0 :   
            raise ValueError("Invalid tool_call index")
        if not buckets.get(idx):   
            buckets[idx]={
                "id": "",
                "type": "function",
                "function":{
                    "name": "",
                    "arguments": ""
                }
            }
        bucket = buckets.get(idx)
        if chunk.get("id"):      
            bucket["id"]=chunk["id"]
        fn = chunk.get("function") or {}
        if fn.get("name"):   
            bucket["function"]["name"] +=  fn.get("name")
        if fn.get("arguments"):   
            bucket["function"]["arguments"] += fn.get("arguments")

    result : list[dict[str,Any]] = []
    for index in sorted(buckets.keys()):   
        result.append(buckets[index])
    return result 
        


async def run_agent_loop(
    *,
    messages: list[dict[str, Any]],
    registry: ToolRegistry,
    llm_call: LlmCallFn,
    max_steps: int = 5,
    tool_timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """受控 ReAct 执行循环：多轮调用工具、错误/超时回喂自纠与 max_steps 步数熔断。"""
    if not isinstance(max_steps,int)  or  isinstance(max_steps,bool) or max_steps <= 0:   
        raise ValueError("max_steps must be postive integer")
    history = list(messages)
    tools = registry.to_openai_tools()
    for step in range(1,max_steps+1):   
        turn = await llm_call(history,tools)
        content = turn.get("content") or "" 
        tool_calls =  turn.get('tool_calls') or []
        if not tool_calls:   
            history.append({"role": "assistant", "content":content})
            return {
                "answer": content ,
                "steps": step,
                "stopped_by_max_steps": False,
                "history": history ,
            }
        history.append({"role":"assistant","content":content,"tool_calls": tool_calls})
        for tc in tool_calls:   
            
            res = await registry.execute(
                tc["function"]["name"],
                tc["function"]["arguments"],
                timeout_sec=tool_timeout_sec,
            )
            history.append({"role": "tool" , "tool_call_id": tc["id"],"content":json.dumps(res,ensure_ascii=False)})
    return {
        "answer": "",
        "steps": max_steps ,
        "stopped_by_max_steps": True,
        "history" : history ,
    }
            
        

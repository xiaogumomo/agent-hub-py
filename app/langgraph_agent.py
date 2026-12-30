"""基于 LangGraph StateGraph 的受控 ReAct Agent 状态图（含高风险写操作 Human-in-the-loop 审批拦截与步数熔断）。"""

from collections.abc import Awaitable, Callable
import json
import operator
from typing import Annotated, Any, Literal, TypedDict
from langgraph.graph import END, START, StateGraph

from app.agent_tools import ToolRegistry

LlmCallFn = Callable[
    [list[dict[str, Any]], list[dict[str, Any]]],
    Awaitable[dict[str, Any]],
]


class AgentGraphState(TypedDict):
    """LangGraph 共享状态定义。"""

    # Annotated[..., operator.add] 表示每次节点返回 {"messages": [...]} 时自动追加到列表末尾
    messages: Annotated[list[dict[str, Any]], operator.add]
    steps: int
    max_steps: int
    final_answer: str
    needs_human_approval: bool
    pending_tool_names: list[str]


def build_agent_graph(
    *,
    registry: ToolRegistry,
    llm_call: LlmCallFn,
    high_risk_tools: set[str] | None = None,
    tool_timeout_sec: float = 5.0,
):
    """构建并编译带高风险人工审批拦截与步数熔断的 LangGraph ReAct 状态图。"""

    risk_set = high_risk_tools or set()
    tools_schema = registry.to_openai_tools()

    async def agent_node(state: AgentGraphState) -> dict[str,Any]:   
        turn = await llm_call(state["messages"],tools_schema)
        content = turn.get("content") or ""
        tool_calls = turn.get("tool_calls") or []
        new_steps = state["steps"] + 1
        if tool_calls:   
            return{
                "messages": [{"role" : "assistant","content": content ,"tool_calls": tool_calls}],
                "steps": new_steps,
            }
        return{
            "messages": [{"role": 'assistant' , "content" : content}],
            "steps": new_steps,
            "final_answer": content ,
        }


    async def tool_node(state: AgentGraphState) -> dict[str,Any]:   
        tool_calls = state["messages"][-1].get("tool_calls") or [] 
        tool_messages : list[dict[str,Any]] = []
        for tc in tool_calls:   
            res = await registry.execute(tc["function"]["name"],tc["function"]["arguments"],timeout_sec=tool_timeout_sec)
            tool_messages.append({"role": "tool" , "tool_call_id" : tc["id"], "content": json.dumps(res,ensure_ascii=False)})

        return {"messages":tool_messages}

    def approval_node(state: AgentGraphState) ->  dict[str,Any]:
        pending : list[dict[str,Any]] =  []
        tool_calls = state["messages"][-1].get("tool_calls") or [] 
        for tc in tool_calls:   
            if(tc["function"]["name"] in risk_set):   
                pending.append(tc["function"]["name"])
         
        return {
            "needs_human_approval" : True,
            "pending_tool_names" : pending ,
            "final_answer" : f"操作 {', '.join(pending)} 涉及高风险变更，已转入人工审批批队列。"
        }   


    def route_after_agent(state: AgentGraphState) ->  Literal["tools","approval","end"]:   
        last_msg = state["messages"][-1] 
        tool_calls = last_msg.get("tool_calls") or [] 
        if not tool_calls :   
            return "end"
        if state["steps"] >= state["max_steps"]:   
            return "end"
        for tc in tool_calls:   
            if(tc["function"]["name"] in risk_set):   
                return "approval"   
        return "tools"  


    builder  = StateGraph(AgentGraphState) 

    builder.add_node("agent",agent_node)
    builder.add_node("tools",tool_node)
    builder.add_node("approval",approval_node)

    builder.add_edge(START,'agent')

    builder.add_conditional_edges("agent",route_after_agent,{"tools":"tools","approval": "approval" ,"end":END})
    builder.add_edge("tools","agent")
    builder.add_edge("approval",END)

    return builder.compile()
    
    

      

        





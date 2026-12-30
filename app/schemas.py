"""基于 Pydantic v2 的 HTTP 请求与响应 Schema 定义。"""

from typing import Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """单条对话消息模型。"""

    role : Literal["system","user","assistant"] 
    content : str = Field(min_length=1) 

    


class ChatRequest(BaseModel):
    """聊天接口入参模型。"""

    messages : list[ChatMessage] = Field(min_length=1) 
    model : str = Field(default="deepseek-chat") 
    temperature: float = Field(default=0.7,ge=0.0,le=2.0)
    max_steps : int = Field(default=5 , ge=1 , le=20 )


class HealthResponse(BaseModel):
    """健康检查响应模型。"""

    status : Literal["ok"]
    service : str 
    version : str 


class ChatEchoResponse(BaseModel):
    """对话校验回显响应模型。"""

    model : str 
    temperature : float 
    max_steps : int 
    message_count : int 
    last_user_content : str


class AgentRunRequest(BaseModel):
    """LangGraph Agent 运行接口入参模型。"""

    prompt: str = Field(min_length=1)
    max_steps: int = Field(default=5, ge=1, le=20)


class AgentRunResponse(BaseModel):
    """LangGraph Agent 运行接口响应模型。"""

    answer: str
    steps: int
    needs_human_approval: bool
    pending_tool_names: list[str]


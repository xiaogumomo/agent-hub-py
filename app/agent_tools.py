"""基于 Pydantic v2 的工具注册中心：自动派生 OpenAI JSON Schema 并执行参数校验与超时熔断。"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import json
from typing import Any
from pydantic import BaseModel, ValidationError


@dataclass(frozen=True)
class AgentTool:
    """单个 Agent 工具定义。"""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], Awaitable[Any]]


class ToolRegistry:
    """工具注册中心：自动生成 OpenAI JSON Schema + 容错执行与超时熔断。"""

    def __init__(self) -> None:
        self._tools: dict[str, AgentTool] = {}

    def register(self, tool: AgentTool) -> None:
        """注册工具；若重名则抛出 ValueError。"""
        if self._tools.get(tool.name):   
            raise ValueError(f"Duplicate tool: {tool.name}")
        self._tools[tool.name] = tool 
        

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """导出 OpenAI / DeepSeek 兼容的 tools JSON Schema 定义数组。"""
        result : list[dict[str,Any]]= []
        for tool in self._tools.values():    
            result.append( {
                "type": "function",
                "function":{
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.args_model.model_json_schema(),
                }
            })
        return result  

    async def execute(
        self,
        name: str,
        raw_arguments: str,
        *,
        timeout_sec: float = 5.0,
    ) -> dict[str, Any]:
        """容错执行工具：统一拦截未知工具、坏 JSON、参数校验失败与超时并返回结构化错误供模型自纠。"""
        if  not self._tools.get(name):   
           return {
               "ok": False,
               "error": f"Unknown tool : {name}"
           } 
        
        try:   
           parsed = json.loads(raw_arguments)
        except Exception as err:   
            return {
                "ok" : False,
                "error": f"Invalid JSON:{err}"
            }

        try:   
            tool = self._tools.get(name)
            validated = tool.args_model.model_validate(parsed)
        except Exception as err:   

            return{
                "ok":False,
                "error":f"Validation failed:{err}"
            }
        try:    
           result = await asyncio.wait_for(tool.handler(validated),timeout_sec)
           return{
               "ok": True,
               "data": result ,
           }
        except TimeoutError :   
                return{
                    "ok": False,
                    "error": f"Tool {name} timed out after {timeout_sec}s"
                }
        except Exception as err:   
                return{
                    "ok":False,
                    "error": str(err),
                }
            

        

            
        
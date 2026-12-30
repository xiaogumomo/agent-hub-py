"""原生异步 SSE 增量解析器与基于 httpx 的流式 LLM 客户端。"""

import codecs
import json
from collections.abc import AsyncIterator
import httpx


async def iter_sse_data(byte_chunks: AsyncIterator[bytes]) -> AsyncIterator[str]:
    """抗 UTF-8 多字节汉字劈断、TCP 粘包/半包与 CRLF 归一化的 SSE data 提取器。"""
    decoder = codecs.getincrementaldecoder("utf-8")()
    buffer = ""
    async for chunk in byte_chunks:   
        buffer +=  decoder.decode(chunk,final=False).replace("\r\n","\n")
        while "\n\n" in buffer:   
            block , buffer =buffer.split('\n\n',1)
            data_lines = []
            for line in block.splitlines():   
                if line.startswith("data:"):   
                   if line.startswith("data: "):   
                       data_lines.append(line[6:])
                   else:   
                       data_lines.append(line[5:])
            payload = "\n".join(data_lines)
            if payload == "[DONE]":   
                return
            if payload. strip():   
                yield payload 
    buffer += decoder.decode(b"",final=True)
    if  buffer.strip():   
         tail = []
         for line in buffer.splitlines():   
               if line.startswith("data:"):   
                  if line.startswith("data: "):   
                     tail.append(line[6:])
                  else:   
                     tail.append(line[5:])
         payload = "\n".join(tail)
         if payload == "[DONE]":   
               return
         if payload. strip():   
               yield payload 
         
      
            
                       
            

       



async def stream_llm_deltas(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    client: httpx.AsyncClient | None = None,
) -> AsyncIterator[str]:
    """基于 httpx 异步流式调用 OpenAI / DeepSeek 兼容接口并逐段产出文本 delta。"""
    url =  f"{base_url.rstrip('/')}/chat/completions"
    headers= {
        "Authorization"  : f"Bearer {api_key}",
        "Content-Type" :  "application/json", 
    }
    body = {
        "model": model,
        "messages":messages,
        "temperature":temperature,
        "stream" :  True,
    }

    async def _run(http_client:httpx.AsyncClient):   
               
            async with http_client.stream("POST",url,headers=headers,json=body) as resp:   
                     
               if  resp.status_code >= 400 :   
                  await resp.aread()
                  raise RuntimeError(f"Upstream HTTP {resp.status_code}")
               async for raw_data in iter_sse_data(resp.aiter_bytes()):   
                  data = json.loads(raw_data)
                  choices =  data.get("choices",[])
                  if choices:   
                     content = choices[0].get("delta").get("content")
                     if content :   
                        yield content 
           

    if client is not None:   
         async for content in _run(client):   
             yield content
    else:   
        async with httpx.AsyncClient(timeout=30.0) as owned_client:   
            async for content in _run(owned_client):   
                yield content 

            
                 
        
                             
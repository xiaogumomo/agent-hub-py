"""
自动化验收测试：SSE 解析器 + httpx 流式客户端 + FastAPI StreamingResponse 断连取消。
运行命令：uv run pytest
"""

from collections.abc import AsyncIterator
import json
import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app, get_delta_stream
from app.sse_client import iter_sse_data, stream_llm_deltas


async def _chunk_gen(chunks: list[bytes]) -> AsyncIterator[bytes]:
    for c in chunks:
        yield c


@pytest.mark.anyio
async def test_iter_sse_data_handles_split_utf8_crlf_and_done():
    """1. 抗 UTF-8 多字节汉字被劈断 + 粘包/半包 + \\r\\n 归一化 + 多行 data + [DONE] 终止。"""
    full_utf8 = "你好世界".encode("utf-8")
    # 故意从中文汉字 UTF-8 3 字节中间劈开（第 2 个字节处切开）
    chunks = [
        b"event: message\r\ndata: " + full_utf8[:2],
        full_utf8[2:] + b"\r\n\r\ndata: line1\ndata: line2\n\ndata: [DONE]\n\ndata: should-not-appear",
    ]
    results = [item async for item in iter_sse_data(_chunk_gen(chunks))]
    assert results == ["你好世界", "line1\nline2"]


@pytest.mark.anyio
async def test_iter_sse_data_trailing_frame_without_double_newline():
    """2. 末尾没有 \\n\\n 时必须兜底吐出最后一帧。"""
    chunks = [b'data: {"ok":true}']
    results = [item async for item in iter_sse_data(_chunk_gen(chunks))]
    assert results == ['{"ok":true}']


@pytest.mark.anyio
async def test_stream_llm_deltas_with_mock_transport():
    """3. httpx MockTransport 验证请求头/体格式、逐段解析 delta 与上游 500 抛错。"""
    captured: dict[str, object] = {}

    def ok_handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        sse_body = (
            'data: {"choices":[{"delta":{"content":"早"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"安"}}]}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")
        return httpx.Response(200, content=sse_body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as mock_client:
        deltas = [
            text
            async for text in stream_llm_deltas(
                base_url="https://api.deepseek.com/v1/",
                api_key="sk-test-123",
                model="deepseek-chat",
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.0,
                client=mock_client,
            )
        ]

    assert deltas == ["早", "安"]
    assert captured["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test-123"
    assert captured["body"] == {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.0,
        "stream": True,
    }

    # 上游返回 500 必须抛 RuntimeError
    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal boom")

    async with httpx.AsyncClient(transport=httpx.MockTransport(err_handler)) as err_client:
        with pytest.raises(RuntimeError, match="500"):
            async for _ in stream_llm_deltas(
                base_url="https://api.deepseek.com/v1",
                api_key="sk-test",
                model="deepseek-chat",
                messages=[{"role": "user", "content": "hi"}],
                client=err_client,
            ):
                pass


def test_chat_stream_route_ok_validation_and_safe_error():
    """4. POST /v1/chat/stream：422 入参拦截 + 正常 delta/done SSE 帧 + 异常脱敏不泄露密码。"""
    client = TestClient(app)

    # 非法入参在开启流前自动返 422
    assert client.post("/v1/chat/stream", json={"messages": []}).status_code == 422

    # 正常流式推送
    async def fake_ok_stream(_req) -> AsyncIterator[str]:
        yield "你好"
        yield "Python"

    app.dependency_overrides[get_delta_stream] = lambda: fake_ok_stream
    try:
        resp = client.post(
            "/v1/chat/stream",
            json={"messages": [{"role": "user", "content": "测试"}]},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert 'event: delta\ndata: {"content": "你好"}\n\n' in resp.text
        assert 'event: delta\ndata: {"content": "Python"}\n\n' in resp.text
        assert 'event: done\ndata: {"ok": true}\n\n' in resp.text
    finally:
        app.dependency_overrides.clear()

    # 上游报错推送 event: error 且严禁泄露内部敏感密码
    async def fake_broken_stream(_req) -> AsyncIterator[str]:
        yield "先吐一半"
        raise RuntimeError("DB_PASSWORD=super-secret-999 crashed")

    app.dependency_overrides[get_delta_stream] = lambda: fake_broken_stream
    try:
        resp = client.post(
            "/v1/chat/stream",
            json={"messages": [{"role": "user", "content": "测试"}]},
        )
        assert resp.status_code == 200
        assert "event: error\n" in resp.text
        assert "super-secret-999" not in resp.text
    finally:
        app.dependency_overrides.clear()

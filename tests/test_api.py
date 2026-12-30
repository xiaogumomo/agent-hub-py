"""
自动化验收测试（类似 Fastify 的 app.inject()，无须启动真实端口，秒跑完）。
运行命令：uv run pytest
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_ok():
    """1. /health 正常返回服务健康状态。"""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "service": "agent-hub-py",
        "version": "0.1.0",
    }


def test_chat_echo_valid_and_zero_temperature():
    """2. 合法入参返回回显，且 temperature=0.0 绝不能被误覆盖为 0.7。"""
    payload = {
        "messages": [
            {"role": "system", "content": "你是严谨的后端助手"},
            {"role": "user", "content": "第一句"},
            {"role": "assistant", "content": "收到"},
            {"role": "user", "content": "最后一句提问"},
        ],
        "temperature": 0.0,
    }
    resp = client.post("/v1/chat/echo", json=payload)
    assert resp.status_code == 200
    assert resp.json() == {
        "model": "deepseek-chat",
        "temperature": 0.0,
        "max_steps": 5,
        "message_count": 4,
        "last_user_content": "最后一句提问",
    }


def test_chat_echo_pydantic_validation_422():
    """3. 非法入参（空 messages / 越界 temperature / 非法 role）必须被 Pydantic 自动拦截返回 422。"""
    assert client.post("/v1/chat/echo", json={"messages": []}).status_code == 422
    assert (
        client.post(
            "/v1/chat/echo",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 3.5,
            },
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v1/chat/echo",
            json={"messages": [{"role": "hacker", "content": "hi"}]},
        ).status_code
        == 422
    )


def test_chat_echo_requires_at_least_one_user_message():
    """4. messages 里全都是 system 没有 user 时，业务逻辑返回 400。"""
    resp = client.post(
        "/v1/chat/echo",
        json={"messages": [{"role": "system", "content": "只有系统提示词"}]},
    )
    assert resp.status_code == 400


def test_secure_ping_auth(monkeypatch):
    """5. /v1/secure/ping 必须校验 Bearer Token，错/缺返 401，正确返 200。"""
    monkeypatch.setenv("API_KEY", "top-secret-2026")

    # 缺请求头 -> 401
    assert client.get("/v1/secure/ping").status_code == 401
    # 错前缀 -> 401
    assert (
        client.get("/v1/secure/ping", headers={"Authorization": "Basic abc"}).status_code
        == 401
    )
    # 错密钥 -> 401
    assert (
        client.get(
            "/v1/secure/ping", headers={"Authorization": "Bearer wrong-key"}
        ).status_code
        == 401
    )
    # 正确密钥 -> 200
    ok_resp = client.get(
        "/v1/secure/ping", headers={"Authorization": "Bearer top-secret-2026"}
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"ok": True, "message": "pong"}

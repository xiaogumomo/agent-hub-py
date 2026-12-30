"""pytest 全局配置：固定 anyio 异步测试仅使用内置 asyncio 后端（不依赖 trio）。"""

import pytest


@pytest.fixture
def anyio_backend():
    return "asyncio"

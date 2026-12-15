"""Lifecycle states, proxy constants and injectable callable type aliases."""

# 1. Standard Library
from collections.abc import Awaitable, Callable
import re
from typing import Any

# 2. Third-Party Libraries
import httpx


STATE_IDLE = "idle"
STATE_CREATING_SESSION = "creating_session"
STATE_DEPLOYING_GATEWAY = "deploying_gateway"
STATE_STARTING_SSH = "starting_ssh"
STATE_LOADING_MODEL = "loading_model"
STATE_READY = "ready"
STATE_STOPPING = "stopping"
STATE_ERROR = "error"

VALID_STATES = frozenset(
    {
        STATE_IDLE,
        STATE_CREATING_SESSION,
        STATE_DEPLOYING_GATEWAY,
        STATE_STARTING_SSH,
        STATE_LOADING_MODEL,
        STATE_READY,
        STATE_STOPPING,
        STATE_ERROR,
    }
)

STARTING_STATES = frozenset(
    {
        STATE_CREATING_SESSION,
        STATE_DEPLOYING_GATEWAY,
        STATE_STARTING_SSH,
        STATE_LOADING_MODEL,
    }
)

STATE_LABELS: dict[str, str] = {
    STATE_IDLE: "待命中（未開機）",
    STATE_CREATING_SESSION: "建立 Colab 執行階段中",
    STATE_DEPLOYING_GATEWAY: "部署遠端 Gateway 中",
    STATE_STARTING_SSH: "建立 SSH 轉發通道中",
    STATE_LOADING_MODEL: "載入預設模組／模型中",
    STATE_READY: "已就緒",
    STATE_STOPPING: "關機中",
    STATE_ERROR: "發生錯誤（可重試）",
}

HTTP_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

SESSION_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")

UPSTREAM_DISCONNECT_HTTP_ERRORS = (
    httpx.ConnectError,
    httpx.RemoteProtocolError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.CloseError,
)

CommandRunner = Callable[
    [list[str], float | None], Awaitable[tuple[int, str, str]]
]
ProcessSpawner = Callable[[list[str]], Awaitable[Any]]
ModelProber = Callable[[str, str], Awaitable[tuple[bool, list[str]]]]
KeyResolver = Callable[[], tuple[str, str | None]]
ClockFn = Callable[[], float]
SleepFn = Callable[[float], Awaitable[None]]

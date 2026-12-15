"""Local Scale-to-Zero auto-wakeup proxy for Google Colab L4 AI Node."""

# 1. Standard Library
import asyncio
import base64
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
import html
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shlex
import time
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit
import uuid

# 2. Third-Party Libraries
from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import httpx
import uvicorn
import websockets

# 3. Local Application / Library
from colab_node.config import DEFAULT_LLM_MODEL_HF_REPO, load_config


logger = logging.getLogger(__name__)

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


def _validate_session_name(session_name: str) -> str:
    cleaned = session_name.strip()
    if not cleaned or not SESSION_NAME_PATTERN.match(cleaned):
        raise ValueError(
            f"無效的 session_name '{session_name}'：僅允許英數字與 . _ - 字元。"
        )
    return cleaned


def _redact_secrets(text: str, secrets_to_hide: list[str]) -> str:
    masked = text
    for secret in secrets_to_hide:
        if secret:
            masked = masked.replace(secret, "***")
    return masked


WILDCARD_BIND_HOSTS = frozenset({"0.0.0.0", "::", "*"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_loopback_host(host: str | None) -> bool:
    """Exact loopback check: IP literals via ipaddress, names only `localhost`."""
    if not host:
        return False
    name = host.strip().strip("[]").lower()
    try:
        ip = ipaddress.ip_address(name)
    except ValueError:
        return name == "localhost"
    mapped = getattr(ip, "ipv4_mapped", None)
    return (mapped or ip).is_loopback


def is_local_control_request(client_host: str | None, origin: str | None) -> bool:
    """Allow control actions only from loopback clients and local (or absent) origins.

    Browsers always send `Origin` on cross-site POSTs, so a page served from another
    site cannot trigger start/stop; local CLIs such as curl or proxy_down.ps1 send none.
    """
    if not _is_loopback_host(client_host):
        return False
    if not origin:
        return True
    if origin.strip().lower() == "null":
        return False
    try:
        origin_host = urlsplit(origin.strip()).hostname
    except ValueError:
        return False
    return _is_loopback_host(origin_host)


def _hosts_may_collide(host_a: str, host_b: str) -> bool:
    norm_a = host_a.strip().lower()
    norm_b = host_b.strip().lower()
    if norm_a == norm_b:
        return True
    if norm_a in WILDCARD_BIND_HOSTS or norm_b in WILDCARD_BIND_HOSTS:
        return True
    return norm_a in LOOPBACK_HOSTS and norm_b in LOOPBACK_HOSTS


@dataclass
class LocalProxyConfig:
    """Configuration for the local Scale-to-Zero auto-wakeup proxy."""

    host: str = "127.0.0.1"
    port: int = 8000
    upstream_host: str = "127.0.0.1"
    upstream_port: int = 18000
    session_name: str = "ai-node"
    gpu: str = "L4"
    profile: str = "default"
    auth_user: str = "admin"
    idle_timeout_seconds: float = 1200.0
    watchdog_interval_seconds: float = 30.0
    ready_timeout_seconds: float = 600.0
    ready_poll_interval_seconds: float = 3.0
    proxy_timeout_seconds: float = 600.0
    ssh_pubkey_path: str = ""
    repo_url: str = "https://github.com/Reikin/colab-ai-node.git"
    model_alias: str = "colab-llm"
    default_model_id: str = DEFAULT_LLM_MODEL_HF_REPO
    llm_enabled: bool = True
    hf_token: str = ""
    log_file: str = ""

    def __post_init__(self) -> None:
        self.session_name = _validate_session_name(self.session_name)
        if self.port == self.upstream_port and _hosts_may_collide(
            self.host, self.upstream_host
        ):
            raise ValueError(
                f"本機監聽位址 ({self.host}:{self.port}) 與 SSH 內部上游位址 "
                f"({self.upstream_host}:{self.upstream_port}) 發生埠號衝突。"
            )

    @property
    def upstream_base_url(self) -> str:
        return f"http://{self.upstream_host}:{self.upstream_port}"

    @property
    def upstream_ws_base_url(self) -> str:
        return f"ws://{self.upstream_host}:{self.upstream_port}"

    @property
    def upstream_host_port(self) -> str:
        return f"{self.upstream_host}:{self.upstream_port}"


def _resolve_profile_metadata(profile: str) -> tuple[str, bool]:
    try:
        node_cfg = load_config(
            profile=profile,
            env={"NODE_API_KEY": "local-proxy-profile-lookup"},
        )
        model_id = node_cfg.llm.model_hf_repo or DEFAULT_LLM_MODEL_HF_REPO
        return model_id, bool(node_cfg.llm.enabled)
    except Exception as exc:
        logger.warning(
            "Unable to load profile '%s' metadata: %s",
            profile,
            exc,
        )
    return DEFAULT_LLM_MODEL_HF_REPO, True


def load_local_proxy_config(
    env: Mapping[str, str] | None = None,
) -> LocalProxyConfig:
    """Load LocalProxyConfig from environment variables and profile defaults."""
    environ = os.environ if env is None else env
    profile = environ.get("LOCAL_PROXY_PROFILE", "default").strip() or "default"
    profile_model, llm_enabled = _resolve_profile_metadata(profile)
    default_model = (
        environ.get("LOCAL_PROXY_DEFAULT_MODEL", "").strip() or profile_model
    )

    return LocalProxyConfig(
        host=environ.get("LOCAL_PROXY_HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=int(environ.get("LOCAL_PROXY_PORT", "8000")),
        upstream_host=(
            environ.get("LOCAL_PROXY_UPSTREAM_HOST", "127.0.0.1").strip()
            or "127.0.0.1"
        ),
        upstream_port=int(environ.get("LOCAL_PROXY_UPSTREAM_PORT", "18000")),
        session_name=(
            environ.get("LOCAL_PROXY_SESSION_NAME", "ai-node").strip()
            or "ai-node"
        ),
        gpu=environ.get("LOCAL_PROXY_GPU", "L4").strip() or "L4",
        profile=profile,
        auth_user=(
            environ.get("LOCAL_PROXY_AUTH_USER", "admin").strip() or "admin"
        ),
        idle_timeout_seconds=float(
            environ.get("LOCAL_PROXY_IDLE_TIMEOUT_SECONDS", "1200")
        ),
        watchdog_interval_seconds=float(
            environ.get("LOCAL_PROXY_WATCHDOG_INTERVAL_SECONDS", "30")
        ),
        ready_timeout_seconds=float(
            environ.get("LOCAL_PROXY_READY_TIMEOUT_SECONDS", "600")
        ),
        ready_poll_interval_seconds=float(
            environ.get("LOCAL_PROXY_READY_POLL_INTERVAL_SECONDS", "3")
        ),
        proxy_timeout_seconds=float(
            environ.get("LOCAL_PROXY_PROXY_TIMEOUT_SECONDS", "600")
        ),
        ssh_pubkey_path=environ.get("LOCAL_PROXY_SSH_PUBKEY", "").strip(),
        repo_url=(
            environ.get(
                "LOCAL_PROXY_REPO_URL",
                "https://github.com/Reikin/colab-ai-node.git",
            ).strip()
            or "https://github.com/Reikin/colab-ai-node.git"
        ),
        model_alias=(
            environ.get("LOCAL_PROXY_MODEL_ALIAS", "colab-llm").strip()
            or "colab-llm"
        ),
        default_model_id=default_model,
        llm_enabled=llm_enabled,
        hf_token=environ.get("HF_TOKEN", "").strip(),
        log_file=environ.get("LOCAL_PROXY_LOG_FILE", "").strip(),
    )


def session_exists_in_output(output: str, session_name: str) -> bool:
    """Detect whether `colab sessions` output lists the exact session name."""
    pattern = re.compile(
        r"(?m)(?:^|[\s\[])" + re.escape(session_name) + r"(?:[\s\]]|$)"
    )
    return pattern.search(output) is not None


def is_colab_ssh_404(stdout: str, stderr: str) -> bool:
    """Return True if colab ssh output indicates an HTTP 404 unsupported runtime."""
    combined = f"{stdout}\n{stderr}"
    return re.search(r"\b404\b", combined) is not None


def resolve_ssh_key_pair(
    requested_pubkey: str = "",
    ssh_dir: Path | None = None,
) -> tuple[str, str | None]:
    """Resolve an ed25519 or ecdsa SSH public/private key pair for Colab SSH."""
    if requested_pubkey:
        pub = Path(requested_pubkey).expanduser()
        if not pub.is_file():
            raise FileNotFoundError(f"找不到指定的 SSH 公鑰檔案：{pub}")
        resolved_pub = str(pub.resolve())
        priv_path: str | None = None
        if resolved_pub.endswith(".pub"):
            candidate_priv = Path(resolved_pub[:-4])
            if candidate_priv.is_file():
                priv_path = str(candidate_priv)
        return resolved_pub, priv_path

    base_dir = ssh_dir if ssh_dir is not None else (Path.home() / ".ssh")
    for name in ("id_ed25519.pub", "id_ecdsa.pub"):
        candidate = base_dir / name
        if candidate.is_file():
            resolved_pub = str(candidate.resolve())
            priv = candidate.with_suffix("")
            priv_path = str(priv.resolve()) if priv.is_file() else None
            return resolved_pub, priv_path

    raise FileNotFoundError(
        f"在 {base_dir} 找不到相容的 SSH 公鑰（Google Colab SSH 僅接受 ed25519 或 ecdsa）。"
        "請先執行 ssh-keygen -t ed25519 建立金鑰。"
    )


def build_remote_bootstrap_script(
    repo_url: str,
    profile: str,
    auth_user: str,
    api_key: str,
    hf_token: str = "",
) -> str:
    """Build remote bash bootstrap script that runs Gateway without public tunnel."""
    lines = [
        "set -euo pipefail",
        f"REPO_URL={shlex.quote(repo_url)}",
        "REPO_DIR='/content/colab-ai-node'",
        'if [ ! -d "$REPO_DIR" ]; then',
        '  git clone --depth 1 "$REPO_URL" "$REPO_DIR"',
        "else",
        '  git -C "$REPO_DIR" pull --ff-only',
        "fi",
        "export ENABLE_TUNNEL=0",
        "export KEEP_ALIVE=0",
        f"export NODE_PROFILE={shlex.quote(profile)}",
        f"export NODE_AUTH_USER={shlex.quote(auth_user)}",
        f"export NODE_API_KEY={shlex.quote(api_key)}",
    ]
    if hf_token:
        lines.append(f"export HF_TOKEN={shlex.quote(hf_token)}")
    lines.append('bash "$REPO_DIR/scripts/bootstrap_colab.sh"')
    return "\n".join(lines) + "\n"


def build_ssh_forward_command(
    session_name: str,
    pubkey_path: str,
    privkey_path: str | None,
    upstream_port: int,
    upstream_host: str = "127.0.0.1",
    is_windows: bool | None = None,
) -> list[str]:
    """Build OpenSSH local port-forwarding command targeting Colab Gateway."""
    safe_session = _validate_session_name(session_name)
    windows_mode = (os.name == "nt") if is_windows is None else is_windows
    known_hosts = "NUL" if windows_mode else "/dev/null"
    quoted_pub = f'"{pubkey_path}"' if " " in pubkey_path else pubkey_path
    proxy_command = (
        f"colab ssh --proxy-mode -s {safe_session} -i {quoted_pub}"
    )
    cmd = [
        "ssh",
        "-N",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={known_hosts}",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        f"ProxyCommand={proxy_command}",
        "-L",
        f"{upstream_host}:{upstream_port}:127.0.0.1:8000",
    ]
    if privkey_path:
        cmd.extend(["-i", privkey_path])
    cmd.append("root@colab")
    return cmd


def filter_proxy_request_headers(
    headers: Any,
    upstream_host_port: str,
    upstream_api_key: str,
) -> dict[str, str]:
    """Rewrite Host/Origin/Referer and inject upstream Bearer token."""
    filtered: dict[str, str] = {}
    for key, value in headers.items():
        lower = key.lower()
        if lower in HOP_BY_HOP_HEADERS or lower in {
            "host",
            "authorization",
            "content-length",
        }:
            continue
        if lower == "origin":
            filtered["Origin"] = f"http://{upstream_host_port}"
            continue
        if lower == "referer":
            try:
                parsed = urlsplit(value)
            except ValueError:
                continue
            if not parsed.scheme or not parsed.netloc:
                continue
            filtered["Referer"] = urlunsplit(
                ("http", upstream_host_port, parsed.path, parsed.query, "")
            )
            continue
        filtered[key] = value
    filtered["Host"] = upstream_host_port
    if upstream_api_key:
        filtered["Authorization"] = f"Bearer {upstream_api_key}"
    return filtered


def filter_proxy_response_headers(headers: httpx.Headers) -> dict[str, str]:
    """Strip hop-by-hop headers from upstream HTTP responses."""
    filtered: dict[str, str] = {}
    for key, value in headers.items():
        if key.lower() in HOP_BY_HOP_HEADERS:
            continue
        filtered[key] = value
    return filtered


async def _default_run_command(
    cmd: list[str],
    timeout: float | None = None,
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(), timeout=timeout
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        cmd_label = " ".join(cmd[:2]) if cmd else "unknown"
        raise TimeoutError(f"指令執行逾時：{cmd_label}（>{timeout}s）")
    except asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise
    return (
        proc.returncode if proc.returncode is not None else -1,
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


async def _default_spawn_ssh(cmd: list[str]) -> Any:
    # Redirect stdout/stderr to DEVNULL so long-lived SSH never deadlocks on unread pipe buffers.
    return await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )


async def _default_probe_upstream_models(
    upstream_base_url: str,
    api_key: str,
) -> tuple[bool, list[str]]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"{upstream_base_url}/v1/models", headers=headers
            )
        if resp.status_code != 200:
            return False, []
        data = resp.json()
        items = data.get("data") if isinstance(data, dict) else None
        model_ids: list[str] = []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("id"):
                    model_ids.append(str(item["id"]))
        return True, model_ids
    except Exception:
        return False, []


async def _default_probe_upstream_admin_status(
    upstream_base_url: str,
    api_key: str,
) -> tuple[bool, list[str]]:
    """Readiness probe for non-LLM profiles (e.g. comfyui-only)."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"{upstream_base_url}/admin/status", headers=headers
            )
        if resp.status_code != 200:
            return False, []
        data = resp.json()
        if not isinstance(data, dict):
            return False, []
        modules = data.get("modules") or {}
        comfy = modules.get("comfyui") if isinstance(modules, dict) else None
        if isinstance(comfy, dict) and comfy.get("healthy"):
            return True, []
        return False, []
    except Exception:
        return False, []


class ColabLifecycleManager:
    """Single-flight state machine managing Colab VM, Gateway bootstrap, SSH tunnel, and idle watchdog."""

    def __init__(
        self,
        config: LocalProxyConfig,
        run_command: CommandRunner | None = None,
        spawn_ssh: ProcessSpawner | None = None,
        probe_upstream_models: ModelProber | None = None,
        resolve_ssh_keys: KeyResolver | None = None,
        clock: ClockFn | None = None,
        sleep: SleepFn | None = None,
    ) -> None:
        self.config = config
        self._run_command = run_command or _default_run_command
        self._spawn_ssh = spawn_ssh or _default_spawn_ssh
        if probe_upstream_models is not None:
            self._probe_upstream_models = probe_upstream_models
        elif config.llm_enabled:
            self._probe_upstream_models = _default_probe_upstream_models
        else:
            self._probe_upstream_models = _default_probe_upstream_admin_status
        self._resolve_ssh_keys = resolve_ssh_keys or (
            lambda: resolve_ssh_key_pair(config.ssh_pubkey_path)
        )
        self._clock = clock or time.monotonic
        self._sleep = sleep or asyncio.sleep

        self._lock = asyncio.Lock()
        self.state: str = STATE_IDLE
        self.stage_message: str = "待命中，收到請求後將自動喚醒 Colab L4。"
        self.last_error: str | None = None
        self.previous_error: str | None = None
        self.error_since: float | None = None
        self.started_at: float | None = None
        self.last_activity_at: float | None = None
        self.active_requests: int = 0
        self.upstream_api_key: str = ""
        self.upstream_model_id: str | None = None
        self.ssh_process: Any | None = None

        self._startup_task: asyncio.Task[None] | None = None
        self._shutdown_task: asyncio.Task[dict[str, Any]] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None

    @property
    def is_ready(self) -> bool:
        return self.state == STATE_READY

    @property
    def effective_model_id(self) -> str:
        return self.upstream_model_id or self.config.default_model_id

    def touch_activity(self) -> None:
        """Refresh last activity timestamp using the monotonic clock."""
        self.last_activity_at = self._clock()

    def begin_request(self) -> None:
        """Mark an active proxied request or WebSocket connection."""
        self.active_requests += 1
        self.touch_activity()

    def end_request(self) -> None:
        """Complete an active proxied request or WebSocket connection."""
        self.active_requests = max(0, self.active_requests - 1)
        if self.state == STATE_READY:
            self.touch_activity()

    def get_status_snapshot(self) -> dict[str, Any]:
        """Return detailed JSON-serializable proxy status snapshot."""
        now = self._clock()
        idle_seconds: float | None = None
        if self.state == STATE_READY and self.last_activity_at is not None:
            idle_seconds = round(max(0.0, now - self.last_activity_at), 2)

        startup_elapsed_seconds: float | None = None
        if self.state in STARTING_STATES and self.started_at is not None:
            startup_elapsed_seconds = round(max(0.0, now - self.started_at), 2)

        return {
            "state": self.state,
            "state_label": STATE_LABELS.get(self.state, self.state),
            "stage_message": self.stage_message,
            "session_name": self.config.session_name,
            "gpu": self.config.gpu,
            "profile": self.config.profile,
            "idle_seconds": idle_seconds,
            "idle_timeout_seconds": self.config.idle_timeout_seconds,
            "startup_elapsed_seconds": startup_elapsed_seconds,
            "last_error": self.last_error,
            "previous_error": self.previous_error,
            "active_requests": self.active_requests,
            "model_id": self.effective_model_id,
            "model_alias": self.config.model_alias,
            "upstream_port": self.config.upstream_port,
        }

    def get_fallback_models_payload(self) -> dict[str, Any]:
        """Return valid OpenAI /v1/models payload even when Colab is offline."""
        created = int(time.time())
        ids: list[str] = [self.config.default_model_id]
        if self.config.model_alias and self.config.model_alias not in ids:
            ids.append(self.config.model_alias)
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": created,
                    "owned_by": "colab-ai-node",
                }
                for model_id in ids
            ],
        }

    def resolve_upstream_model(self, requested_model: str | None) -> str | None:
        """Map the configured model alias to the real upstream model ID when ready."""
        if not requested_model:
            return self.upstream_model_id
        if (
            requested_model == self.config.model_alias
            and self.upstream_model_id
            and self.upstream_model_id != requested_model
        ):
            return self.upstream_model_id
        return requested_model

    async def ensure_starting(self) -> bool:
        """Idempotently trigger the background Colab startup flow under single-flight lock."""
        async with self._lock:
            if self.state == STATE_READY:
                return False
            if (
                self.state in STARTING_STATES
                and self._startup_task is not None
                and not self._startup_task.done()
            ):
                return False
            if self.state == STATE_STOPPING or (
                self._shutdown_task is not None
                and not self._shutdown_task.done()
            ):
                return False

            if self.last_error:
                self.previous_error = self.last_error
            self.last_error = None
            self.error_since = None
            self.state = STATE_CREATING_SESSION
            self.stage_message = (
                f"正在檢查並建立 Colab {self.config.gpu} 執行階段"
                f"（{self.config.session_name}）..."
            )
            self.started_at = self._clock()
            self._startup_task = asyncio.create_task(self._startup_flow())
            return True

    async def _set_stage(self, new_state: str, message: str) -> None:
        async with self._lock:
            if self.state == STATE_STOPPING:
                raise asyncio.CancelledError("Shutdown requested")
            self.state = new_state
            self.stage_message = message

    async def _terminate_ssh_process(self) -> None:
        proc = self.ssh_process
        self.ssh_process = None
        if proc is None:
            return
        if getattr(proc, "returncode", None) is not None:
            return
        try:
            proc.terminate()
        except ProcessLookupError:
            return
        except Exception as exc:
            logger.debug("Error terminating SSH process: %s", exc)
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except Exception as exc:
                logger.debug("Error killing SSH process: %s", exc)
        except Exception as exc:
            logger.debug("Error waiting for SSH process termination: %s", exc)

    async def _create_colab_session(self) -> None:
        rc, out, err = await self._run_command(
            [
                "colab",
                "--logtostderr",
                "new",
                "-s",
                self.config.session_name,
                "--gpu",
                self.config.gpu,
            ],
            180.0,
        )
        if rc != 0:
            detail = (err or out).strip() or f"exit code {rc}"
            raise RuntimeError(f"colab new 建立失敗：{detail}")

    async def _test_colab_ssh(self, pubkey_path: str) -> tuple[int, str, str]:
        return await self._run_command(
            [
                "colab",
                "ssh",
                "-s",
                self.config.session_name,
                "-i",
                pubkey_path,
                "--",
                "true",
            ],
            60.0,
        )

    async def _startup_flow(self) -> None:
        """Execute the 5-step Colab provisioning, bootstrap, SSH tunnel, and readiness flow."""
        api_key = ""
        encoded_bootstrap = ""
        try:
            # Step 1: Resolve SSH keys and ensure Colab session exists
            pubkey_path, privkey_path = self._resolve_ssh_keys()
            rc_sess, out_sess, _ = await self._run_command(
                ["colab", "sessions"], 30.0
            )
            exists = rc_sess == 0 and session_exists_in_output(
                out_sess, self.config.session_name
            )
            if not exists:
                await self._set_stage(
                    STATE_CREATING_SESSION,
                    f"正在建立 Colab {self.config.gpu} 執行階段（{self.config.session_name}）...",
                )
                await self._create_colab_session()
            else:
                await self._set_stage(
                    STATE_CREATING_SESSION,
                    f"已偵測到執行中的 Session '{self.config.session_name}'，正在驗證 SSH 連線...",
                )

            # Step 2: Test colab ssh; auto stop + recreate once if HTTP 404
            rc_ssh, out_ssh, err_ssh = await self._test_colab_ssh(pubkey_path)
            if rc_ssh != 0 and is_colab_ssh_404(out_ssh, err_ssh):
                logger.warning(
                    "Detected HTTP 404 on colab ssh for '%s'; stopping and recreating once.",
                    self.config.session_name,
                )
                await self._set_stage(
                    STATE_CREATING_SESSION,
                    "偵測到 Colab SSH 回傳 HTTP 404（舊區域映像），正在自動重建執行階段...",
                )
                await self._run_command(
                    ["colab", "stop", "-s", self.config.session_name], 60.0
                )
                await self._create_colab_session()
                rc_ssh, out_ssh, err_ssh = await self._test_colab_ssh(
                    pubkey_path
                )

            if rc_ssh != 0:
                detail = (err_ssh or out_ssh).strip() or f"exit code {rc_ssh}"
                raise RuntimeError(f"colab ssh 連線驗證失敗：{detail}")

            # Step 3: Generate in-memory 24-byte NODE_API_KEY and deploy Gateway
            await self._set_stage(
                STATE_DEPLOYING_GATEWAY,
                f"正在遠端同步程式碼並啟動 Gateway（Profile: {self.config.profile}）...",
            )
            api_key = secrets.token_urlsafe(24)
            self.upstream_api_key = api_key
            remote_script = build_remote_bootstrap_script(
                repo_url=self.config.repo_url,
                profile=self.config.profile,
                auth_user=self.config.auth_user,
                api_key=api_key,
                hf_token=self.config.hf_token,
            )
            encoded_bootstrap = base64.b64encode(
                remote_script.encode("utf-8")
            ).decode("ascii")
            launcher = f"echo {encoded_bootstrap} | base64 -d | bash"
            rc_boot, out_boot, err_boot = await self._run_command(
                [
                    "colab",
                    "ssh",
                    "-s",
                    self.config.session_name,
                    "-i",
                    pubkey_path,
                    "--",
                    "bash",
                    "-lc",
                    launcher,
                ],
                300.0,
            )
            if rc_boot != 0:
                raw_detail = (
                    (err_boot or out_boot).strip() or f"exit code {rc_boot}"
                )
                safe_detail = _redact_secrets(
                    raw_detail,
                    [api_key, self.config.hf_token, encoded_bootstrap],
                )
                raise RuntimeError(f"遠端啟動 Gateway 失敗：{safe_detail}")

            # Step 4: Start OpenSSH Local Port Forwarding to internal upstream port
            await self._set_stage(
                STATE_STARTING_SSH,
                f"正在啟動本機 SSH Port Forwarding（{self.config.upstream_host_port} -> Colab :8000）...",
            )
            await self._terminate_ssh_process()
            ssh_cmd = build_ssh_forward_command(
                session_name=self.config.session_name,
                pubkey_path=pubkey_path,
                privkey_path=privkey_path,
                upstream_port=self.config.upstream_port,
                upstream_host=self.config.upstream_host,
            )
            self.ssh_process = await self._spawn_ssh(ssh_cmd)

            # Step 5: Poll upstream readiness until HTTP 200
            await self._set_stage(
                STATE_LOADING_MODEL,
                "SSH 通道已建立，正在等待遠端 Gateway 與預設模組／模型載入就緒...",
            )
            deadline = self._clock() + self.config.ready_timeout_seconds
            while True:
                if (
                    self.ssh_process is not None
                    and getattr(self.ssh_process, "returncode", None)
                    is not None
                ):
                    raise RuntimeError(
                        f"SSH 轉發程序提前退出（exit code: {self.ssh_process.returncode}）"
                    )

                ok, model_ids = await self._probe_upstream_models(
                    self.config.upstream_base_url,
                    self.upstream_api_key,
                )
                if ok:
                    async with self._lock:
                        if self.state == STATE_STOPPING:
                            raise asyncio.CancelledError("Shutdown requested")
                        self.upstream_model_id = (
                            model_ids[0]
                            if model_ids
                            else self.config.default_model_id
                        )
                        self.state = STATE_READY
                        self.stage_message = (
                            f"Colab {self.config.gpu} 已就緒（模型：{self.upstream_model_id}）"
                        )
                        self.last_activity_at = self._clock()
                        self.last_error = None
                        self.previous_error = None
                    logger.info(
                        "Colab AI Node ready on %s (model=%s)",
                        self.config.upstream_host_port,
                        self.upstream_model_id,
                    )
                    return

                if self._clock() >= deadline:
                    raise TimeoutError(
                        f"等待遠端 Gateway 就緒逾時（超過 {int(self.config.ready_timeout_seconds)} 秒）。"
                    )
                await self._sleep(self.config.ready_poll_interval_seconds)

        except asyncio.CancelledError:
            await self._terminate_ssh_process()
            raise
        except Exception as exc:
            safe_msg = _redact_secrets(
                str(exc),
                [api_key, self.config.hf_token, encoded_bootstrap],
            )
            logger.error("Colab auto-wakeup failed: %s", safe_msg)
            await self._terminate_ssh_process()
            async with self._lock:
                if self.state != STATE_STOPPING:
                    self.state = STATE_ERROR
                    self.error_since = self._clock()
                    self.last_error = safe_msg
                    self.previous_error = safe_msg
                    self.stage_message = f"自動喚醒失敗：{safe_msg}"
                    self.upstream_api_key = ""
                    self.upstream_model_id = None

    async def _shutdown_flow(
        self,
        reason: str,
        startup_task: asyncio.Task[None] | None,
    ) -> dict[str, Any]:
        if startup_task is not None:
            try:
                await startup_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        completed = False
        stop_error: str | None = None
        try:
            await self._terminate_ssh_process()
            rc, out, err = await self._run_command(
                ["colab", "stop", "-s", self.config.session_name], 60.0
            )
            if rc != 0:
                stop_error = (err or out).strip() or f"exit code {rc}"
                logger.warning(
                    "colab stop -s %s returned %s: %s",
                    self.config.session_name,
                    rc,
                    stop_error,
                )
            completed = True
        except Exception as exc:
            stop_error = str(exc)
            logger.warning("colab stop failed: %s", exc)
            completed = True
        finally:
            if not completed:
                # Cancelled mid-way: never leave the state machine stuck in STOPPING.
                self._startup_task = None
                self._shutdown_task = None
                # Keep it in ERROR so the watchdog retries `colab stop` later.
                self.state = STATE_ERROR
                self.error_since = self._clock()
                self.stage_message = "關機流程被中斷，稍後將自動重試關閉 Colab。"
                self.last_error = "關機流程被中斷"

        async with self._lock:
            self._startup_task = None
            self._shutdown_task = None
            if stop_error:
                # `colab stop` failed: the VM may still bill, so let the watchdog retry.
                self.state = STATE_ERROR
                self.error_since = self._clock()
                self.stage_message = f"關閉 Colab 失敗，稍後將自動重試：{stop_error}"
            else:
                self.state = STATE_IDLE
                self.error_since = None
                self.stage_message = (
                    "已因閒置自動關機，收到下一次請求時將重新喚醒。"
                    if reason == "idle_timeout"
                    else "Colab 已關機，待命中。"
                )
            self.last_error = stop_error
            self.started_at = None
            self.last_activity_at = None
            self.upstream_api_key = ""
            self.upstream_model_id = None
            return self.get_status_snapshot()

    async def shutdown_colab(self, reason: str = "manual") -> dict[str, Any]:
        """Single-flight shutdown: terminate SSH tunnel and stop Colab session."""
        existing_task: asyncio.Task[dict[str, Any]] | None = None
        new_task: asyncio.Task[dict[str, Any]] | None = None

        async with self._lock:
            if (
                self._shutdown_task is not None
                and not self._shutdown_task.done()
            ):
                existing_task = self._shutdown_task
            else:
                self.state = STATE_STOPPING
                self.stage_message = (
                    "閒置逾時，正在自動關閉 Colab 以節省點數..."
                    if reason == "idle_timeout"
                    else "正在關閉 SSH 通道與 Colab 執行階段..."
                )
                startup_to_cancel: asyncio.Task[None] | None = None
                if (
                    self._startup_task is not None
                    and not self._startup_task.done()
                ):
                    startup_to_cancel = self._startup_task
                    startup_to_cancel.cancel()
                new_task = asyncio.create_task(
                    self._shutdown_flow(reason, startup_to_cancel)
                )
                self._shutdown_task = new_task

        if existing_task is not None:
            return await asyncio.shield(existing_task)
        assert new_task is not None
        return await asyncio.shield(new_task)

    async def mark_upstream_disconnected(self, error_detail: str) -> None:
        """Self-heal from stale ready state when upstream SSH/Colab transport fails."""
        should_clean = False
        async with self._lock:
            if self.state == STATE_READY:
                should_clean = True
                self.state = STATE_ERROR
                self.error_since = self._clock()
                self.last_error = f"上游連線中斷：{error_detail}"
                self.previous_error = self.last_error
                self.stage_message = (
                    "偵測到遠端 Colab 或 SSH 通道已斷線，已重設狀態，下次請求將自動重新喚醒。"
                )
                self.last_activity_at = None
                self.started_at = None
                self.upstream_api_key = ""
                self.upstream_model_id = None
        if should_clean:
            logger.warning(
                "Upstream disconnected while ready; resetting state: %s",
                error_detail,
            )
            await self._terminate_ssh_process()

    async def check_idle_and_shutdown(self) -> bool:
        """Atomically verify idle timeout under lock and trigger single-flight shutdown."""
        shutdown_task: asyncio.Task[dict[str, Any]] | None = None
        async with self._lock:
            now = self._clock()
            idle_ready = (
                self.state == STATE_READY
                and self.active_requests == 0
                and self.last_activity_at is not None
                and (now - self.last_activity_at)
                >= self.config.idle_timeout_seconds
            )
            # A failed wake-up or dropped tunnel may leave the remote VM billing:
            # stop it once the error state has persisted for the idle timeout.
            stale_error = (
                self.state == STATE_ERROR
                and self.active_requests == 0
                and self.error_since is not None
                and (now - self.error_since) >= self.config.idle_timeout_seconds
                and (self._startup_task is None or self._startup_task.done())
            )
            if (idle_ready or stale_error) and (
                self._shutdown_task is None or self._shutdown_task.done()
            ):
                self.state = STATE_STOPPING
                self.stage_message = "閒置逾時，正在自動關閉 Colab 以節省點數..."
                shutdown_task = asyncio.create_task(
                    self._shutdown_flow("idle_timeout", None)
                )
                self._shutdown_task = shutdown_task

        if shutdown_task is not None:
            logger.info(
                "Colab idle timeout reached (>= %.1fs); shutting down session '%s'.",
                self.config.idle_timeout_seconds,
                self.config.session_name,
            )
            await asyncio.shield(shutdown_task)
            return True
        return False

    async def _watchdog_loop(self) -> None:
        while True:
            await self._sleep(self.config.watchdog_interval_seconds)
            try:
                await self.check_idle_and_shutdown()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Idle watchdog iteration failed: %s", exc)

    def start_watchdog(self) -> None:
        """Start background periodic idle-shutdown watchdog."""
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    async def close_local_resources(self) -> None:
        """Stop background tasks and local SSH tunnel without stopping remote Colab VM."""
        if self._watchdog_task is not None and not self._watchdog_task.done():
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            self._watchdog_task = None

        if self._startup_task is not None and not self._startup_task.done():
            self._startup_task.cancel()
            try:
                await self._startup_task
            except asyncio.CancelledError:
                pass
            self._startup_task = None

        await self._terminate_ssh_process()


def build_wakeup_message(
    snapshot: Mapping[str, Any],
    proxy_port: int,
) -> str:
    """Build friendly Traditional Chinese A-mode status message while Colab wakes up."""
    state = str(snapshot.get("state", STATE_IDLE))
    state_label = str(snapshot.get("state_label", state))
    stage_message = str(snapshot.get("stage_message", ""))
    gpu = str(snapshot.get("gpu", "L4"))
    elapsed = snapshot.get("startup_elapsed_seconds")
    prev_error = snapshot.get("previous_error") or snapshot.get("last_error")

    if state == STATE_STOPPING:
        return "\n".join(
            [
                f"⏳ 正在關閉 Google Colab {gpu} AI 節點（狀態：{state_label}）。",
                f"目前進度：{stage_message}",
                "請稍候數秒待關機完成後，再發送一次訊息即可重新自動喚醒。",
                f"進度看板：http://127.0.0.1:{proxy_port}/admin",
            ]
        )

    elapsed_text = (
        f"已等待約 {int(elapsed)} 秒"
        if isinstance(elapsed, (int, float)) and elapsed >= 1
        else "剛剛觸發背景開機"
    )
    lines = [
        f"⏳ 正在自動啟動 Google Colab {gpu} AI 節點（狀態：{state_label}）。",
        f"目前進度：{stage_message}",
        f"耗時資訊：{elapsed_text}，完整開機與載入模型預估需要 2–3 分鐘，請稍候再發送一次訊息即可開始對話。",
        f"進度看板：http://127.0.0.1:{proxy_port}/admin",
    ]
    if prev_error:
        lines.append(f"⚠️ 上次啟動紀錄到錯誤（{prev_error}），系統正在自動重試中。")
    return "\n".join(lines)


def build_chat_completion_json(model: str, content: str) -> dict[str, Any]:
    """Build standard OpenAI non-streaming chat.completion response."""
    return {
        "id": f"chatcmpl-wakeup-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


def iter_chat_completion_sse(model: str, content: str) -> list[bytes]:
    """Build standard OpenAI SSE chunks (role -> content -> stop -> [DONE])."""
    chunk_id = f"chatcmpl-wakeup-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    chunks = [
        {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": content},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        },
    ]
    encoded = [
        f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8")
        for item in chunks
    ]
    encoded.append(b"data: [DONE]\n\n")
    return encoded


def render_wakeup_status_html(config: LocalProxyConfig) -> str:
    """Render auto-refreshing Traditional Chinese status page when Colab is not ready."""
    safe_session = html.escape(config.session_name)
    safe_gpu = html.escape(config.gpu)
    safe_profile = html.escape(config.profile)
    safe_model = html.escape(config.default_model_id)
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Colab AI Node 本機自動喚醒代理</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
    }}
    .wrap {{ max-width: 760px; margin: 0 auto; padding: 32px 16px; }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 22px;
      margin-bottom: 16px;
    }}
    h1 {{ margin: 0 0 6px; font-size: 1.45rem; }}
    .sub {{ color: var(--muted); font-size: 0.92rem; }}
    .badge {{
      display: inline-block;
      padding: 4px 12px;
      border-radius: 999px;
      font-size: 0.85rem;
      font-weight: 600;
      background: #0ea5e933;
      color: var(--accent);
      border: 1px solid #38bdf855;
      margin-top: 10px;
    }}
    .kv {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      padding: 8px 0;
      border-bottom: 1px solid #33415566;
      font-size: 0.94rem;
    }}
    .kv:last-child {{ border-bottom: none; }}
    .btn-row {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }}
    button {{
      border: 1px solid var(--border);
      background: #0f172a;
      color: var(--text);
      padding: 10px 16px;
      border-radius: 8px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
    }}
    button.primary {{ background: #0369a1; border-color: var(--accent); }}
    button.danger {{ background: #7f1d1d; border-color: var(--danger); }}
    .error-box {{
      margin-top: 12px;
      padding: 10px 12px;
      border-radius: 8px;
      background: #7f1d1d;
      border: 1px solid var(--danger);
      font-size: 0.9rem;
      display: none;
    }}
    .error-box.show {{ display: block; }}
    code {{
      background: #0f172a;
      padding: 2px 6px;
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.86rem;
      word-break: break-all;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="card">
      <h1>Colab AI Node 本機自動喚醒代理（Scale-to-Zero）</h1>
      <div class="sub">固定本機端點：<code>http://127.0.0.1:{config.port}</code>（每 3 秒自動更新，就緒後將自動進入 /admin）</div>
      <div id="state-badge" class="badge">讀取狀態中...</div>
      <p id="stage-message" style="margin: 14px 0 6px;">正在查詢代理狀態...</p>
      <div id="error-box" class="error-box"></div>
      <div class="btn-row">
        <button class="primary" onclick="triggerStart()">立即開機</button>
        <button class="danger" onclick="triggerStop()">立即關機</button>
        <button onclick="refreshStatus()">立即重新整理</button>
      </div>
    </section>

    <section class="card">
      <div class="kv"><span>Session / GPU</span><strong>{safe_session} / {safe_gpu}</strong></div>
      <div class="kv"><span>Profile</span><code>{safe_profile}</code></div>
      <div class="kv"><span>預設模型</span><code id="model-id">{safe_model}</code></div>
      <div class="kv"><span>啟動已耗時</span><span id="startup-elapsed">-</span></div>
      <div class="kv"><span>閒置自動關機設定</span><span id="idle-info">-</span></div>
      <div class="kv"><span>進行中請求數</span><span id="active-requests">0</span></div>
    </section>
  </div>

  <script>
    async function refreshStatus() {{
      try {{
        const res = await fetch("/proxy/status");
        if (!res.ok) return;
        const data = await res.json();
        document.getElementById("state-badge").textContent =
          (data.state_label || data.state) + " (" + data.state + ")";
        document.getElementById("stage-message").textContent = data.stage_message || "";
        document.getElementById("model-id").textContent = data.model_id || "-";
        document.getElementById("active-requests").textContent = String(data.active_requests ?? 0);
        document.getElementById("startup-elapsed").textContent =
          data.startup_elapsed_seconds != null ? Math.round(data.startup_elapsed_seconds) + " 秒" : "-";
        document.getElementById("idle-info").textContent =
          "逾時 " + Math.round((data.idle_timeout_seconds || 1200) / 60) + " 分鐘自動關機";

        const errBox = document.getElementById("error-box");
        if (data.last_error) {{
          errBox.textContent = "上次錯誤：" + data.last_error;
          errBox.className = "error-box show";
        }} else {{
          errBox.className = "error-box";
        }}

        if (data.state === "ready") {{
          if (window.location.pathname === "/admin") {{
            window.location.reload();
          }} else {{
            window.location.href = "/admin";
          }}
        }}
      }} catch (err) {{
        document.getElementById("stage-message").textContent = "查詢狀態失敗：" + err;
      }}
    }}

    async function triggerStart() {{
      await fetch("/proxy/start", {{ method: "POST" }});
      await refreshStatus();
    }}

    async function triggerStop() {{
      await fetch("/proxy/stop", {{ method: "POST" }});
      await refreshStatus();
    }}

    refreshStatus();
    setInterval(refreshStatus, 3000);
  </script>
</body>
</html>
"""


def create_local_proxy_app(
    config: LocalProxyConfig | None = None,
    manager: ColabLifecycleManager | None = None,
    start_watchdog: bool = True,
) -> FastAPI:
    """Create the FastAPI application for the local Scale-to-Zero wakeup proxy."""
    proxy_config = config if config is not None else load_local_proxy_config()
    lifecycle = (
        manager if manager is not None else ColabLifecycleManager(proxy_config)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        timeout = httpx.Timeout(
            connect=15.0,
            read=proxy_config.proxy_timeout_seconds,
            write=60.0,
            pool=30.0,
        )
        app.state.http_client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
        )
        if start_watchdog:
            lifecycle.start_watchdog()
        try:
            yield
        finally:
            await lifecycle.close_local_resources()
            if app.state.http_client is not None:
                await app.state.http_client.aclose()

    app = FastAPI(
        title="Colab AI Node Local Auto-Wakeup Proxy",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config = proxy_config
    app.state.manager = lifecycle
    app.state.http_client = None

    async def _get_http_client() -> httpx.AsyncClient:
        client: httpx.AsyncClient | None = app.state.http_client
        if client is None or client.is_closed:
            timeout = httpx.Timeout(
                connect=15.0,
                read=proxy_config.proxy_timeout_seconds,
                write=60.0,
                pool=30.0,
            )
            client = httpx.AsyncClient(timeout=timeout, follow_redirects=False)
            app.state.http_client = client
        return client

    async def _proxy_http_to_upstream(
        request: Request,
        upstream_path: str,
        override_body: bytes | None = None,
    ) -> Response:
        client = await _get_http_client()
        query = request.url.query
        normalized_path = (
            upstream_path if upstream_path.startswith("/") else f"/{upstream_path}"
        )
        upstream_url = f"{proxy_config.upstream_base_url}{normalized_path}"
        if query:
            upstream_url = f"{upstream_url}?{query}"

        headers = filter_proxy_request_headers(
            request.headers,
            proxy_config.upstream_host_port,
            lifecycle.upstream_api_key,
        )
        body = (
            override_body
            if override_body is not None
            else await request.body()
        )

        lifecycle.begin_request()
        upstream_req = client.build_request(
            method=request.method,
            url=upstream_url,
            headers=headers,
            content=body if body else None,
        )

        try:
            upstream_resp = await client.send(upstream_req, stream=True)
        except httpx.TimeoutException as exc:
            lifecycle.end_request()
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"上游 Colab 處理逾時（SSH 通道維持連線）：{exc}",
            ) from exc
        except UPSTREAM_DISCONNECT_HTTP_ERRORS as exc:
            lifecycle.end_request()
            await lifecycle.mark_upstream_disconnected(str(exc))
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    f"上游 Colab 連線失敗（{exc}），已重設為待喚醒狀態，"
                    "請稍後重試以自動重新啟動。"
                ),
            ) from exc
        except httpx.HTTPError as exc:
            lifecycle.end_request()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"上游請求發生錯誤：{exc}",
            ) from exc

        try:
            resp_headers = filter_proxy_response_headers(upstream_resp.headers)
            content_type = upstream_resp.headers.get("content-type", "")
            if "text/event-stream" in content_type.lower():
                resp_headers.setdefault("Cache-Control", "no-cache")
                resp_headers.setdefault("X-Accel-Buffering", "no")

            async def _stream_body() -> AsyncIterator[bytes]:
                try:
                    async for chunk in upstream_resp.aiter_raw():
                        lifecycle.touch_activity()
                        yield chunk
                except httpx.TimeoutException as exc:
                    logger.warning(
                        "Upstream response stream timed out (keeping tunnel): %s",
                        exc,
                    )
                    raise
                except UPSTREAM_DISCONNECT_HTTP_ERRORS as exc:
                    await lifecycle.mark_upstream_disconnected(str(exc))
                    raise
                finally:
                    await upstream_resp.aclose()
                    lifecycle.end_request()

            return StreamingResponse(
                _stream_body(),
                status_code=upstream_resp.status_code,
                headers=resp_headers,
            )
        except BaseException:
            await upstream_resp.aclose()
            lifecycle.end_request()
            raise

    @app.get("/health")
    async def health() -> dict[str, Any]:
        """Always-available local proxy health endpoint."""
        return {
            "status": "ok",
            "proxy": True,
            "colab_state": lifecycle.state,
        }

    @app.get("/proxy/status")
    async def proxy_status() -> dict[str, Any]:
        """Return detailed proxy lifecycle and idle watchdog status."""
        return lifecycle.get_status_snapshot()

    def _require_local_control(request: Request) -> None:
        client_host = request.client.host if request.client else None
        if not is_local_control_request(client_host, request.headers.get("origin")):
            logger.warning(
                "Rejected non-local control request %s from %s (origin=%s)",
                request.url.path,
                client_host,
                request.headers.get("origin"),
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="此操作僅允許由本機發起。",
            )

    @app.post("/proxy/start")
    async def proxy_start(request: Request) -> dict[str, Any]:
        """Manually trigger background Colab startup."""
        _require_local_control(request)
        started = await lifecycle.ensure_starting()
        payload = lifecycle.get_status_snapshot()
        payload["started"] = started
        return payload

    @app.post("/proxy/stop")
    async def proxy_stop(request: Request) -> dict[str, Any]:
        """Manually stop SSH tunnel and Colab session immediately."""
        _require_local_control(request)
        snapshot = await lifecycle.shutdown_colab(reason="manual")
        snapshot["stopped"] = snapshot.get("state") != STATE_ERROR
        return snapshot

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        """Forward /v1/models when ready; return valid fallback model list otherwise."""
        if not lifecycle.is_ready:
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=lifecycle.get_fallback_models_payload(),
            )
        try:
            return await _proxy_http_to_upstream(request, "/v1/models")
        except HTTPException:
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=lifecycle.get_fallback_models_payload(),
            )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        """A-mode chat endpoint: instant wakeup response when offline, transparent proxy when ready."""
        raw_body = await request.body()
        payload: dict[str, Any] = {}
        parsed_ok = False
        if raw_body:
            try:
                loaded = json.loads(raw_body.decode("utf-8"))
                if isinstance(loaded, dict):
                    payload = loaded
                    parsed_ok = True
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed_ok = False

        if not lifecycle.is_ready:
            await lifecycle.ensure_starting()
            snapshot = lifecycle.get_status_snapshot()
            requested_model = str(
                payload.get("model") or lifecycle.effective_model_id
            )
            message_text = build_wakeup_message(snapshot, proxy_config.port)
            if bool(payload.get("stream", False)):
                chunks = iter_chat_completion_sse(requested_model, message_text)

                async def _sse_gen() -> AsyncIterator[bytes]:
                    for item in chunks:
                        yield item

                return StreamingResponse(
                    _sse_gen(),
                    status_code=status.HTTP_200_OK,
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                    },
                )

            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=build_chat_completion_json(
                    requested_model, message_text
                ),
            )

        override_body = raw_body
        if parsed_ok and isinstance(payload.get("model"), str):
            mapped_model = lifecycle.resolve_upstream_model(payload["model"])
            if mapped_model and mapped_model != payload["model"]:
                payload["model"] = mapped_model
                override_body = json.dumps(payload, ensure_ascii=False).encode(
                    "utf-8"
                )

        return await _proxy_http_to_upstream(
            request,
            "/v1/chat/completions",
            override_body=override_body,
        )

    @app.post("/v1/images/generations")
    async def images_generations(request: Request) -> Response:
        """Forward image generation when ready; trigger wakeup and return 503 otherwise."""
        if not lifecycle.is_ready:
            await lifecycle.ensure_starting()
            snapshot = lifecycle.get_status_snapshot()
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "detail": (
                        f"正在自動啟動 Colab {proxy_config.gpu}，約 2–3 分鐘就緒，請稍後再試。"
                        f"（目前進度：{snapshot['stage_message']}）"
                    ),
                    "colab_state": snapshot["state"],
                    "stage_message": snapshot["stage_message"],
                },
            )
        return await _proxy_http_to_upstream(request, "/v1/images/generations")

    async def _proxy_websocket(
        websocket: WebSocket,
        upstream_path: str,
    ) -> None:
        if not lifecycle.is_ready:
            await websocket.close(
                code=status.WS_1013_TRY_AGAIN_LATER,
                reason="Colab is not ready",
            )
            return

        await websocket.accept()
        query = websocket.url.query
        normalized_path = (
            upstream_path if upstream_path.startswith("/") else f"/{upstream_path}"
        )
        upstream_ws_url = f"{proxy_config.upstream_ws_base_url}{normalized_path}"
        if query:
            upstream_ws_url = f"{upstream_ws_url}?{query}"

        upstream_origin = websockets.Origin(proxy_config.upstream_base_url)
        extra_headers = (
            {"Authorization": f"Bearer {lifecycle.upstream_api_key}"}
            if lifecycle.upstream_api_key
            else {}
        )

        lifecycle.begin_request()
        try:
            async with websockets.connect(
                upstream_ws_url,
                origin=upstream_origin,
                additional_headers=extra_headers,
                max_size=None,
                open_timeout=15,
            ) as upstream_ws:
                async def client_to_upstream() -> None:
                    try:
                        while True:
                            message = await websocket.receive()
                            msg_type = message.get("type")
                            if msg_type == "websocket.disconnect":
                                break
                            lifecycle.touch_activity()
                            if message.get("text") is not None:
                                await upstream_ws.send(message["text"])
                            elif message.get("bytes") is not None:
                                await upstream_ws.send(message["bytes"])
                    except (WebSocketDisconnect, websockets.ConnectionClosed):
                        pass

                async def upstream_to_client() -> None:
                    try:
                        async for message in upstream_ws:
                            lifecycle.touch_activity()
                            if isinstance(message, bytes):
                                await websocket.send_bytes(message)
                            else:
                                await websocket.send_text(message)
                    except (websockets.ConnectionClosed, WebSocketDisconnect):
                        pass

                tasks = [
                    asyncio.create_task(client_to_upstream()),
                    asyncio.create_task(upstream_to_client()),
                ]
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                for task in done:
                    if not task.cancelled():
                        exc = task.exception()
                        if exc is not None:
                            logger.debug("WebSocket relay task ended with: %s", exc)
        except websockets.exceptions.InvalidStatus as exc:
            # Protocol-level rejection (e.g. Gateway returns HTTP 403 when ComfyUI is not active)
            # does NOT mean the SSH tunnel or Colab VM is dead.
            logger.info("Upstream WebSocket rejected handshake (keeping tunnel): %s", exc)
            try:
                await websocket.close(
                    code=status.WS_1013_TRY_AGAIN_LATER,
                    reason="Upstream WebSocket unavailable",
                )
            except Exception:
                pass
        except (
            OSError,
            TimeoutError,
            asyncio.TimeoutError,
            EOFError,
            websockets.exceptions.InvalidHandshake,
        ) as exc:
            logger.warning("Local proxy WebSocket transport error: %s", exc)
            await lifecycle.mark_upstream_disconnected(str(exc))
            try:
                await websocket.close(
                    code=status.WS_1011_INTERNAL_ERROR,
                    reason="Upstream WebSocket error",
                )
            except Exception:
                pass
        finally:
            lifecycle.end_request()

    @app.websocket("/ws")
    async def proxy_ws_root(websocket: WebSocket) -> None:
        """Transparent WebSocket proxy for /ws when Colab is ready."""
        await _proxy_websocket(websocket, "/ws")

    @app.websocket("/{path:path}")
    async def proxy_ws_catchall(websocket: WebSocket, path: str) -> None:
        """Transparent WebSocket proxy for any upstream WebSocket path."""
        await _proxy_websocket(websocket, f"/{path}")

    @app.api_route("/", methods=HTTP_METHODS)
    @app.api_route("/{path:path}", methods=HTTP_METHODS)
    async def proxy_catchall_http(request: Request, path: str = "") -> Response:
        """Proxy all remaining HTTP routes when ready; serve status page for / and /admin offline."""
        upstream_path = f"/{path}" if path else "/"
        if lifecycle.is_ready:
            return await _proxy_http_to_upstream(request, upstream_path)

        normalized = upstream_path.rstrip("/") or "/"
        if request.method == "GET" and normalized in {"/", "/admin"}:
            return HTMLResponse(
                content=render_wakeup_status_html(proxy_config),
                status_code=status.HTTP_200_OK,
            )

        snapshot = lifecycle.get_status_snapshot()
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": (
                    f"Colab {proxy_config.gpu} 尚未就緒（目前狀態：{snapshot['state']}）。"
                    "可透過 POST /proxy/start 或瀏覽 /admin 觸發開機。"
                ),
                "colab_state": snapshot["state"],
                "stage_message": snapshot["stage_message"],
            },
        )

    return app


def _configure_logging(log_file: str) -> None:
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers: list[logging.Handler] = [
            logging.FileHandler(log_file, encoding="utf-8")
        ]
    else:
        handlers = [logging.StreamHandler()]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def main() -> None:
    """CLI entrypoint for `python -m colab_node.local_proxy`."""
    cfg = load_local_proxy_config()
    _configure_logging(cfg.log_file)
    logger.info(
        "Starting local auto-wakeup proxy on http://%s:%s (upstream=%s, session=%s, gpu=%s, profile=%s, idle=%ss)",
        cfg.host,
        cfg.port,
        cfg.upstream_host_port,
        cfg.session_name,
        cfg.gpu,
        cfg.profile,
        int(cfg.idle_timeout_seconds),
    )
    proxy_app = create_local_proxy_app(config=cfg, start_watchdog=True)
    run_kwargs: dict[str, Any] = {
        "host": cfg.host,
        "port": cfg.port,
        "log_level": "info",
    }
    if cfg.log_file:
        run_kwargs["log_config"] = None
    uvicorn.run(proxy_app, **run_kwargs)


app = create_local_proxy_app()

if __name__ == "__main__":
    main()

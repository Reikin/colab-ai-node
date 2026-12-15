"""Local proxy configuration, environment loading and small validation helpers."""

# 1. Standard Library
from dataclasses import dataclass
import ipaddress
import logging
import os
from typing import Mapping
from urllib.parse import urlsplit

# 3. Local Application / Library
from colab_node.config import DEFAULT_LLM_MODEL_HF_REPO, load_config
from colab_node.local_proxy.constants import SESSION_NAME_PATTERN


logger = logging.getLogger("colab_node.local_proxy")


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

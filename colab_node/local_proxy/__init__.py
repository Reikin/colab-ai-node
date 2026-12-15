"""Local Scale-to-Zero auto-wakeup proxy for the Colab AI Node.

Split into focused submodules; every public name stays importable from here.
"""

# 3. Local Application / Library
from colab_node.local_proxy.app import (
    create_local_proxy_app,
)
from colab_node.local_proxy.catalog import (
    discover_profile_models,
    load_profile_model,
    PROFILE_MODEL_PREFIX,
    profile_model_id,
    ProfileModel,
)
from colab_node.local_proxy.cli import _configure_logging, main
from colab_node.local_proxy.config import (
    logger,
    _hosts_may_collide,
    _is_loopback_host,
    _redact_secrets,
    _resolve_profile_metadata,
    _validate_session_name,
    is_local_control_request,
    is_trusted_origin,
    load_local_proxy_config,
    LocalProxyConfig,
    LOOPBACK_HOSTS,
    WILDCARD_BIND_HOSTS,
)
from colab_node.local_proxy.constants import (
    ClockFn,
    CommandRunner,
    HOP_BY_HOP_HEADERS,
    HTTP_METHODS,
    KeyResolver,
    ModelProber,
    ProcessSpawner,
    SESSION_NAME_PATTERN,
    SleepFn,
    STARTING_STATES,
    STATE_CREATING_SESSION,
    STATE_DEPLOYING_GATEWAY,
    STATE_ERROR,
    STATE_IDLE,
    STATE_LABELS,
    STATE_LOADING_MODEL,
    STATE_READY,
    STATE_STARTING_SSH,
    STATE_STOPPING,
    UPSTREAM_DISCONNECT_HTTP_ERRORS,
    VALID_STATES,
)
from colab_node.local_proxy.headers import (
    filter_proxy_request_headers,
    filter_proxy_response_headers,
)
from colab_node.local_proxy.lifecycle import (
    ColabLifecycleManager,
)
from colab_node.local_proxy.openai_compat import (
    build_chat_completion_json,
    build_wakeup_message,
    iter_chat_completion_sse,
)
from colab_node.local_proxy.remote import (
    _default_probe_upstream_admin_status,
    _default_probe_upstream_models,
    _default_run_command,
    _default_spawn_ssh,
    build_remote_bootstrap_script,
    build_ssh_forward_command,
    is_colab_ssh_404,
    resolve_ssh_key_pair,
    session_exists_in_output,
)
from colab_node.local_proxy.ui import (
    render_wakeup_status_html,
)

__all__ = [
    "ClockFn",
    "ColabLifecycleManager",
    "CommandRunner",
    "HOP_BY_HOP_HEADERS",
    "HTTP_METHODS",
    "KeyResolver",
    "LOOPBACK_HOSTS",
    "LocalProxyConfig",
    "ModelProber",
    "PROFILE_MODEL_PREFIX",
    "ProcessSpawner",
    "ProfileModel",
    "SESSION_NAME_PATTERN",
    "STARTING_STATES",
    "STATE_CREATING_SESSION",
    "STATE_DEPLOYING_GATEWAY",
    "STATE_ERROR",
    "STATE_IDLE",
    "STATE_LABELS",
    "STATE_LOADING_MODEL",
    "STATE_READY",
    "STATE_STARTING_SSH",
    "STATE_STOPPING",
    "SleepFn",
    "UPSTREAM_DISCONNECT_HTTP_ERRORS",
    "VALID_STATES",
    "WILDCARD_BIND_HOSTS",
    "_configure_logging",
    "_default_probe_upstream_admin_status",
    "_default_probe_upstream_models",
    "_default_run_command",
    "_default_spawn_ssh",
    "_hosts_may_collide",
    "_is_loopback_host",
    "_redact_secrets",
    "_resolve_profile_metadata",
    "_validate_session_name",
    "build_chat_completion_json",
    "build_remote_bootstrap_script",
    "build_ssh_forward_command",
    "build_wakeup_message",
    "create_local_proxy_app",
    "discover_profile_models",
    "filter_proxy_request_headers",
    "filter_proxy_response_headers",
    "is_colab_ssh_404",
    "is_local_control_request",
    "is_trusted_origin",
    "iter_chat_completion_sse",
    "load_local_proxy_config",
    "load_profile_model",
    "logger",
    "main",
    "profile_model_id",
    "render_wakeup_status_html",
    "resolve_ssh_key_pair",
    "session_exists_in_output",
]


app = create_local_proxy_app()

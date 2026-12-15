"""Configuration loader supporting YAML profiles and environment variable overrides."""

# 1. Standard Library
from dataclasses import dataclass, field
import os
from pathlib import Path
import secrets
from typing import Any, Mapping

# 2. Third-Party Libraries
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = PROJECT_ROOT / "profiles"

DEFAULT_LLM_MODEL_HF_REPO = (
    "mradermacher/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated-i1-GGUF:Q4_K_M"
)


def _default_speculative_config() -> dict[str, Any]:
    return {
        "method": "ngram",
        "num_speculative_tokens": 4,
        "prompt_lookup_max": 4,
    }


@dataclass
class GatewayConfig:
    """FastAPI gateway server settings."""

    host: str = "127.0.0.1"
    port: int = 8000
    proxy_timeout_seconds: float = 600.0


@dataclass
class AuthConfig:
    """Unified Bearer Token & HTTP Basic Auth settings."""

    username: str = "admin"
    api_key: str = ""
    api_key_generated: bool = False


@dataclass
class LLMModuleConfig:
    """Configuration for LLM inference module (llama-server or vLLM)."""

    enabled: bool = True
    backend: str = "llama_server"
    host: str = "127.0.0.1"
    port: int = 8081
    model_hf_repo: str = DEFAULT_LLM_MODEL_HF_REPO
    model_path: str = ""
    context_size: int = 16384
    n_gpu_layers: int = 99
    flash_attention: str = "on"
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    gpu_memory_utilization: float = 0.88
    kv_cache_dtype: str = "fp8"
    # vLLM attention backend (e.g. TRITON_ATTN); empty lets vLLM auto-select.
    attention_backend: str = ""
    enable_prefix_caching: bool = True
    enable_sleep_mode: bool = True
    enable_speculative: bool = True
    speculative_config: dict[str, Any] = field(
        default_factory=_default_speculative_config
    )
    warmup_enabled: bool = True
    venv_dir: str = "/content/colab-ai-node-runtime/vllm-venv"
    extra_args: list[str] = field(default_factory=list)
    work_dir: str = "/content/colab-ai-node-runtime/llama"
    startup_timeout_seconds: float = 300.0
    stop_timeout_seconds: float = 20.0
    binary_path: str = ""


@dataclass
class ComfyUIModuleConfig:
    """Configuration for ComfyUI image generation module."""

    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 8188
    repo_url: str = "https://github.com/comfyanonymous/ComfyUI.git"
    manager_repo_url: str = "https://github.com/ltdrdata/ComfyUI-Manager.git"
    checkpoint_url: str = (
        "https://huggingface.co/Comfy-Org/flux1-dev/resolve/main/"
        "flux1-dev-fp8.safetensors"
    )
    checkpoint_filename: str = "flux1-dev-fp8.safetensors"
    vram_mode: str = ""
    extra_args: list[str] = field(default_factory=list)
    work_dir: str = "/content/colab-ai-node-runtime/ComfyUI"
    workflows_source_dir: str = "workflows"
    startup_timeout_seconds: float = 240.0
    stop_timeout_seconds: float = 20.0
    python_executable: str = ""


@dataclass
class NodeConfig:
    """Top-level Colab AI node configuration."""

    profile_name: str = "default"
    description: str = ""
    initial_module: str = "llm"
    gateway: GatewayConfig = field(default_factory=GatewayConfig)
    auth: AuthConfig = field(default_factory=AuthConfig)
    llm: LLMModuleConfig = field(default_factory=LLMModuleConfig)
    comfyui: ComfyUIModuleConfig = field(default_factory=ComfyUIModuleConfig)
    hf_token: str = ""


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def resolve_profile_path(profile: str | Path) -> Path:
    """Resolve a profile name or path to an existing YAML file."""
    candidate = Path(profile)
    if candidate.is_file():
        return candidate

    name = str(profile).strip()
    if not name.endswith((".yaml", ".yml")):
        yaml_path = PROFILES_DIR / f"{name}.yaml"
        if yaml_path.is_file():
            return yaml_path
        yml_path = PROFILES_DIR / f"{name}.yml"
        if yml_path.is_file():
            return yml_path
    else:
        direct_in_dir = PROFILES_DIR / name
        if direct_in_dir.is_file():
            return direct_in_dir

    raise FileNotFoundError(f"Profile not found: {profile}")


def load_config(
    profile: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> NodeConfig:
    """Load node configuration from a YAML profile with environment overrides."""
    environ = os.environ if env is None else env
    selected_profile = (
        profile if profile is not None else environ.get("NODE_PROFILE", "default")
    )
    profile_path = resolve_profile_path(selected_profile)

    with profile_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    gateway_raw = raw.get("gateway", {}) or {}
    auth_raw = raw.get("auth", {}) or {}
    modules_raw = raw.get("modules", {}) or {}
    llm_raw = modules_raw.get("llm", {}) or {}
    comfyui_raw = modules_raw.get("comfyui", {}) or {}

    gateway = GatewayConfig(
        host=str(gateway_raw.get("host", "127.0.0.1")),
        port=int(gateway_raw.get("port", 8000)),
        proxy_timeout_seconds=float(
            gateway_raw.get("proxy_timeout_seconds", 600.0)
        ),
    )

    api_key = environ.get("NODE_API_KEY", "").strip()
    api_key_generated = False
    if not api_key:
        api_key = secrets.token_urlsafe(24)
        api_key_generated = True

    auth = AuthConfig(
        username=environ.get(
            "NODE_AUTH_USER", str(auth_raw.get("username", "admin"))
        ).strip()
        or "admin",
        api_key=api_key,
        api_key_generated=api_key_generated,
    )

    raw_speculative_config = llm_raw.get("speculative_config")
    speculative_config = (
        dict(raw_speculative_config)
        if isinstance(raw_speculative_config, dict)
        else _default_speculative_config()
    )

    llm = LLMModuleConfig(
        enabled=bool(llm_raw.get("enabled", True)),
        backend=str(llm_raw.get("backend", "llama_server")).strip().lower(),
        host=str(llm_raw.get("host", "127.0.0.1")),
        port=int(llm_raw.get("port", 8081)),
        model_hf_repo=str(
            llm_raw.get("model_hf_repo", DEFAULT_LLM_MODEL_HF_REPO)
        ),
        model_path=str(llm_raw.get("model_path", "")),
        context_size=int(llm_raw.get("context_size", 16384)),
        n_gpu_layers=int(llm_raw.get("n_gpu_layers", 99)),
        flash_attention=str(llm_raw.get("flash_attention", "on")),
        cache_type_k=str(llm_raw.get("cache_type_k", "q8_0")),
        cache_type_v=str(llm_raw.get("cache_type_v", "q8_0")),
        gpu_memory_utilization=float(
            llm_raw.get("gpu_memory_utilization", 0.88)
        ),
        kv_cache_dtype=str(llm_raw.get("kv_cache_dtype", "fp8")).strip(),
        attention_backend=str(llm_raw.get("attention_backend", "")).strip(),
        enable_prefix_caching=bool(llm_raw.get("enable_prefix_caching", True)),
        enable_sleep_mode=bool(llm_raw.get("enable_sleep_mode", True)),
        enable_speculative=bool(llm_raw.get("enable_speculative", True)),
        speculative_config=speculative_config,
        warmup_enabled=bool(llm_raw.get("warmup_enabled", True)),
        venv_dir=str(
            llm_raw.get("venv_dir", "/content/colab-ai-node-runtime/vllm-venv")
        ),
        extra_args=[str(arg) for arg in (llm_raw.get("extra_args") or [])],
        work_dir=str(
            llm_raw.get("work_dir", "/content/colab-ai-node-runtime/llama")
        ),
        startup_timeout_seconds=float(
            llm_raw.get("startup_timeout_seconds", 300.0)
        ),
        stop_timeout_seconds=float(llm_raw.get("stop_timeout_seconds", 20.0)),
        binary_path=str(llm_raw.get("binary_path", "")),
    )

    comfyui = ComfyUIModuleConfig(
        enabled=bool(comfyui_raw.get("enabled", True)),
        host=str(comfyui_raw.get("host", "127.0.0.1")),
        port=int(comfyui_raw.get("port", 8188)),
        repo_url=str(
            comfyui_raw.get(
                "repo_url", "https://github.com/comfyanonymous/ComfyUI.git"
            )
        ),
        manager_repo_url=str(
            comfyui_raw.get(
                "manager_repo_url",
                "https://github.com/ltdrdata/ComfyUI-Manager.git",
            )
        ),
        checkpoint_url=str(
            comfyui_raw.get(
                "checkpoint_url",
                "https://huggingface.co/Comfy-Org/flux1-dev/resolve/main/"
                "flux1-dev-fp8.safetensors",
            )
        ),
        checkpoint_filename=str(
            comfyui_raw.get("checkpoint_filename", "flux1-dev-fp8.safetensors")
        ),
        vram_mode=str(comfyui_raw.get("vram_mode", "")).strip(),
        extra_args=[str(arg) for arg in (comfyui_raw.get("extra_args") or [])],
        work_dir=str(
            comfyui_raw.get(
                "work_dir", "/content/colab-ai-node-runtime/ComfyUI"
            )
        ),
        workflows_source_dir=str(
            comfyui_raw.get("workflows_source_dir", "workflows")
        ),
        startup_timeout_seconds=float(
            comfyui_raw.get("startup_timeout_seconds", 240.0)
        ),
        stop_timeout_seconds=float(
            comfyui_raw.get("stop_timeout_seconds", 20.0)
        ),
        python_executable=str(comfyui_raw.get("python_executable", "")),
    )

    # Apply environment overrides
    if environ.get("NODE_HOST"):
        gateway.host = environ["NODE_HOST"].strip()
    if environ.get("NODE_PORT"):
        gateway.port = int(environ["NODE_PORT"])
    if environ.get("NODE_PROXY_TIMEOUT"):
        gateway.proxy_timeout_seconds = float(environ["NODE_PROXY_TIMEOUT"])

    if environ.get("LLM_ENABLED"):
        llm.enabled = _parse_bool(environ["LLM_ENABLED"])
    if environ.get("NODE_LLM_BACKEND"):
        llm.backend = environ["NODE_LLM_BACKEND"].strip().lower()
    if environ.get("LLM_PORT"):
        llm.port = int(environ["LLM_PORT"])
    if environ.get("LLM_MODEL_HF_REPO"):
        llm.model_hf_repo = environ["LLM_MODEL_HF_REPO"].strip()
    if environ.get("NODE_LLM_MODEL"):
        llm.model_hf_repo = environ["NODE_LLM_MODEL"].strip()
    if environ.get("LLM_MODEL_PATH"):
        llm.model_path = environ["LLM_MODEL_PATH"].strip()
    if environ.get("LLM_CONTEXT_SIZE"):
        llm.context_size = int(environ["LLM_CONTEXT_SIZE"])
    if environ.get("LLM_N_GPU_LAYERS"):
        llm.n_gpu_layers = int(environ["LLM_N_GPU_LAYERS"])
    if environ.get("VLLM_GPU_MEMORY_UTILIZATION"):
        llm.gpu_memory_utilization = float(
            environ["VLLM_GPU_MEMORY_UTILIZATION"]
        )
    if environ.get("VLLM_KV_CACHE_DTYPE"):
        llm.kv_cache_dtype = environ["VLLM_KV_CACHE_DTYPE"].strip()
    if environ.get("ENABLE_SPECULATIVE"):
        llm.enable_speculative = _parse_bool(environ["ENABLE_SPECULATIVE"])
    if environ.get("NODE_LLM_WARMUP"):
        llm.warmup_enabled = _parse_bool(environ["NODE_LLM_WARMUP"])
    if environ.get("VLLM_VENV_DIR"):
        llm.venv_dir = environ["VLLM_VENV_DIR"].strip()
    if environ.get("LLM_WORK_DIR"):
        llm.work_dir = environ["LLM_WORK_DIR"].strip()
    if environ.get("LLAMA_SERVER_BIN"):
        llm.binary_path = environ["LLAMA_SERVER_BIN"].strip()

    if environ.get("COMFYUI_ENABLED"):
        comfyui.enabled = _parse_bool(environ["COMFYUI_ENABLED"])
    if environ.get("COMFYUI_PORT"):
        comfyui.port = int(environ["COMFYUI_PORT"])
    if environ.get("COMFYUI_CHECKPOINT_URL"):
        comfyui.checkpoint_url = environ["COMFYUI_CHECKPOINT_URL"].strip()
    if environ.get("COMFYUI_CHECKPOINT_FILENAME"):
        comfyui.checkpoint_filename = environ[
            "COMFYUI_CHECKPOINT_FILENAME"
        ].strip()
    if environ.get("COMFYUI_WORK_DIR"):
        comfyui.work_dir = environ["COMFYUI_WORK_DIR"].strip()
    if environ.get("COMFYUI_VRAM_MODE"):
        comfyui.vram_mode = environ["COMFYUI_VRAM_MODE"].strip()
    if environ.get("COMFYUI_PYTHON"):
        comfyui.python_executable = environ["COMFYUI_PYTHON"].strip()

    initial_module = environ.get(
        "NODE_INITIAL_MODULE", str(raw.get("initial_module", "llm"))
    ).strip()

    return NodeConfig(
        profile_name=str(raw.get("name", profile_path.stem)),
        description=str(raw.get("description", "")),
        initial_module=initial_module,
        gateway=gateway,
        auth=auth,
        llm=llm,
        comfyui=comfyui,
        hf_token=environ.get("HF_TOKEN", "").strip(),
    )

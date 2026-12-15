"""Tests for VllmServerModule command/env assembly, isolated install, sleep/wake, and warm-up."""

# 1. Standard Library
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

# 2. Third-Party Libraries
import httpx
import pytest

# 3. Local Application / Library
from colab_node.config import LLMModuleConfig, load_config
from colab_node.modules.llm_llama import LlamaServerModule
from colab_node.modules.llm_vllm import VllmServerModule


def _make_fake_running_process() -> MagicMock:
    proc = MagicMock()
    proc.pid = 43210
    proc.returncode = None

    def _terminate() -> None:
        proc.returncode = 0

    proc.terminate.side_effect = _terminate
    proc.kill.side_effect = _terminate
    proc.wait = AsyncMock(return_value=0)
    return proc


def test_vllm_build_command_default_flags() -> None:
    cfg = LLMModuleConfig(
        backend="vllm",
        model_hf_repo="cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit",
        context_size=16384,
        gpu_memory_utilization=0.88,
        kv_cache_dtype="fp8",
        attention_backend="TRITON_ATTN",
        enable_prefix_caching=True,
        enable_sleep_mode=True,
        enable_speculative=True,
        venv_dir="/content/colab-ai-node-runtime/vllm-venv",
        extra_args=["--trust-remote-code"],
    )
    mod = VllmServerModule(cfg)
    cmd = mod.build_command(binary_path="/content/colab-ai-node-runtime/vllm-venv/bin/vllm")

    assert cmd[:4] == [
        "/content/colab-ai-node-runtime/vllm-venv/bin/vllm",
        "serve",
        "cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit",
        "--host",
    ]
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "8081"
    assert "--max-model-len" in cmd and cmd[cmd.index("--max-model-len") + 1] == "16384"
    assert (
        "--gpu-memory-utilization" in cmd
        and cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.88"
    )
    assert "--kv-cache-dtype" in cmd and cmd[cmd.index("--kv-cache-dtype") + 1] == "fp8"
    assert (
        "--attention-backend" in cmd
        and cmd[cmd.index("--attention-backend") + 1] == "TRITON_ATTN"
    )
    assert "--enable-prefix-caching" in cmd
    assert "--enable-sleep-mode" in cmd
    assert "--speculative-config" in cmd
    spec_json = json.loads(cmd[cmd.index("--speculative-config") + 1])
    assert spec_json == {
        "method": "ngram",
        "num_speculative_tokens": 4,
        "prompt_lookup_max": 4,
    }
    assert cmd[-1] == "--trust-remote-code"


def test_vllm_build_command_optional_flags_disabled() -> None:
    cfg = LLMModuleConfig(
        backend="vllm",
        model_hf_repo="cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit",
        model_path="/models/local-awq",
        gpu_memory_utilization=0.92,
        kv_cache_dtype="",
        enable_prefix_caching=False,
        enable_sleep_mode=False,
        enable_speculative=False,
    )
    mod = VllmServerModule(cfg)
    cmd = mod.build_command(binary_path="/opt/vllm/bin/vllm")

    assert cmd[2] == "/models/local-awq"
    assert "--gpu-memory-utilization" in cmd and cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.92"
    assert "--kv-cache-dtype" not in cmd
    assert "--attention-backend" not in cmd
    assert "--enable-prefix-caching" not in cmd
    assert "--enable-sleep-mode" not in cmd
    assert "--speculative-config" not in cmd


def test_vllm_build_env_injects_required_variables() -> None:
    mod_no_token = VllmServerModule(LLMModuleConfig(backend="vllm"))
    env_no_token = mod_no_token.build_env(base_env={"PATH": "/usr/bin"})
    assert env_no_token["VLLM_SERVER_DEV_MODE"] == "1"
    assert env_no_token["VLLM_USE_V1"] == "1"
    assert env_no_token["HF_HUB_ENABLE_HF_TRANSFER"] == "1"
    assert env_no_token["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert env_no_token["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert "HF_TOKEN" not in env_no_token

    mod_with_token = VllmServerModule(
        LLMModuleConfig(backend="vllm"), hf_token="test-token-value"
    )
    env_with_token = mod_with_token.build_env(base_env={})
    assert env_with_token["HF_TOKEN"] == "test-token-value"


async def test_vllm_install_creates_isolated_venv_with_uv(tmp_path: Path) -> None:
    venv_dir = tmp_path / "vllm-venv"
    mod = VllmServerModule(
        LLMModuleConfig(backend="vllm", venv_dir=str(venv_dir))
    )

    recorded_cmds: list[list[str]] = []

    async def _fake_run(cmd: list[str], env: dict[str, str] | None = None) -> None:
        recorded_cmds.append(cmd)
        if "venv" in cmd:
            (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
            (venv_dir / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
        if "vllm" in cmd and "install" in cmd:
            (venv_dir / "bin" / "vllm").write_text("#!/bin/sh\n", encoding="utf-8")

    with (
        patch("colab_node.modules.llm_vllm.shutil.which", return_value="/usr/local/bin/uv"),
        patch("colab_node.modules.llm_vllm._run_subprocess", side_effect=_fake_run),
    ):
        await mod.install()

    assert len(recorded_cmds) == 2
    assert recorded_cmds[0] == ["/usr/local/bin/uv", "venv", str(venv_dir)]
    assert recorded_cmds[1] == [
        "/usr/local/bin/uv",
        "pip",
        "install",
        "--python",
        str(venv_dir / "bin" / "python"),
        "vllm",
        "hf_transfer",
    ]
    assert "--system" not in recorded_cmds[1]

    # Calling install() again should be a no-op because binary already exists
    with patch("colab_node.modules.llm_vllm._run_subprocess") as mock_run:
        await mod.install()
        mock_run.assert_not_called()


async def test_vllm_install_falls_back_to_python_venv_without_uv(tmp_path: Path) -> None:
    venv_dir = tmp_path / "vllm-venv"
    mod = VllmServerModule(
        LLMModuleConfig(backend="vllm", venv_dir=str(venv_dir))
    )

    recorded_cmds: list[list[str]] = []

    async def _fake_run(cmd: list[str], env: dict[str, str] | None = None) -> None:
        recorded_cmds.append(cmd)
        if "-m" in cmd and "venv" in cmd:
            (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
            (venv_dir / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
        if "pip" in cmd and "vllm" in cmd:
            (venv_dir / "bin" / "vllm").write_text("#!/bin/sh\n", encoding="utf-8")

    def _which(name: str) -> str | None:
        if name == "uv":
            return None
        if name == "python3":
            return "/usr/bin/python3"
        return None

    with (
        patch("colab_node.modules.llm_vllm.shutil.which", side_effect=_which),
        patch("colab_node.modules.llm_vllm._run_subprocess", side_effect=_fake_run),
    ):
        await mod.install()

    assert recorded_cmds[0] == ["/usr/bin/python3", "-m", "venv", str(venv_dir)]
    assert recorded_cmds[1] == [
        str(venv_dir / "bin" / "python"),
        "-m",
        "pip",
        "install",
        "-q",
        "vllm",
        "hf_transfer",
    ]


async def test_vllm_suspend_resume_and_health_state() -> None:
    mod = VllmServerModule(
        LLMModuleConfig(backend="vllm", enable_sleep_mode=True)
    )
    proc = _make_fake_running_process()
    mod._process = proc

    called_requests: list[tuple[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        called_requests.append((request.method, f"{request.url.path}?{request.url.query.decode()}" if request.url.query else request.url.path))
        if request.method == "POST" and request.url.path == "/sleep":
            assert request.url.params.get("level") == "1"
            return httpx.Response(200)
        if request.method == "POST" and request.url.path == "/wake_up":
            return httpx.Response(200)
        if request.method == "GET" and request.url.path == "/health":
            return httpx.Response(200)
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    real_async_client = httpx.AsyncClient

    def _mock_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    with patch("colab_node.modules.llm_vllm.httpx.AsyncClient", side_effect=_mock_client):
        assert await mod.is_healthy() is True
        assert mod.is_suspended is False

        await mod.suspend()
        assert mod.is_suspended is True
        proc.terminate.assert_not_called()

        # When suspended, is_healthy() returns False immediately without calling /health
        prev_calls = len(called_requests)
        assert await mod.is_healthy() is False
        assert len(called_requests) == prev_calls

        info = await mod.status_info()
        assert info["suspended"] is True
        assert info["healthy"] is False

        await mod.resume()
        assert mod.is_suspended is False
        assert await mod.is_healthy() is True

    assert ("POST", "/sleep?level=1") in called_requests
    assert ("POST", "/wake_up") in called_requests


async def test_vllm_suspend_failure_falls_back_to_stop() -> None:
    mod = VllmServerModule(
        LLMModuleConfig(backend="vllm", enable_sleep_mode=True)
    )
    proc = _make_fake_running_process()
    mod._process = proc

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/sleep":
            return httpx.Response(500, text="sleep endpoint error")
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    real_async_client = httpx.AsyncClient

    def _mock_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    with patch("colab_node.modules.llm_vllm.httpx.AsyncClient", side_effect=_mock_client):
        await mod.suspend()

    assert mod.is_suspended is False
    assert mod._process is None
    proc.terminate.assert_called_once()


async def test_vllm_and_llama_warm_up_requests() -> None:
    captured_payloads: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit"}]},
            )
        if request.method == "POST" and request.url.path == "/v1/chat/completions":
            captured_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "hello"}}]},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    real_async_client = httpx.AsyncClient

    def _mock_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    vllm_mod = VllmServerModule(LLMModuleConfig(backend="vllm", warmup_enabled=True))
    with patch("colab_node.modules.llm_vllm.httpx.AsyncClient", side_effect=_mock_client):
        await vllm_mod.warm_up()

    assert len(captured_payloads) == 1
    assert captured_payloads[0] == {
        "model": "cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 16,
        "temperature": 0,
    }

    # Disabled warmup makes no request
    vllm_no_warmup = VllmServerModule(
        LLMModuleConfig(backend="vllm", warmup_enabled=False)
    )
    with patch("colab_node.modules.llm_vllm.httpx.AsyncClient", side_effect=_mock_client):
        await vllm_no_warmup.warm_up()
    assert len(captured_payloads) == 1

    # LlamaServerModule also performs consistent warm_up and injects HF_HUB_ENABLE_HF_TRANSFER
    llama_mod = LlamaServerModule(LLMModuleConfig(warmup_enabled=True))
    with patch("colab_node.modules.llm_llama.httpx.AsyncClient", side_effect=_mock_client):
        await llama_mod.warm_up()
    assert len(captured_payloads) == 2
    assert captured_payloads[1]["max_tokens"] == 16
    assert captured_payloads[1]["temperature"] == 0

    llama_env = llama_mod.build_env(Path("/opt/llama/llama-server"), base_env={})
    assert llama_env["HF_HUB_ENABLE_HF_TRANSFER"] == "1"


def test_vllm_moe_profile_uses_triton_attention_for_l4() -> None:
    cfg = load_config(profile="vllm-moe", env={"NODE_API_KEY": "profile-test-key"})
    assert cfg.llm.attention_backend == "TRITON_ATTN"
    assert cfg.llm.context_size == 32768
    cmd = VllmServerModule(cfg.llm).build_command(binary_path="/opt/vllm")
    assert cmd[cmd.index("--attention-backend") + 1] == "TRITON_ATTN"
    assert cmd[cmd.index("--max-model-len") + 1] == "32768"

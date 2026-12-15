"""Tests for profiles, workflows, Colab notebook, smoke test, LF endings, and secret scan."""

# 1. Standard Library
import base64
import importlib.util
import json
from pathlib import Path
import re

# 2. Third-Party Libraries
import httpx
import yaml

# 3. Local Application / Library
from colab_node.config import PROJECT_ROOT, load_config


EXPECTED_PROFILES = [
    "default.yaml",
    "llm-only.yaml",
    "comfyui-only.yaml",
    "vllm-moe.yaml",
    "llama-dense27b.yaml",
]

SECRET_PATTERNS = [
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"lafresh\.com\.tw", re.IGNORECASE),
]

TEXT_SUFFIXES = {
    ".py",
    ".yaml",
    ".yml",
    ".json",
    ".ipynb",
    ".sh",
    ".ps1",
    ".md",
    ".toml",
    ".gitignore",
    ".gitattributes",
    ".example",
}


def test_all_profiles_parse_and_load() -> None:
    profiles_dir = PROJECT_ROOT / "profiles"
    for filename in EXPECTED_PROFILES:
        path = profiles_dir / filename
        assert path.is_file(), f"Missing profile: {filename}"

        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(raw, dict)
        for key in ("name", "initial_module", "gateway", "auth", "modules"):
            assert key in raw, f"{filename} missing key '{key}'"

        cfg = load_config(path, env={"NODE_API_KEY": "profile-test-key"})
        assert cfg.gateway.host == "127.0.0.1"
        assert cfg.gateway.port == 8000
        assert cfg.auth.username == "admin"
        assert cfg.llm.model_hf_repo
        assert cfg.comfyui.checkpoint_filename == "flux1-dev-fp8.safetensors"
        assert cfg.comfyui.vram_mode == ""

    default_cfg = load_config("default", env={})
    assert default_cfg.llm.enabled is True
    assert default_cfg.llm.backend == "llama_server"
    assert (
        default_cfg.llm.model_hf_repo
        == "mradermacher/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated-i1-GGUF:Q4_K_M"
    )
    assert default_cfg.llm.context_size >= 65536
    assert default_cfg.llm.context_size == 65536
    assert default_cfg.llm.extra_args == ["-np", "1"]
    assert default_cfg.comfyui.enabled is True
    assert default_cfg.auth.api_key_generated is True
    assert len(default_cfg.auth.api_key) >= 24

    llm_cfg = load_config("llm-only", env={"NODE_API_KEY": "k"})
    assert llm_cfg.llm.enabled is True
    assert llm_cfg.llm.backend == "llama_server"
    assert (
        llm_cfg.llm.model_hf_repo
        == "mradermacher/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated-i1-GGUF:Q4_K_M"
    )
    assert llm_cfg.llm.context_size >= 65536
    assert llm_cfg.llm.context_size == 65536
    assert llm_cfg.llm.extra_args == ["-np", "1"]
    assert llm_cfg.comfyui.enabled is False

    comfy_cfg = load_config("comfyui-only", env={"NODE_API_KEY": "k"})
    assert comfy_cfg.llm.enabled is False
    assert comfy_cfg.comfyui.enabled is True

    dense_cfg = load_config("llama-dense27b", env={"NODE_API_KEY": "k"})
    assert dense_cfg.llm.enabled is True
    assert dense_cfg.llm.backend == "llama_server"
    assert (
        dense_cfg.llm.model_hf_repo
        == "mradermacher/Huihui-Qwen3.5-27B-abliterated-i1-GGUF:Q4_K_M"
    )
    assert dense_cfg.llm.context_size == 32768
    assert dense_cfg.llm.extra_args == ["-np", "1"]
    assert dense_cfg.comfyui.enabled is True

    vllm_cfg = load_config("vllm-moe", env={"NODE_API_KEY": "k"})
    assert vllm_cfg.llm.enabled is True
    assert vllm_cfg.llm.backend == "vllm"
    assert (
        vllm_cfg.llm.model_hf_repo
        == "cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit"
    )
    assert vllm_cfg.llm.context_size == 32768
    assert vllm_cfg.llm.gpu_memory_utilization == 0.88
    assert vllm_cfg.llm.kv_cache_dtype == "fp8"
    assert vllm_cfg.llm.enable_prefix_caching is True
    assert vllm_cfg.llm.enable_sleep_mode is True
    assert vllm_cfg.llm.enable_speculative is True
    assert vllm_cfg.comfyui.enabled is True


def test_workflows_are_valid_comfyui_json() -> None:
    # 1. UI graph workflow for ComfyUI WebUI
    ui_path = PROJECT_ROOT / "workflows" / "flux_dev_fp8_basic.json"
    assert ui_path.is_file()
    ui_data = json.loads(ui_path.read_text(encoding="utf-8"))

    assert isinstance(ui_data.get("nodes"), list) and len(ui_data["nodes"]) >= 6
    assert isinstance(ui_data.get("links"), list) and len(ui_data["links"]) >= 6
    assert ui_data["last_node_id"] >= len(ui_data["nodes"])
    assert ui_data["last_link_id"] >= len(ui_data["links"])

    node_ids = {node["id"] for node in ui_data["nodes"]}
    node_types = {node["type"] for node in ui_data["nodes"]}
    assert "CheckpointLoaderSimple" in node_types
    assert "KSampler" in node_types
    assert "SaveImage" in node_types

    ckpt_nodes = [
        n for n in ui_data["nodes"] if n["type"] == "CheckpointLoaderSimple"
    ]
    assert ckpt_nodes[0]["widgets_values"] == ["flux1-dev-fp8.safetensors"]

    for link in ui_data["links"]:
        assert link[1] in node_ids
        assert link[3] in node_ids

    # 2. API prompt workflow for /v1/images/generations
    api_path = PROJECT_ROOT / "workflows" / "flux_dev_fp8_api.json"
    assert api_path.is_file()
    api_data = json.loads(api_path.read_text(encoding="utf-8"))
    assert isinstance(api_data, dict)

    api_classes = {node["class_type"] for node in api_data.values()}
    assert {
        "CheckpointLoaderSimple",
        "CLIPTextEncode",
        "FluxGuidance",
        "EmptySD3LatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
    }.issubset(api_classes)
    assert api_data["1"]["inputs"]["ckpt_name"] == "flux1-dev-fp8.safetensors"


def test_colab_notebook_structure_and_params() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "colab_ai_node.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 3

    combined_code = "\n".join(
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "PROFILE" in combined_code and "#@param" in combined_code
    for profile_option in ("default", "llm-only", "comfyui-only", "vllm-moe", "llama-dense27b"):
        assert f'"{profile_option}"' in combined_code
    assert "AUTH_PASSWORD" in combined_code
    assert "HF_TOKEN" in combined_code
    assert "https://github.com/Reikin/colab-ai-node.git" in combined_code
    assert "scripts/bootstrap_colab.sh" in combined_code
    assert "subprocess.Popen" in combined_code
    assert "flush=True" in combined_code
    assert 'env["KEEP_ALIVE"] = "0"' in combined_code
    assert "CalledProcessError" in combined_code
    assert "llama_server.log" in combined_code
    assert "vllm_server.log" in combined_code
    assert "comfyui.log" in combined_code

    bootstrap_sh = (PROJECT_ROOT / "scripts" / "bootstrap_colab.sh").read_text(
        encoding="utf-8"
    )
    assert 'KEEP_ALIVE="${KEEP_ALIVE:-0}"' in bootstrap_sh
    assert 'ENABLE_TUNNEL="${ENABLE_TUNNEL:-1}"' in bootstrap_sh
    assert "HF_HUB_ENABLE_HF_TRANSFER" in bootstrap_sh
    assert "PYTORCH_CUDA_ALLOC_CONF" in bootstrap_sh
    assert "VLLM_USE_V1" in bootstrap_sh
    assert "pip install" in bootstrap_sh and "hf_transfer" in bootstrap_sh
    assert not re.search(r"pip\s+install[^\n]*\bvllm\b", bootstrap_sh)
    assert bootstrap_sh.count("</dev/null") >= 2


def test_colab_cli_ssh_scripts_and_docker_host_gateway() -> None:
    up_script = (PROJECT_ROOT / "scripts" / "colab_up.ps1").read_text(
        encoding="utf-8"
    )
    assert "colab new" in up_script
    assert "colab ssh" in up_script
    assert "--proxy-mode" in up_script
    assert "ENABLE_TUNNEL=0" in up_script
    for profile_option in ("default", "llm-only", "comfyui-only", "vllm-moe", "llama-dense27b"):
        assert f'"{profile_option}"' in up_script
    assert "colab run" not in up_script.lower() or "不使用 colab run" in up_script
    # Ensure colab run is never executed as a command
    assert not re.search(r"&\s*colab\s+run\b", up_script, re.IGNORECASE)

    # Google Colab SSH rejects ssh-rsa; only auto-detect ed25519/ecdsa
    assert '"id_ed25519.pub"' in up_script
    assert '"id_ecdsa.pub"' in up_script
    assert '"id_rsa.pub"' not in up_script
    assert "ssh-keygen -t ed25519" in up_script

    # Verify session pattern matches bracketed `[ai-node]` and bare `ai-node`, not `[ai-node-2]`
    assert r'(?m)(?:^|[\s\[])' in up_script
    assert r'(?:[\s\]]|$)' in up_script
    session_regex = re.compile(
        r"(?m)(?:^|[\s\[])" + re.escape("ai-node") + r"(?:[\s\]]|$)"
    )
    assert session_regex.search(
        "[ai-node] gpu-l4-s-abc123 | Hardware: L4 | Status: active"
    )
    assert session_regex.search("ai-node gpu-l4-s-abc123")
    assert (
        session_regex.search(
            "[ai-node-2] gpu-l4-s-abc123 | Hardware: L4 | Status: active"
        )
        is None
    )

    down_script = (PROJECT_ROOT / "scripts" / "colab_down.ps1").read_text(
        encoding="utf-8"
    )
    assert "colab stop -s" in down_script
    assert "colab stop --all" in down_script


def test_local_proxy_scripts_structure() -> None:
    proxy_up_path = PROJECT_ROOT / "scripts" / "proxy_up.ps1"
    proxy_down_path = PROJECT_ROOT / "scripts" / "proxy_down.ps1"
    assert proxy_up_path.is_file()
    assert proxy_down_path.is_file()

    proxy_up = proxy_up_path.read_text(encoding="utf-8")
    assert "colab_node.local_proxy" in proxy_up
    assert "[int]$Port = 8000" in proxy_up
    assert "[int]$UpstreamPort = 18000" in proxy_up
    assert '[string]$Profile = "default"' in proxy_up
    assert '[string]$Gpu = "L4"' in proxy_up
    assert "[int]$IdleMinutes = 20" in proxy_up
    assert "[switch]$Background" in proxy_up
    assert "colab-local-proxy.log" in proxy_up
    assert "LOCAL_PROXY_PORT" in proxy_up
    assert "LOCAL_PROXY_UPSTREAM_PORT" in proxy_up
    assert "LOCAL_PROXY_IDLE_TIMEOUT_SECONDS" in proxy_up
    for profile_option in (
        "default",
        "llm-only",
        "comfyui-only",
        "vllm-moe",
        "llama-dense27b",
    ):
        assert f'"{profile_option}"' in proxy_up

    proxy_down = proxy_down_path.read_text(encoding="utf-8")
    assert "[switch]$StopColab" in proxy_down
    assert "/proxy/stop" in proxy_down
    assert "colab stop -s" in proxy_down
    assert "colab_node\\.local_proxy" in proxy_down
    assert "$probeHost" in proxy_down
    assert "$pidFromFile" in proxy_down
    assert "$stopResult.stopped" in proxy_down
    assert "colab\\s+ssh\\s+--proxy-mode" in proxy_down


def test_local_docker_compose_valid_yaml() -> None:
    compose_path = PROJECT_ROOT / "local" / "docker-compose.yml"
    assert compose_path.is_file()
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert "open-webui" in compose["services"]
    service = compose["services"]["open-webui"]
    assert "3000:8080" in service["ports"]
    assert "host.docker.internal:host-gateway" in service.get("extra_hosts", [])
    assert any("open-webui-data" in vol for vol in service["volumes"])


def test_smoke_test_script_helpers(tmp_path: Path) -> None:
    script_path = PROJECT_ROOT / "scripts" / "smoke_test.py"
    assert script_path.is_file()
    spec = importlib.util.spec_from_file_location("smoke_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert (
        module.normalize_base_url("https://demo.trycloudflare.com/v1/")
        == "https://demo.trycloudflare.com"
    )

    sample_png = b"\x89PNG\r\n\x1a\nsmoke-test-bytes"
    captured_chat_payloads: list[dict[str, object]] = []
    chat_call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_call_count
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen-test"}]})
        if request.url.path == "/v1/chat/completions":
            chat_call_count += 1
            captured_chat_payloads.append(json.loads(request.content.decode("utf-8")))
            if chat_call_count == 1:
                # Streaming SSE with explicit usage.completion_tokens
                sse_body = (
                    'data: {"choices":[{"delta":{"content":"你好，"}}]}\n\n'
                    'data: {"choices":[{"delta":{"content":"我是測試節點！"}}]}\n\n'
                    'data: {"choices":[],"usage":{"completion_tokens":40}}\n\n'
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=sse_body,
                )
            if chat_call_count == 2:
                # Streaming SSE with reasoning_content only and no usage (estimated by chunks)
                sse_body = (
                    'data: {"choices":[{"delta":{"reasoning_content":"思考後"}}]}\n\n'
                    'data: {"choices":[{"delta":{"reasoning_content":"答案為 391"}}]}\n\n'
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    content=sse_body,
                )
            return httpx.Response(404)
        if request.url.path == "/v1/images/generations":
            return httpx.Response(
                200,
                json={
                    "created": 1700000000,
                    "data": [
                        {"b64_json": base64.b64encode(sample_png).decode("ascii")}
                    ],
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        headers = {"Authorization": "Bearer dummy"}
        # Deterministic clock: start=10.0, first_token=10.25 (TTFT=250ms), end=11.05 (gen=0.8s, 40 tok -> 50 tok/s)
        clock_ticks = iter([10.0, 10.25, 11.05])
        result = module.run_chat_test(
            client,
            "https://demo.trycloudflare.com",
            headers,
            "測試問題",
            clock=lambda: next(clock_ticks),
        )
        assert "測試節點" in result.text
        assert abs(result.ttft_ms - 250.0) < 1e-6
        assert abs(result.generation_seconds - 0.8) < 1e-6
        assert result.output_tokens == 40
        assert result.tokens_estimated is False
        assert abs(result.tokens_per_second - 50.0) < 1e-6
        metrics_str = result.format_metrics()
        assert "250.0 ms" in metrics_str
        assert "50.00 tokens/sec" in metrics_str
        assert captured_chat_payloads[0]["stream"] is True
        assert captured_chat_payloads[0]["stream_options"] == {"include_usage": True}
        assert captured_chat_payloads[0]["max_tokens"] == 1024
        assert captured_chat_payloads[0]["chat_template_kwargs"] == {
            "enable_thinking": False
        }

        # Fallback to reasoning_content when content is empty + estimated token count
        clock_ticks_2 = iter([20.0, 20.1, 20.6])
        fallback_result = module.run_chat_test(
            client,
            "https://demo.trycloudflare.com",
            headers,
            "測試推理回退",
            clock=lambda: next(clock_ticks_2),
        )
        assert "391" in fallback_result.text
        assert fallback_result.text.startswith("[reasoning_content]")
        assert fallback_result.output_tokens == 2
        assert fallback_result.tokens_estimated is True
        assert abs(fallback_result.ttft_ms - 100.0) < 1e-6
        assert abs(fallback_result.tokens_per_second - 4.0) < 1e-6
        assert "估算" in fallback_result.format_metrics()

        out_file = tmp_path / "test_output.png"
        saved = module.run_image_test(
            client,
            "https://demo.trycloudflare.com",
            headers,
            prompt="a cat",
            size="512x512",
            output_path=out_file,
        )
        assert saved.read_bytes() == sample_png


def test_repo_has_no_secrets_and_uses_lf_line_endings() -> None:
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", "dist", "build"}
    checked_files = 0

    for path in PROJECT_ROOT.rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {
            ".gitignore",
            ".gitattributes",
        }:
            continue

        raw_bytes = path.read_bytes()
        assert b"\r\n" not in raw_bytes, f"CRLF detected in {path}"

        text = raw_bytes.decode("utf-8")
        # Avoid false-positive self-match on regex definitions inside this test file
        if path.resolve() != Path(__file__).resolve():
            for pattern in SECRET_PATTERNS:
                match = pattern.search(text)
                assert match is None, (
                    f"Suspected secret matching {pattern.pattern} in {path}"
                )
        checked_files += 1

    assert checked_files >= 15

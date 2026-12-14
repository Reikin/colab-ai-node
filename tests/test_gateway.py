"""Tests for FastAPI Gateway routes, HTTP/SSE proxy, image gen, and WebSocket proxy."""

# 1. Standard Library
import asyncio
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any

# 2. Third-Party Libraries
from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect
import websockets

# 3. Local Application / Library
from colab_node.config import load_config
from colab_node.gateway import (
    _filter_request_headers,
    build_default_vram_manager,
    create_app,
)
from colab_node.modules.base import BaseModule
from colab_node.modules.llm_llama import LlamaServerModule
from colab_node.modules.llm_vllm import VllmServerModule
from colab_node.vram_manager import VRAMManager


TEST_USER = "admin"
TEST_KEY = "gateway-test-key-67890"
FAKE_PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-png-content-for-unit-test"


class UpstreamMockModule(BaseModule):
    """Mock GPU module pointing at an ephemeral local mock server port."""

    def __init__(self, name: str, port: int, enabled: bool = True) -> None:
        self.name = name
        self.host = "127.0.0.1"
        self.port = port
        self.enabled = enabled
        self.startup_timeout_seconds = 5.0
        self.stop_timeout_seconds = 5.0
        self.running = False

    async def install(self) -> None:
        return None

    async def start(self) -> None:
        self.running = True

    async def stop(self) -> None:
        self.running = False

    async def is_healthy(self) -> bool:
        return self.running


def _start_mock_llm_server() -> tuple[ThreadingHTTPServer, int]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps(
                    {
                        "object": "list",
                        "data": [{"id": "qwen3.5-27b-abliterated", "object": "model"}],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            if self.path == "/v1/chat/completions" and payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n',
                    b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ]
                for chunk in chunks:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                return
            if self.path == "/v1/chat/completions":
                body = json.dumps(
                    {
                        "id": "chatcmpl-test",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "17 乘以 23 等於 391。",
                                }
                            }
                        ],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def _start_mock_comfyui_http_server() -> tuple[ThreadingHTTPServer, int, dict[str, Any]]:
    state: dict[str, Any] = {
        "submitted_prompts": [],
        "history_polls": 0,
        "received_headers": [],
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:
            state["received_headers"].append(
                {
                    "path": self.path,
                    "host": self.headers.get("Host"),
                    "origin": self.headers.get("Origin"),
                    "referer": self.headers.get("Referer"),
                }
            )
            if self.path == "/":
                body = b"<html><body>ComfyUI Mock Root</body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path in {"/scripts/app.js", "/assets/index.js"}:
                body = b"console.log('comfyui mock');"
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path.startswith("/history/prompt-test-001"):
                state["history_polls"] += 1
                if state["history_polls"] == 1:
                    # Simulate still running on first poll
                    payload: dict[str, Any] = {}
                else:
                    payload = {
                        "prompt-test-001": {
                            "status": {"status_str": "success", "completed": True},
                            "outputs": {
                                "8": {
                                    "images": [
                                        {
                                            "filename": "flux_test_00001_.png",
                                            "subfolder": "",
                                            "type": "output",
                                        }
                                    ]
                                }
                            },
                        }
                    }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path.startswith("/view?"):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(FAKE_PNG_BYTES)))
                self.end_headers()
                self.wfile.write(FAKE_PNG_BYTES)
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path == "/prompt":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                state["submitted_prompts"].append(payload)
                body = json.dumps({"prompt_id": "prompt-test-001"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, state


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {TEST_KEY}"}


def test_admin_routes_and_switching() -> None:
    cfg = load_config(
        "default", env={"NODE_AUTH_USER": TEST_USER, "NODE_API_KEY": TEST_KEY}
    )
    manager = VRAMManager(
        modules={
            "llm": UpstreamMockModule("llm", 18081),
            "comfyui": UpstreamMockModule("comfyui", 18188),
        },
        health_poll_interval=0.01,
    )
    app = create_app(config=cfg, vram_manager=manager, auto_start=False)

    with TestClient(app) as client:
        # Control panel HTML
        resp = client.get("/admin", headers=_auth_headers())
        assert resp.status_code == 200
        assert "Colab AI Node 控制面板" in resp.text
        assert "切換至 LLM 模式" in resp.text
        assert "切換至 ComfyUI 模式" in resp.text
        assert "卸載釋放 VRAM" in resp.text

        # Status before switching
        status_resp = client.get("/admin/status", headers=_auth_headers())
        assert status_resp.status_code == 200
        assert status_resp.json()["active_module"] is None

        # Switch to llm
        sw_llm = client.post("/admin/switch/llm", headers=_auth_headers())
        assert sw_llm.status_code == 200
        assert sw_llm.json()["active_module"] == "llm"

        # Switch to comfyui
        sw_comfy = client.post("/admin/switch/comfyui", headers=_auth_headers())
        assert sw_comfy.status_code == 200
        assert sw_comfy.json()["active_module"] == "comfyui"

        # Unload
        sw_none = client.post("/admin/switch/none", headers=_auth_headers())
        assert sw_none.status_code == 200
        assert sw_none.json()["active_module"] is None

        # Invalid module returns 400
        sw_bad = client.post("/admin/switch/unknown", headers=_auth_headers())
        assert sw_bad.status_code == 400


def test_v1_proxy_auto_switches_to_llm_and_supports_sse() -> None:
    llm_server, llm_port = _start_mock_llm_server()
    try:
        cfg = load_config(
            "default", env={"NODE_AUTH_USER": TEST_USER, "NODE_API_KEY": TEST_KEY}
        )
        manager = VRAMManager(
            modules={
                "llm": UpstreamMockModule("llm", llm_port),
                "comfyui": UpstreamMockModule("comfyui", 18188),
            },
            health_poll_interval=0.01,
        )
        app = create_app(config=cfg, vram_manager=manager, auto_start=False)

        with TestClient(app) as client:
            assert manager.active_module is None

            # Calling /v1/models auto-switches to LLM
            models_resp = client.get("/v1/models", headers=_auth_headers())
            assert models_resp.status_code == 200
            assert manager.active_module == "llm"
            assert models_resp.json()["data"][0]["id"] == "qwen3.5-27b-abliterated"

            # SSE streaming chat completion
            sse_resp = client.post(
                "/v1/chat/completions",
                headers=_auth_headers(),
                json={
                    "model": "qwen3.5-27b-abliterated",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert sse_resp.status_code == 200
            assert "text/event-stream" in sse_resp.headers["content-type"]
            assert "Hello" in sse_resp.text
            assert "[DONE]" in sse_resp.text
    finally:
        llm_server.shutdown()
        llm_server.server_close()


def test_root_redirects_when_comfyui_inactive_and_proxies_when_active() -> None:
    comfy_server, comfy_port, _ = _start_mock_comfyui_http_server()
    try:
        cfg = load_config(
            "default", env={"NODE_AUTH_USER": TEST_USER, "NODE_API_KEY": TEST_KEY}
        )
        manager = VRAMManager(
            modules={
                "llm": UpstreamMockModule("llm", 18081),
                "comfyui": UpstreamMockModule("comfyui", comfy_port),
            },
            health_poll_interval=0.01,
        )
        app = create_app(config=cfg, vram_manager=manager, auto_start=False)

        with TestClient(app) as client:
            # Activate LLM first; visiting / must redirect to /admin without killing LLM
            client.post("/admin/switch/llm", headers=_auth_headers())
            assert manager.active_module == "llm"

            root_redirect = client.get(
                "/", headers=_auth_headers(), follow_redirects=False
            )
            assert root_redirect.status_code == 302
            assert root_redirect.headers["location"] == "/admin"
            assert manager.active_module == "llm"

            # Switch to ComfyUI; visiting / and /scripts/app.js must proxy transparently
            client.post("/admin/switch/comfyui", headers=_auth_headers())
            root_ok = client.get(
                "/", headers=_auth_headers(), follow_redirects=False
            )
            assert root_ok.status_code == 200
            assert "ComfyUI Mock Root" in root_ok.text

            asset_ok = client.get(
                "/scripts/app.js", headers=_auth_headers(), follow_redirects=False
            )
            assert asset_ok.status_code == 200
            assert "comfyui mock" in asset_ok.text
    finally:
        comfy_server.shutdown()
        comfy_server.server_close()


def test_openai_images_generations_auto_switches_and_returns_b64() -> None:
    comfy_server, comfy_port, state = _start_mock_comfyui_http_server()
    try:
        cfg = load_config(
            "default", env={"NODE_AUTH_USER": TEST_USER, "NODE_API_KEY": TEST_KEY}
        )
        manager = VRAMManager(
            modules={
                "llm": UpstreamMockModule("llm", 18081),
                "comfyui": UpstreamMockModule("comfyui", comfy_port),
            },
            health_poll_interval=0.01,
        )
        app = create_app(
            config=cfg,
            vram_manager=manager,
            auto_start=False,
            image_poll_interval=0.01,
            image_generation_timeout=10.0,
        )

        with TestClient(app) as client:
            # Start in LLM mode first to verify auto-swap to ComfyUI
            client.post("/admin/switch/llm", headers=_auth_headers())
            assert manager.active_module == "llm"

            gen_resp = client.post(
                "/v1/images/generations",
                headers=_auth_headers(),
                json={
                    "prompt": "a red panda sipping coffee",
                    "size": "768x512",
                    "seed": 123456,
                },
            )
            assert gen_resp.status_code == 200
            assert manager.active_module == "comfyui"

            body = gen_resp.json()
            assert isinstance(body["created"], int)
            assert len(body["data"]) == 1
            decoded = base64.b64decode(body["data"][0]["b64_json"])
            assert decoded == FAKE_PNG_BYTES

            # Verify prompt parameters were properly injected into ComfyUI API workflow
            assert len(state["submitted_prompts"]) == 1
            submitted = state["submitted_prompts"][0]["prompt"]
            assert submitted["2"]["inputs"]["text"] == "a red panda sipping coffee"
            assert submitted["5"]["inputs"]["width"] == 768
            assert submitted["5"]["inputs"]["height"] == 512
            assert submitted["6"]["inputs"]["seed"] == 123456
            assert state["history_polls"] >= 2
    finally:
        comfy_server.shutdown()
        comfy_server.server_close()


def test_websocket_auth_and_comfyui_relay() -> None:
    # Spin up an ephemeral real WebSocket echo server on a background thread
    ws_port_holder: dict[str, int] = {}
    ws_received_headers: list[dict[str, str | None]] = []
    ready_event = threading.Event()
    stop_holder: dict[str, Any] = {}

    def _run_ws_server() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        stop_future: asyncio.Future[None] = loop.create_future()
        stop_holder["loop"] = loop
        stop_holder["future"] = stop_future

        async def _handler(websocket: Any) -> None:
            req_headers = websocket.request.headers
            ws_received_headers.append(
                {
                    "host": req_headers.get("Host"),
                    "origin": req_headers.get("Origin"),
                }
            )
            async for message in websocket:
                if isinstance(message, bytes):
                    await websocket.send(b"echo:" + message)
                else:
                    await websocket.send(f"echo:{message}")

        async def _serve() -> None:
            async with websockets.serve(_handler, "127.0.0.1", 0) as server:
                ws_port_holder["port"] = server.sockets[0].getsockname()[1]
                ready_event.set()
                await stop_future

        loop.run_until_complete(_serve())
        loop.close()

    ws_thread = threading.Thread(target=_run_ws_server, daemon=True)
    ws_thread.start()
    assert ready_event.wait(timeout=5.0)

    try:
        cfg = load_config(
            "default", env={"NODE_AUTH_USER": TEST_USER, "NODE_API_KEY": TEST_KEY}
        )
        manager = VRAMManager(
            modules={
                "llm": UpstreamMockModule("llm", 18081),
                "comfyui": UpstreamMockModule("comfyui", ws_port_holder["port"]),
            },
            health_poll_interval=0.01,
        )
        app = create_app(config=cfg, vram_manager=manager, auto_start=False)

        with TestClient(app) as client:
            # 1. Unauthorized WebSocket must be rejected
            with pytest.raises(WebSocketDisconnect) as exc_unauth:
                with client.websocket_connect("/ws"):
                    pass
            assert exc_unauth.value.code == 1008

            # 2. Wrong token must be rejected
            with pytest.raises(WebSocketDisconnect) as exc_bad:
                with client.websocket_connect(
                    "/ws", headers={"Authorization": "Bearer wrong-token"}
                ):
                    pass
            assert exc_bad.value.code == 1008

            # 3. Authorized but ComfyUI inactive -> 1013 Try Again Later
            with pytest.raises(WebSocketDisconnect) as exc_inactive:
                with client.websocket_connect("/ws", headers=_auth_headers()):
                    pass
            assert exc_inactive.value.code == 1013

            # 4. Activate ComfyUI -> authorized WebSocket proxies bidirectionally
            client.post("/admin/switch/comfyui", headers=_auth_headers())
            ws_headers = {
                **_auth_headers(),
                "Origin": "https://demo.trycloudflare.com",
            }
            with client.websocket_connect(
                "/ws?clientId=test-1", headers=ws_headers
            ) as ws:
                ws.send_text("ping-comfy")
                assert ws.receive_text() == "echo:ping-comfy"
                ws.send_bytes(b"\x01\x02\x03")
                assert ws.receive_bytes() == b"echo:\x01\x02\x03"

            expected_host = f"127.0.0.1:{ws_port_holder['port']}"
            assert len(ws_received_headers) == 1
            assert ws_received_headers[0]["host"] == expected_host
            assert ws_received_headers[0]["origin"] == f"http://{expected_host}"
    finally:
        stop_holder["loop"].call_soon_threadsafe(
            stop_holder["future"].set_result, None
        )
        ws_thread.join(timeout=5.0)


def test_filter_request_headers_rewrites_origin_and_referer() -> None:
    upstream_host = "127.0.0.1:8188"

    # Localhost Origin & Referer
    rewritten_local = _filter_request_headers(
        {
            "Host": "127.0.0.1:8000",
            "Origin": "http://127.0.0.1:8000",
            "Referer": "http://127.0.0.1:8000/assets/index.js",
            "Authorization": "Bearer secret",
            "Accept": "*/*",
        },
        upstream_host,
    )
    assert rewritten_local["Host"] == "127.0.0.1:8188"
    assert rewritten_local["Origin"] == "http://127.0.0.1:8188"
    assert rewritten_local["Referer"] == "http://127.0.0.1:8188/assets/index.js"
    assert "Authorization" not in rewritten_local
    assert rewritten_local["Accept"] == "*/*"

    # Cloudflare Tunnel Origin & Referer with query string
    rewritten_tunnel = _filter_request_headers(
        {
            "origin": "https://demo.trycloudflare.com",
            "referer": "https://demo.trycloudflare.com/assets/index.js?v=42",
        },
        upstream_host,
    )
    assert rewritten_tunnel["Host"] == "127.0.0.1:8188"
    assert rewritten_tunnel["Origin"] == "http://127.0.0.1:8188"
    assert (
        rewritten_tunnel["Referer"]
        == "http://127.0.0.1:8188/assets/index.js?v=42"
    )

    # Malformed or relative Referer must be skipped safely
    rewritten_invalid = _filter_request_headers(
        {"Referer": "http://[::1"},
        upstream_host,
    )
    assert "Referer" not in rewritten_invalid
    assert "Origin" not in rewritten_invalid

    rewritten_relative = _filter_request_headers(
        {"Referer": "/assets/index.js"},
        upstream_host,
    )
    assert "Referer" not in rewritten_relative


def test_comfyui_http_proxy_rewrites_origin_and_referer_headers() -> None:
    comfy_server, comfy_port, state = _start_mock_comfyui_http_server()
    try:
        cfg = load_config(
            "default", env={"NODE_AUTH_USER": TEST_USER, "NODE_API_KEY": TEST_KEY}
        )
        manager = VRAMManager(
            modules={
                "llm": UpstreamMockModule("llm", 18081),
                "comfyui": UpstreamMockModule("comfyui", comfy_port),
            },
            health_poll_interval=0.01,
        )
        app = create_app(config=cfg, vram_manager=manager, auto_start=False)
        expected_host = f"127.0.0.1:{comfy_port}"
        expected_origin = f"http://{expected_host}"

        with TestClient(app) as client:
            client.post("/admin/switch/comfyui", headers=_auth_headers())

            # 1. Localhost Origin + Referer
            resp_local = client.get(
                "/assets/index.js",
                headers={
                    **_auth_headers(),
                    "Origin": "http://127.0.0.1:8000",
                    "Referer": "http://127.0.0.1:8000/assets/index.js",
                },
            )
            assert resp_local.status_code == 200
            first_req = state["received_headers"][-1]
            assert first_req["host"] == expected_host
            assert first_req["origin"] == expected_origin
            assert first_req["referer"] == f"{expected_origin}/assets/index.js"

            # 2. Cloudflare Tunnel Origin
            resp_tunnel = client.get(
                "/assets/index.js",
                headers={
                    **_auth_headers(),
                    "Origin": "https://demo.trycloudflare.com",
                    "Referer": "https://demo.trycloudflare.com/assets/index.js",
                },
            )
            assert resp_tunnel.status_code == 200
            second_req = state["received_headers"][-1]
            assert second_req["host"] == expected_host
            assert second_req["origin"] == expected_origin
            assert second_req["referer"] == f"{expected_origin}/assets/index.js"
    finally:
        comfy_server.shutdown()
        comfy_server.server_close()


def test_build_default_vram_manager_and_config_env_overrides() -> None:
    llama_cfg = load_config("default", env={"NODE_API_KEY": TEST_KEY})
    llama_mgr = build_default_vram_manager(llama_cfg)
    assert isinstance(llama_mgr.get_module("llm"), LlamaServerModule)

    vllm_cfg = load_config("vllm-moe", env={"NODE_API_KEY": TEST_KEY})
    vllm_mgr = build_default_vram_manager(vllm_cfg)
    assert isinstance(vllm_mgr.get_module("llm"), VllmServerModule)

    overridden_cfg = load_config(
        "default",
        env={
            "NODE_API_KEY": TEST_KEY,
            "NODE_LLM_BACKEND": "vllm",
            "NODE_LLM_MODEL": "custom/test-moe-awq",
            "VLLM_GPU_MEMORY_UTILIZATION": "0.92",
            "VLLM_KV_CACHE_DTYPE": "auto",
            "ENABLE_SPECULATIVE": "0",
            "NODE_LLM_WARMUP": "0",
        },
    )
    assert overridden_cfg.llm.backend == "vllm"
    assert overridden_cfg.llm.model_hf_repo == "custom/test-moe-awq"
    assert overridden_cfg.llm.gpu_memory_utilization == 0.92
    assert overridden_cfg.llm.kv_cache_dtype == "auto"
    assert overridden_cfg.llm.enable_speculative is False
    assert overridden_cfg.llm.warmup_enabled is False
    assert isinstance(
        build_default_vram_manager(overridden_cfg).get_module("llm"),
        VllmServerModule,
    )

    bad_cfg = load_config(
        "default",
        env={"NODE_API_KEY": TEST_KEY, "NODE_LLM_BACKEND": "unknown_engine"},
    )
    with pytest.raises(ValueError, match="Unsupported LLM backend"):
        build_default_vram_manager(bad_cfg)


def test_admin_displays_llm_backend_and_suspended_state() -> None:
    class SuspendedMockModule(UpstreamMockModule):
        def __init__(self, name: str, port: int) -> None:
            super().__init__(name, port)
            self._suspended = False

        @property
        def is_suspended(self) -> bool:
            return self._suspended

        async def suspend(self) -> None:
            self._suspended = True

        async def resume(self) -> None:
            self._suspended = False
            self.running = True

        async def is_healthy(self) -> bool:
            return self.running and not self._suspended

    cfg = load_config(
        "vllm-moe", env={"NODE_AUTH_USER": TEST_USER, "NODE_API_KEY": TEST_KEY}
    )
    manager = VRAMManager(
        modules={
            "llm": SuspendedMockModule("llm", 18081),
            "comfyui": UpstreamMockModule("comfyui", 18188),
        },
        health_poll_interval=0.01,
    )
    app = create_app(config=cfg, vram_manager=manager, auto_start=False)

    with TestClient(app) as client:
        admin_html = client.get("/admin", headers=_auth_headers())
        assert admin_html.status_code == 200
        assert "vllm" in admin_html.text
        assert "suspended" in admin_html.text

        client.post("/admin/switch/llm", headers=_auth_headers())
        client.post("/admin/switch/comfyui", headers=_auth_headers())

        status_resp = client.get("/admin/status", headers=_auth_headers())
        assert status_resp.status_code == 200
        payload = status_resp.json()
        assert payload["llm_backend"] == "vllm"
        assert payload["modules"]["llm"]["suspended"] is True
        assert payload["modules"]["llm"]["healthy"] is False
        assert payload["modules"]["comfyui"]["suspended"] is False
        assert payload["modules"]["comfyui"]["healthy"] is True

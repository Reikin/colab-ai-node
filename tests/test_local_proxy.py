"""Tests for local Scale-to-Zero auto-wakeup proxy (`colab_node.local_proxy`)."""

# 1. Standard Library
import asyncio
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any

# 2. Third-Party Libraries
from fastapi.testclient import TestClient
import httpx
import pytest
import websockets

# 3. Local Application / Library
from colab_node.config import DEFAULT_LLM_MODEL_HF_REPO
from colab_node.local_proxy import (
    ColabLifecycleManager,
    LocalProxyConfig,
    STATE_CREATING_SESSION,
    STATE_ERROR,
    STATE_IDLE,
    STATE_READY,
    _default_probe_upstream_admin_status,
    _default_run_command,
    _default_spawn_ssh,
    build_ssh_forward_command,
    create_local_proxy_app,
    is_local_control_request,
    load_local_proxy_config,
    resolve_ssh_key_pair,
)


class FakeSSHProcess:
    """Mock async subprocess for SSH local port forwarding."""

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def _start_mock_upstream_gateway(
    expected_api_key: str,
    upstream_model_id: str = "real-upstream-qwen3-30b",
) -> tuple[ThreadingHTTPServer, int, dict[str, Any]]:
    state: dict[str, Any] = {
        "requests": [],
        "chat_payloads": [],
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return None

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization", "")
            return auth == f"Bearer {expected_api_key}"

        def _record(self) -> None:
            state["requests"].append(
                {
                    "method": self.command,
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "host": self.headers.get("Host"),
                    "origin": self.headers.get("Origin"),
                    "referer": self.headers.get("Referer"),
                }
            )

        def do_GET(self) -> None:
            self._record()
            if not self._check_auth():
                self.send_response(401)
                self.end_headers()
                return

            if self.path == "/v1/models":
                body = json.dumps(
                    {
                        "object": "list",
                        "data": [{"id": upstream_model_id, "object": "model"}],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path in {"/", "/admin"}:
                body = f"<html><body>Upstream {self.path} OK</body></html>".encode(
                    "utf-8"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            self._record()
            if not self._check_auth():
                self.send_response(401)
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw.decode("utf-8"))

            if self.path == "/v1/chat/completions":
                state["chat_payloads"].append(payload)
                if payload.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunks = [
                        (
                            'data: {"id":"cmpl-1","object":"chat.completion.chunk",'
                            f'"model":"{payload.get("model")}",'
                            '"choices":[{"index":0,"delta":{"content":"你好"},"finish_reason":null}]}\n\n'
                        ).encode("utf-8"),
                        (
                            'data: {"id":"cmpl-1","object":"chat.completion.chunk",'
                            f'"model":"{payload.get("model")}",'
                            '"choices":[{"index":0,"delta":{"content":"世界"},"finish_reason":"stop"}]}\n\n'
                        ).encode("utf-8"),
                        b"data: [DONE]\n\n",
                    ]
                    for chunk in chunks:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    return

                body = json.dumps(
                    {
                        "id": "cmpl-nonstream",
                        "object": "chat.completion",
                        "model": payload.get("model"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": f"upstream-reply:{payload.get('model')}",
                                },
                                "finish_reason": "stop",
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

            if self.path == "/v1/images/generations":
                body = json.dumps(
                    {
                        "created": 1700000000,
                        "data": [{"b64_json": "ZmFrZS1pbWFnZQ=="}],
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
    return server, port, state


def _get_unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_idle_v1_models_health_status_and_wakeup_html() -> None:
    cfg = LocalProxyConfig(profile="default", default_model_id=DEFAULT_LLM_MODEL_HF_REPO)
    manager = ColabLifecycleManager(cfg)
    app = create_local_proxy_app(config=cfg, manager=manager, start_watchdog=False)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {
            "status": "ok",
            "proxy": True,
            "colab_state": STATE_IDLE,
        }

        status_resp = client.get("/proxy/status")
        assert status_resp.status_code == 200
        status_json = status_resp.json()
        for key in (
            "state",
            "stage_message",
            "session_name",
            "gpu",
            "profile",
            "idle_seconds",
            "idle_timeout_seconds",
            "last_error",
            "active_requests",
            "model_id",
        ):
            assert key in status_json
        assert status_json["state"] == STATE_IDLE
        assert status_json["model_id"] == DEFAULT_LLM_MODEL_HF_REPO

        models_resp = client.get("/v1/models")
        assert models_resp.status_code == 200
        models_json = models_resp.json()
        assert models_json["object"] == "list"
        model_ids = [item["id"] for item in models_json["data"]]
        assert DEFAULT_LLM_MODEL_HF_REPO in model_ids
        assert "colab-llm" in model_ids

        for page_path in ("/", "/admin"):
            page_resp = client.get(page_path)
            assert page_resp.status_code == 200
            assert "text/html" in page_resp.headers["content-type"]
            assert "setInterval(refreshStatus, 3000)" in page_resp.text
            assert "/proxy/start" in page_resp.text
            assert "/proxy/stop" in page_resp.text
            assert "立即開機" in page_resp.text
            assert "立即關機" in page_resp.text


@pytest.mark.asyncio
async def test_idle_chat_completions_instant_wakeup_non_stream_sse_and_single_flight() -> None:
    gate = asyncio.Event()
    start_calls = 0

    async def fake_run_command(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        nonlocal start_calls
        if cmd[:2] == ["colab", "sessions"]:
            start_calls += 1
            await gate.wait()
            return 0, "", ""
        return 0, "", ""

    cfg = LocalProxyConfig(
        profile="default",
        default_model_id=DEFAULT_LLM_MODEL_HF_REPO,
        ready_poll_interval_seconds=0.01,
    )
    manager = ColabLifecycleManager(
        cfg,
        run_command=fake_run_command,
        spawn_ssh=lambda _cmd: asyncio.sleep(0, result=FakeSSHProcess()),
        probe_upstream_models=lambda _url, _key: asyncio.sleep(0, result=(True, ["m1"])),
        resolve_ssh_keys=lambda: ("/tmp/id_ed25519.pub", "/tmp/id_ed25519"),
    )
    app = create_local_proxy_app(config=cfg, manager=manager, start_watchdog=False)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8000"
    ) as client:
        # Fire 5 concurrent requests (mix of non-stream and SSE stream)
        t0 = time.monotonic()
        responses = await asyncio.gather(
            client.post(
                "/v1/chat/completions",
                json={
                    "model": "colab-llm",
                    "messages": [{"role": "user", "content": "hi 1"}],
                    "stream": False,
                },
            ),
            client.post(
                "/v1/chat/completions",
                json={
                    "model": "colab-llm",
                    "messages": [{"role": "user", "content": "hi 2"}],
                    "stream": True,
                },
            ),
            client.post(
                "/v1/chat/completions",
                json={
                    "model": "colab-llm",
                    "messages": [{"role": "user", "content": "hi 3"}],
                },
            ),
            client.post(
                "/v1/chat/completions",
                json={
                    "model": "colab-llm",
                    "messages": [{"role": "user", "content": "hi 4"}],
                    "stream": True,
                },
            ),
            client.post(
                "/v1/images/generations",
                json={"prompt": "a cat"},
            ),
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5

        # Non-stream response
        resp_non_stream = responses[0]
        assert resp_non_stream.status_code == 200
        body = resp_non_stream.json()
        assert body["object"] == "chat.completion"
        content = body["choices"][0]["message"]["content"]
        assert "Colab" in content
        assert "2–3 分鐘" in content
        assert body["choices"][0]["finish_reason"] == "stop"

        # Streaming SSE response
        resp_sse = responses[1]
        assert resp_sse.status_code == 200
        assert "text/event-stream" in resp_sse.headers["content-type"]
        sse_lines = [
            line for line in resp_sse.text.splitlines() if line.startswith("data: ")
        ]
        assert len(sse_lines) == 4
        chunk_role = json.loads(sse_lines[0][6:])
        chunk_content = json.loads(sse_lines[1][6:])
        chunk_stop = json.loads(sse_lines[2][6:])
        assert chunk_role["choices"][0]["delta"]["role"] == "assistant"
        assert "2–3 分鐘" in chunk_content["choices"][0]["delta"]["content"]
        assert chunk_stop["choices"][0]["finish_reason"] == "stop"
        assert sse_lines[3] == "data: [DONE]"

        # Image generation while offline returns 503 with friendly message
        resp_img = responses[4]
        assert resp_img.status_code == 503
        assert "2–3 分鐘" in resp_img.json()["detail"]

        # Yield briefly so background task starts executing fake_run_command
        await asyncio.sleep(0.02)
        assert manager.state == STATE_CREATING_SESSION
        # Single-flight guarantee: only one background startup executed
        assert start_calls == 1

        # Clean up background startup task
        gate.set()
        await manager.close_local_resources()


@pytest.mark.asyncio
async def test_startup_flow_retries_once_on_ssh_404_and_reaches_ready() -> None:
    commands_executed: list[list[str]] = []
    ssh_test_attempts = 0
    probe_attempts = 0
    spawned_ssh_cmds: list[list[str]] = []
    fake_proc = FakeSSHProcess()
    now_value = 100.0

    async def fake_run_command(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        nonlocal ssh_test_attempts
        commands_executed.append(cmd)
        if cmd[:2] == ["colab", "sessions"]:
            return 0, "No active sessions", ""
        if cmd[:3] == ["colab", "--logtostderr", "new"]:
            return 0, "Created session ai-node", ""
        if cmd[:2] == ["colab", "ssh"] and cmd[-1] == "true":
            ssh_test_attempts += 1
            if ssh_test_attempts == 1:
                return 1, "", "Error: POST /colab/ssh returned HTTP 404 Not Found"
            return 0, "", ""
        if cmd[:2] == ["colab", "stop"]:
            return 0, "Stopped", ""
        if cmd[:2] == ["colab", "ssh"] and "bash" in cmd:
            return 0, "Gateway started", ""
        return 0, "", ""

    async def fake_spawn_ssh(cmd: list[str]) -> FakeSSHProcess:
        spawned_ssh_cmds.append(cmd)
        return fake_proc

    async def fake_probe(url: str, api_key: str) -> tuple[bool, list[str]]:
        nonlocal probe_attempts
        probe_attempts += 1
        assert url == "http://127.0.0.1:18000"
        assert len(api_key) >= 24
        if probe_attempts == 1:
            return False, []
        return True, ["qwen3-30b-moe-real"]

    async def fast_sleep(_seconds: float) -> None:
        return None

    cfg = LocalProxyConfig(
        upstream_port=18000,
        session_name="ai-node",
        gpu="L4",
        profile="vllm-moe",
        ready_poll_interval_seconds=0.01,
    )
    manager = ColabLifecycleManager(
        cfg,
        run_command=fake_run_command,
        spawn_ssh=fake_spawn_ssh,
        probe_upstream_models=fake_probe,
        resolve_ssh_keys=lambda: ("/keys/id_ed25519.pub", "/keys/id_ed25519"),
        clock=lambda: now_value,
        sleep=fast_sleep,
    )

    started = await manager.ensure_starting()
    assert started is True
    assert manager._startup_task is not None
    await manager._startup_task

    assert manager.state == STATE_READY
    assert manager.upstream_model_id == "qwen3-30b-moe-real"
    assert manager.last_activity_at == 100.0
    assert len(manager.upstream_api_key) >= 24

    # Verify HTTP 404 triggered stop + second colab new
    new_cmds = [c for c in commands_executed if c[:3] == ["colab", "--logtostderr", "new"]]
    stop_cmds = [c for c in commands_executed if c[:2] == ["colab", "stop"]]
    assert len(new_cmds) == 2
    assert len(stop_cmds) == 1
    assert ssh_test_attempts == 2

    # Verify remote bootstrap script includes ENABLE_TUNNEL=0, KEEP_ALIVE=0, NODE_PROFILE=vllm-moe, NODE_API_KEY
    deploy_cmd = [
        c for c in commands_executed if c[:2] == ["colab", "ssh"] and "bash" in c
    ][0]
    launcher = deploy_cmd[-1]
    b64_token = launcher.split()[1]
    decoded_script = base64.b64decode(b64_token).decode("utf-8")
    assert "ENABLE_TUNNEL=0" in decoded_script
    assert "KEEP_ALIVE=0" in decoded_script
    assert "NODE_PROFILE=vllm-moe" in decoded_script
    assert f"NODE_API_KEY={manager.upstream_api_key}" in decoded_script

    # Verify SSH port forward uses internal port 127.0.0.1:18000 -> 127.0.0.1:8000
    assert len(spawned_ssh_cmds) == 1
    ssh_cmd = spawned_ssh_cmds[0]
    assert "-L" in ssh_cmd
    assert "127.0.0.1:18000:127.0.0.1:8000" in ssh_cmd
    assert "-i" in ssh_cmd and "/keys/id_ed25519" in ssh_cmd
    assert ssh_cmd[-1] == "root@colab"


def test_ready_proxy_injects_bearer_maps_alias_supports_sse_and_refreshes_activity() -> None:
    secret_key = "in-memory-random-upstream-key-123456"
    real_model = "Huihui-Qwen3-30B-A3B-Real"
    server, upstream_port, upstream_state = _start_mock_upstream_gateway(
        expected_api_key=secret_key,
        upstream_model_id=real_model,
    )
    current_time = [500.0]

    try:
        cfg = LocalProxyConfig(upstream_port=upstream_port)
        manager = ColabLifecycleManager(cfg, clock=lambda: current_time[0])
        manager.state = STATE_READY
        manager.upstream_api_key = secret_key
        manager.upstream_model_id = real_model
        manager.last_activity_at = 400.0

        app = create_local_proxy_app(config=cfg, manager=manager, start_watchdog=False)

        with TestClient(app) as client:
            # 1. GET /v1/models forwards with injected Bearer key
            models_resp = client.get("/v1/models")
            assert models_resp.status_code == 200
            assert models_resp.json()["data"][0]["id"] == real_model
            assert manager.last_activity_at == 500.0

            # 2. Non-stream chat with alias `colab-llm` maps to real model and injects Bearer
            current_time[0] = 520.0
            chat_resp = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer client-dummy-key"},
                json={
                    "model": "colab-llm",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            assert chat_resp.status_code == 200
            assert chat_resp.json()["model"] == real_model
            assert upstream_state["chat_payloads"][-1]["model"] == real_model
            assert (
                upstream_state["requests"][-1]["authorization"]
                == f"Bearer {secret_key}"
            )
            assert manager.last_activity_at == 520.0
            assert manager.active_requests == 0

            # 3. Streaming SSE chat with alias `colab-llm`
            current_time[0] = 550.0
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "colab-llm",
                    "messages": [{"role": "user", "content": "stream"}],
                    "stream": True,
                },
            ) as sse_resp:
                assert sse_resp.status_code == 200
                assert "text/event-stream" in sse_resp.headers["content-type"]
                sse_text = "".join(sse_resp.iter_text())
            assert "你好" in sse_text
            assert "世界" in sse_text
            assert "data: [DONE]" in sse_text
            assert upstream_state["chat_payloads"][-1]["model"] == real_model
            assert manager.last_activity_at == 550.0
            assert manager.active_requests == 0

            # 4. /v1/images/generations forwards with Bearer
            current_time[0] = 580.0
            img_resp = client.post(
                "/v1/images/generations",
                json={"prompt": "a mountain"},
            )
            assert img_resp.status_code == 200
            assert img_resp.json()["data"][0]["b64_json"] == "ZmFrZS1pbWFnZQ=="
            assert manager.last_activity_at == 580.0

            # 5. /admin forwards with Origin/Referer rewrite and Bearer injection
            current_time[0] = 600.0
            admin_resp = client.get(
                "/admin",
                headers={
                    "Origin": "http://127.0.0.1:8000",
                    "Referer": "http://127.0.0.1:8000/admin?tab=1",
                },
            )
            assert admin_resp.status_code == 200
            assert "Upstream /admin OK" in admin_resp.text
            last_req = upstream_state["requests"][-1]
            assert last_req["authorization"] == f"Bearer {secret_key}"
            assert last_req["origin"] == f"http://127.0.0.1:{upstream_port}"
            assert last_req["referer"] == f"http://127.0.0.1:{upstream_port}/admin?tab=1"
            assert manager.last_activity_at == 600.0
    finally:
        server.shutdown()
        server.server_close()


def test_ready_websocket_proxy_relays_with_auth_and_updates_activity() -> None:
    secret_key = "ws-upstream-secret-key-987654"
    received_headers: dict[str, str] = {}
    ready_evt = threading.Event()
    stop_evt = threading.Event()
    ws_port_holder: list[int] = []

    def _run_ws_server() -> None:
        async def _serve() -> None:
            async def _handler(ws: Any) -> None:
                req_headers = ws.request.headers
                received_headers["authorization"] = req_headers.get(
                    "Authorization", ""
                )
                received_headers["origin"] = req_headers.get("Origin", "")
                async for msg in ws:
                    await ws.send(f"echo:{msg}")

            async with websockets.serve(_handler, "127.0.0.1", 0) as ws_server:
                ws_port_holder.append(ws_server.sockets[0].getsockname()[1])
                ready_evt.set()
                while not stop_evt.is_set():
                    await asyncio.sleep(0.05)

        asyncio.run(_serve())

    ws_thread = threading.Thread(target=_run_ws_server, daemon=True)
    ws_thread.start()
    assert ready_evt.wait(timeout=5.0)
    ws_port = ws_port_holder[0]

    current_time = [700.0]
    try:
        cfg = LocalProxyConfig(upstream_port=ws_port)
        manager = ColabLifecycleManager(cfg, clock=lambda: current_time[0])
        manager.state = STATE_READY
        manager.upstream_api_key = secret_key
        manager.last_activity_at = 600.0

        app = create_local_proxy_app(config=cfg, manager=manager, start_watchdog=False)
        with TestClient(app) as client:
            with client.websocket_connect("/ws?clientId=abc") as ws:
                current_time[0] = 750.0
                ws.send_text("ping-comfy")
                assert ws.receive_text() == "echo:ping-comfy"

        assert received_headers["authorization"] == f"Bearer {secret_key}"
        assert received_headers["origin"] == f"http://127.0.0.1:{ws_port}"
        assert manager.last_activity_at == 750.0
        assert manager.active_requests == 0
    finally:
        stop_evt.set()
        ws_thread.join(timeout=5.0)


@pytest.mark.asyncio
async def test_idle_watchdog_auto_shutdown_and_manual_proxy_stop() -> None:
    stopped_commands: list[list[str]] = []
    current_time = [1000.0]

    async def fake_run_command(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        stopped_commands.append(cmd)
        return 0, "stopped", ""

    cfg = LocalProxyConfig(
        session_name="ai-node",
        idle_timeout_seconds=1200.0,
        watchdog_interval_seconds=0.05,
    )
    manager = ColabLifecycleManager(
        cfg,
        run_command=fake_run_command,
        clock=lambda: current_time[0],
    )
    fake_proc = FakeSSHProcess()
    manager.state = STATE_READY
    manager.ssh_process = fake_proc
    manager.upstream_api_key = "temporary-secret"
    manager.last_activity_at = 1000.0

    # 1. Before timeout -> does not shut down
    current_time[0] = 2199.0
    assert await manager.check_idle_and_shutdown() is False
    assert manager.state == STATE_READY

    # 2. Past timeout but active request in flight -> does not shut down
    current_time[0] = 2300.0
    manager.active_requests = 1
    assert await manager.check_idle_and_shutdown() is False
    assert manager.state == STATE_READY

    # 3. Past timeout and no active requests -> shuts down SSH + colab stop -> idle
    manager.active_requests = 0
    assert await manager.check_idle_and_shutdown() is True
    assert manager.state == STATE_IDLE
    assert fake_proc.terminated is True
    assert manager.ssh_process is None
    assert manager.upstream_api_key == ""
    assert ["colab", "stop", "-s", "ai-node"] in stopped_commands

    # 4. Manual POST /proxy/stop also terminates SSH and calls colab stop
    fake_proc_2 = FakeSSHProcess()
    manager.state = STATE_READY
    manager.ssh_process = fake_proc_2
    manager.last_activity_at = current_time[0]
    app = create_local_proxy_app(config=cfg, manager=manager, start_watchdog=False)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8000"
    ) as client:
        stop_resp = await client.post("/proxy/stop")
        assert stop_resp.status_code == 200
        stop_json = stop_resp.json()
        assert stop_json["stopped"] is True
        assert stop_json["state"] == STATE_IDLE
        assert fake_proc_2.terminated is True
        assert stopped_commands.count(["colab", "stop", "-s", "ai-node"]) == 2


@pytest.mark.asyncio
async def test_upstream_connection_failure_self_heals_and_allows_rewakeup() -> None:
    dead_port = _get_unused_port()
    gate = asyncio.Event()
    restart_triggered = False

    async def fake_run_command(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        nonlocal restart_triggered
        if cmd[:2] == ["colab", "sessions"]:
            restart_triggered = True
            await gate.wait()
        return 0, "", ""

    cfg = LocalProxyConfig(upstream_port=dead_port)
    manager = ColabLifecycleManager(
        cfg,
        run_command=fake_run_command,
        resolve_ssh_keys=lambda: ("/tmp/id_ed25519.pub", "/tmp/id_ed25519"),
    )
    stale_ssh = FakeSSHProcess()
    manager.state = STATE_READY
    manager.ssh_process = stale_ssh
    manager.upstream_api_key = "stale-key"
    manager.last_activity_at = 10.0

    app = create_local_proxy_app(config=cfg, manager=manager, start_watchdog=False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8000"
    ) as client:
        # Request hits dead upstream -> 502 and self-heals out of ready
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "colab-llm",
                "messages": [{"role": "user", "content": "ping"}],
            },
        )
        assert resp.status_code == 502
        assert manager.state == STATE_ERROR
        assert stale_ssh.terminated is True
        assert manager.ssh_process is None
        assert manager.last_error is not None

        # Next request automatically re-triggers wakeup and reports retry info
        retry_resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "colab-llm",
                "messages": [{"role": "user", "content": "retry"}],
            },
        )
        assert retry_resp.status_code == 200
        retry_content = retry_resp.json()["choices"][0]["message"]["content"]
        assert "重試" in retry_content
        await asyncio.sleep(0.02)
        assert restart_triggered is True
        assert manager.state == STATE_CREATING_SESSION

        gate.set()
        await manager.close_local_resources()


def test_ssh_command_platform_known_hosts_key_resolution_and_env_overrides(
    tmp_path: Path,
) -> None:
    win_cmd = build_ssh_forward_command(
        session_name="ai-node",
        pubkey_path="C:\\Users\\demo\\.ssh\\id_ed25519.pub",
        privkey_path="C:\\Users\\demo\\.ssh\\id_ed25519",
        upstream_port=18000,
        is_windows=True,
    )
    assert "UserKnownHostsFile=NUL" in win_cmd
    assert "ExitOnForwardFailure=yes" in win_cmd
    assert "127.0.0.1:18000:127.0.0.1:8000" in win_cmd
    assert "-i" in win_cmd

    posix_cmd = build_ssh_forward_command(
        session_name="ai-node",
        pubkey_path="/home/demo/.ssh/id_ecdsa.pub",
        privkey_path="/home/demo/.ssh/id_ecdsa",
        upstream_port=19000,
        is_windows=False,
    )
    assert "UserKnownHostsFile=/dev/null" in posix_cmd
    assert "127.0.0.1:19000:127.0.0.1:8000" in posix_cmd

    # Only id_rsa.pub should be rejected
    rsa_dir = tmp_path / "rsa_only"
    rsa_dir.mkdir()
    (rsa_dir / "id_rsa.pub").write_text("ssh-rsa AAAAB3", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        resolve_ssh_key_pair(ssh_dir=rsa_dir)

    # ed25519 pair should be auto-detected
    ed_dir = tmp_path / "ed_dir"
    ed_dir.mkdir()
    (ed_dir / "id_ed25519.pub").write_text("ssh-ed25519 AAAAC3", encoding="utf-8")
    (ed_dir / "id_ed25519").write_text("dummy-placeholder-not-a-key", encoding="utf-8")
    pub, priv = resolve_ssh_key_pair(ssh_dir=ed_dir)
    assert pub.endswith("id_ed25519.pub")
    assert priv is not None and priv.endswith("id_ed25519")

    # Environment variable overrides
    cfg = load_local_proxy_config(
        env={
            "LOCAL_PROXY_HOST": "0.0.0.0",
            "LOCAL_PROXY_PORT": "8088",
            "LOCAL_PROXY_UPSTREAM_PORT": "18888",
            "LOCAL_PROXY_SESSION_NAME": "custom-node",
            "LOCAL_PROXY_GPU": "A100",
            "LOCAL_PROXY_PROFILE": "vllm-moe",
            "LOCAL_PROXY_IDLE_TIMEOUT_SECONDS": "900",
        }
    )
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 8088
    assert cfg.upstream_port == 18888
    assert cfg.session_name == "custom-node"
    assert cfg.gpu == "A100"
    assert cfg.profile == "vllm-moe"
    assert cfg.idle_timeout_seconds == 900.0
    assert cfg.default_model_id == "cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit"
    assert cfg.llm_enabled is True

    # Same host & port, wildcard bind, and localhost/127.0.0.1 collision must raise ValueError
    for bind_host, up_host in (
        ("127.0.0.1", "127.0.0.1"),
        ("0.0.0.0", "127.0.0.1"),
        ("localhost", "127.0.0.1"),
        ("::", "127.0.0.1"),
    ):
        with pytest.raises(ValueError):
            load_local_proxy_config(
                env={
                    "LOCAL_PROXY_HOST": bind_host,
                    "LOCAL_PROXY_PORT": "8000",
                    "LOCAL_PROXY_UPSTREAM_HOST": up_host,
                    "LOCAL_PROXY_UPSTREAM_PORT": "8000",
                }
            )

    # Unsafe session_name must raise ValueError
    with pytest.raises(ValueError):
        LocalProxyConfig(session_name="ai node; rm -rf")


@pytest.mark.asyncio
async def test_default_spawn_ssh_uses_devnull_and_run_command_kills_on_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_kwargs: dict[str, Any] = {}

    async def fake_exec(*args: Any, **kwargs: Any) -> FakeSSHProcess:
        captured_kwargs.update(kwargs)
        return FakeSSHProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    await _default_spawn_ssh(["ssh", "-N", "root@colab"])
    assert captured_kwargs["stdin"] == asyncio.subprocess.DEVNULL
    assert captured_kwargs["stdout"] == asyncio.subprocess.DEVNULL
    assert captured_kwargs["stderr"] == asyncio.subprocess.DEVNULL

    # Verify _default_run_command kills child process on CancelledError
    class HangingProc:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.killed = False
            self.waited = False

        async def communicate(self) -> tuple[bytes, bytes]:
            await asyncio.sleep(30)
            return b"", b""

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        async def wait(self) -> int:
            self.waited = True
            return -9

    hanging = HangingProc()
    run_cmd_kwargs: dict[str, Any] = {}

    async def fake_exec_hanging(*args: Any, **kwargs: Any) -> HangingProc:
        run_cmd_kwargs.update(kwargs)
        return hanging

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_hanging)
    task = asyncio.create_task(_default_run_command(["colab", "new"], timeout=60.0))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run_cmd_kwargs["stdin"] == asyncio.subprocess.DEVNULL
    assert run_cmd_kwargs["stdout"] == asyncio.subprocess.PIPE
    assert run_cmd_kwargs["stderr"] == asyncio.subprocess.PIPE
    assert hanging.killed is True
    assert hanging.waited is True


@pytest.mark.asyncio
async def test_default_run_command_passes_stdin_devnull(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_kwargs: dict[str, Any] = {}

    class QuickProc:
        def __init__(self) -> None:
            self.returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"ok\n", b""

    async def fake_exec(*args: Any, **kwargs: Any) -> QuickProc:
        captured_kwargs.update(kwargs)
        return QuickProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    rc, out, err = await _default_run_command(["colab", "sessions"], timeout=5.0)
    assert rc == 0
    assert out == "ok\n"
    assert err == ""
    assert captured_kwargs["stdin"] == asyncio.subprocess.DEVNULL
    assert captured_kwargs["stdout"] == asyncio.subprocess.PIPE
    assert captured_kwargs["stderr"] == asyncio.subprocess.PIPE


@pytest.mark.asyncio
async def test_concurrent_shutdown_is_single_flight_and_blocks_overlapping_start() -> None:
    stop_gate = asyncio.Event()
    stop_count = 0

    async def fake_run_command(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        nonlocal stop_count
        if cmd[:2] == ["colab", "stop"]:
            stop_count += 1
            await stop_gate.wait()
            return 0, "stopped", ""
        return 0, "", ""

    cfg = LocalProxyConfig(session_name="ai-node")
    manager = ColabLifecycleManager(cfg, run_command=fake_run_command)
    manager.state = STATE_READY
    manager.last_activity_at = 10.0

    t1 = asyncio.create_task(manager.shutdown_colab(reason="manual"))
    t2 = asyncio.create_task(manager.shutdown_colab(reason="manual"))
    await asyncio.sleep(0.02)

    # While shutdown is running, ensure_starting must not start a competing task
    assert await manager.ensure_starting() is False

    stop_gate.set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert stop_count == 1
    assert r1["state"] == STATE_IDLE
    assert r2["state"] == STATE_IDLE
    assert manager.state == STATE_IDLE


@pytest.mark.asyncio
async def test_http_timeout_and_ws_invalid_status_do_not_kill_healthy_tunnel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = LocalProxyConfig(upstream_port=18999)
    manager = ColabLifecycleManager(cfg)
    ssh_proc = FakeSSHProcess()
    manager.state = STATE_READY
    manager.ssh_process = ssh_proc
    manager.upstream_api_key = "healthy-key-123"
    manager.last_activity_at = 50.0
    app = create_local_proxy_app(config=cfg, manager=manager, start_watchdog=False)

    # 1. HTTP ReadTimeout should return 504 and keep state=ready and ssh alive
    original_send = httpx.AsyncClient.send

    async def raise_read_timeout(
        self: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        if request.url.port == 18999:
            raise httpx.ReadTimeout("slow inference", request=request)
        return await original_send(self, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", raise_read_timeout)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8000"
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "colab-llm", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 504
        assert manager.state == STATE_READY
        assert ssh_proc.terminated is False
        assert manager.active_requests == 0

    # 2. WebSocket InvalidStatus (HTTP 403 when ComfyUI inactive) must keep tunnel alive
    class RejectingWSConnect:
        async def __aenter__(self) -> Any:
            fake_resp = websockets.Response(
                403, "Forbidden", websockets.Headers()
            )
            raise websockets.exceptions.InvalidStatus(fake_resp)

        async def __aexit__(self, *args: Any) -> None:
            return None

    monkeypatch.setattr(websockets, "connect", lambda *a, **kw: RejectingWSConnect())
    with TestClient(app) as sync_client:
        with sync_client.websocket_connect("/ws") as ws:
            msg = ws.receive()
            assert msg["type"] == "websocket.close"
            assert msg["code"] == 1013
        # While app is still running, healthy tunnel must remain intact
        assert manager.state == STATE_READY
        assert ssh_proc.terminated is False
        assert manager.active_requests == 0

    # After TestClient exits lifespan, local SSH resource is cleaned up cleanly
    assert ssh_proc.terminated is True


@pytest.mark.asyncio
async def test_comfyui_only_profile_uses_admin_status_probe_and_redacts_api_key_on_error() -> None:
    cfg = load_local_proxy_config(env={"LOCAL_PROXY_PROFILE": "comfyui-only"})
    assert cfg.llm_enabled is False
    manager = ColabLifecycleManager(cfg)
    assert manager._probe_upstream_models is _default_probe_upstream_admin_status

    # Verify bootstrap error redacts NODE_API_KEY, HF_TOKEN, and base64 payload from last_error
    leaked_key: list[str] = []
    leaked_b64: list[str] = []
    fake_hf_secret = "test_token_value_not_a_real_secret_xyz"

    async def fake_run_command(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        if cmd[:2] == ["colab", "sessions"]:
            return 0, "[ai-node] active", ""
        if cmd[:2] == ["colab", "ssh"] and cmd[-1] == "true":
            return 0, "", ""
        if cmd[:2] == ["colab", "ssh"] and "bash" in cmd:
            b64_token = cmd[-1].split()[1]
            leaked_b64.append(b64_token)
            decoded = base64.b64decode(b64_token).decode("utf-8")
            for line in decoded.splitlines():
                if line.startswith("export NODE_API_KEY="):
                    leaked_key.append(line.split("=", 1)[1].strip("'\""))
            return (
                1,
                f"failed key={leaked_key[0]} hf={fake_hf_secret} b64={b64_token}",
                "",
            )
        return 0, "", ""

    mgr = ColabLifecycleManager(
        LocalProxyConfig(profile="default", hf_token=fake_hf_secret),
        run_command=fake_run_command,
        resolve_ssh_keys=lambda: ("/tmp/id_ed25519.pub", "/tmp/id_ed25519"),
    )
    await mgr.ensure_starting()
    assert mgr._startup_task is not None
    await mgr._startup_task
    assert mgr.state == STATE_ERROR
    err_text = mgr.last_error or ""
    assert leaked_key and leaked_key[0] not in err_text
    assert fake_hf_secret not in err_text
    assert leaked_b64 and leaked_b64[0] not in err_text
    assert "***" in err_text

    # Verify _default_run_command timeout message omits sensitive tail arguments
    class SlowProc:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.killed = False

        async def communicate(self) -> tuple[bytes, bytes]:
            await asyncio.sleep(5)
            return b"", b""

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        async def wait(self) -> int:
            return -9

    slow_proc = SlowProc()

    async def fake_exec_slow(*args: Any, **kwargs: Any) -> SlowProc:
        return slow_proc

    original_exec = asyncio.create_subprocess_exec
    asyncio.create_subprocess_exec = fake_exec_slow  # type: ignore[assignment]
    try:
        with pytest.raises(TimeoutError) as exc_info:
            await _default_run_command(
                ["colab", "ssh", "--", "bash", "-lc", "echo SUPER_SECRET_BASE64"],
                timeout=0.01,
            )
    finally:
        asyncio.create_subprocess_exec = original_exec  # type: ignore[assignment]
    assert slow_proc.killed is True
    assert "SUPER_SECRET_BASE64" not in str(exc_info.value)
    assert "colab ssh" in str(exc_info.value)



@pytest.mark.asyncio
async def test_stale_error_state_is_stopped_by_watchdog_to_avoid_billing() -> None:
    stopped_commands: list[list[str]] = []
    current_time = [100.0]

    async def fake_run_command(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        stopped_commands.append(cmd)
        return 0, "stopped", ""

    cfg = LocalProxyConfig(session_name="ai-node", idle_timeout_seconds=1200.0)
    manager = ColabLifecycleManager(
        cfg, run_command=fake_run_command, clock=lambda: current_time[0]
    )
    manager.state = STATE_READY
    manager.ssh_process = FakeSSHProcess()
    manager.last_activity_at = 100.0

    await manager.mark_upstream_disconnected("connection reset")
    assert manager.state == STATE_ERROR
    assert manager.error_since == 100.0

    current_time[0] = 1299.0
    assert await manager.check_idle_and_shutdown() is False
    assert stopped_commands == []

    current_time[0] = 1300.0
    assert await manager.check_idle_and_shutdown() is True
    assert ["colab", "stop", "-s", "ai-node"] in stopped_commands
    assert manager.state == STATE_IDLE
    assert manager.error_since is None


@pytest.mark.asyncio
async def test_cancelled_shutdown_caller_does_not_leave_state_stuck_stopping() -> None:
    stop_gate = asyncio.Event()
    stop_count = 0

    async def fake_run_command(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        nonlocal stop_count
        if cmd[:2] == ["colab", "stop"]:
            await stop_gate.wait()
            stop_count += 1
        return 0, "", ""

    cfg = LocalProxyConfig(session_name="ai-node")
    manager = ColabLifecycleManager(cfg, run_command=fake_run_command)
    manager.state = STATE_READY
    manager.last_activity_at = 10.0

    caller = asyncio.create_task(manager.shutdown_colab(reason="manual"))
    await asyncio.sleep(0.02)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    # The shielded shutdown flow must keep running and still call `colab stop`.
    stop_gate.set()
    assert manager._shutdown_task is not None
    await manager._shutdown_task
    assert stop_count == 1
    assert manager.state == STATE_IDLE

    # Cancelling the flow itself must also leave STOPPING.
    stop_gate.clear()
    manager.state = STATE_READY
    flow_caller = asyncio.create_task(manager.shutdown_colab(reason="manual"))
    await asyncio.sleep(0.02)
    assert manager._shutdown_task is not None
    manager._shutdown_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flow_caller
    assert manager.state == STATE_ERROR
    assert manager.error_since is not None
    assert await manager.ensure_starting() is True
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_failed_colab_stop_stays_error_and_watchdog_retries() -> None:
    current_time = [0.0]
    stop_results = [(1, "", "quota api down"), (0, "stopped", "")]
    stop_calls = 0

    async def fake_run_command(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        nonlocal stop_calls
        if cmd[:2] == ["colab", "stop"]:
            stop_calls += 1
            return stop_results[stop_calls - 1]
        return 0, "", ""

    cfg = LocalProxyConfig(session_name="ai-node", idle_timeout_seconds=1200.0)
    manager = ColabLifecycleManager(
        cfg, run_command=fake_run_command, clock=lambda: current_time[0]
    )
    manager.state = STATE_READY
    manager.last_activity_at = 0.0

    snapshot = await manager.shutdown_colab(reason="manual")
    assert snapshot["state"] == STATE_ERROR
    assert manager.error_since == 0.0

    current_time[0] = 1200.0
    assert await manager.check_idle_and_shutdown() is True
    assert stop_calls == 2
    assert manager.state == STATE_IDLE
    assert manager.error_since is None


@pytest.mark.asyncio
async def test_proxy_stop_reports_not_stopped_when_colab_stop_fails() -> None:
    async def fake_run_command(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        if cmd[:2] == ["colab", "stop"]:
            return 1, "", "network down"
        return 0, "", ""

    cfg = LocalProxyConfig(session_name="ai-node")
    manager = ColabLifecycleManager(cfg, run_command=fake_run_command)
    manager.state = STATE_READY
    manager.last_activity_at = 1.0
    app = create_local_proxy_app(config=cfg, manager=manager, start_watchdog=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as client:
        resp = await client.post("/proxy/stop")
    assert resp.status_code == 200
    body = resp.json()
    assert body["stopped"] is False
    assert body["state"] == STATE_ERROR


def test_is_local_control_request_rules() -> None:
    assert is_local_control_request("127.0.0.1", None) is True
    assert is_local_control_request("::1", "http://localhost:8000") is True
    assert is_local_control_request("127.0.0.1", "http://127.0.0.1:3000") is True
    assert is_local_control_request("127.0.0.1", "https://evil.example") is False
    assert is_local_control_request("127.0.0.1", "null") is False
    assert is_local_control_request("192.168.1.20", None) is False
    assert is_local_control_request(None, None) is False
    # Regression: prefix tricks must not pass as loopback origins.
    for bad in (
        "http://127.0.0.1.evil.com",
        "http://127.evil.com",
        "http://localhost.evil.com",
        "http://localhost@evil.example",
        "http://[::1",
    ):
        assert is_local_control_request("127.0.0.1", bad) is False, bad
    assert is_local_control_request("127.0.0.1", "http://[::1]:8000") is True
    assert is_local_control_request("::ffff:127.0.0.1", None) is True
    assert is_local_control_request("127.0.0.2", None) is True


@pytest.mark.asyncio
async def test_proxy_control_endpoints_reject_cross_site_and_remote_clients() -> None:
    commands: list[list[str]] = []

    async def fake_run_command(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        commands.append(cmd)
        return 0, "", ""

    cfg = LocalProxyConfig(session_name="ai-node")
    manager = ColabLifecycleManager(cfg, run_command=fake_run_command)
    manager.state = STATE_READY
    manager.last_activity_at = 1.0
    app = create_local_proxy_app(config=cfg, manager=manager, start_watchdog=False)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as client:
        for path in ("/proxy/start", "/proxy/stop"):
            resp = await client.post(path, headers={"Origin": "https://evil.example"})
            assert resp.status_code == 403
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("192.168.1.20", 5555)),
        base_url="http://127.0.0.1:8000",
    ) as client:
        for path in ("/proxy/start", "/proxy/stop"):
            assert (await client.post(path)).status_code == 403
    assert commands == []
    assert manager.state == STATE_READY

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as client:
        ok = await client.post(
            "/proxy/stop", headers={"Origin": "http://127.0.0.1:8000"}
        )
    assert ok.status_code == 200
    assert ok.json()["stopped"] is True

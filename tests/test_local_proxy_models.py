"""Tests for selectable LLM profiles (model picker) in the local auto-wakeup proxy."""

# 1. Standard Library
import asyncio
import base64
from pathlib import Path
from typing import Any

# 2. Third-Party Libraries
from fastapi.testclient import TestClient
import httpx
import pytest

# 3. Local Application / Library
from colab_node.local_proxy import (
    ColabLifecycleManager,
    create_local_proxy_app,
    LocalProxyConfig,
    STATE_ERROR,
    STATE_IDLE,
    STATE_READY,
)
from colab_node.local_proxy.catalog import (
    discover_profile_models,
    ProfileModel,
    profile_model_id,
)
from test_local_proxy import _start_mock_upstream_gateway


CATALOG = (
    ProfileModel(profile="default", hf_repo="repo/default-gguf", backend="llama_server"),
    ProfileModel(profile="vllm-moe", hf_repo="repo/moe-awq", backend="vllm"),
    ProfileModel(profile="llama-dense27b", hf_repo="repo/dense-gguf", backend="llama_server"),
)


class FakeSSHProcess:
    def __init__(self) -> None:
        self.returncode: int | None = None

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode or 0


class FakeColab:
    """Scripted colab CLI: records bootstrapped profiles and stop calls."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.booted_profiles: list[str] = []
        self.stop_gate = asyncio.Event()
        self.stop_gate.set()

    async def run(self, cmd: list[str], timeout: float | None = None) -> tuple[int, str, str]:
        self.commands.append(cmd)
        if cmd[:2] == ["colab", "sessions"]:
            # Real colab CLI output when the server holds no assignments.
            return 0, "[colab] No active sessions found on server.\n", ""
        if cmd[:2] == ["colab", "stop"]:
            await self.stop_gate.wait()
            return 0, "Stopped", ""
        if cmd[:2] == ["colab", "ssh"] and "bash" in cmd:
            script = base64.b64decode(cmd[-1].split()[1]).decode("utf-8")
            for line in script.splitlines():
                if line.startswith("export NODE_PROFILE="):
                    self.booted_profiles.append(line.split("=", 1)[1])
            return 0, "Gateway started", ""
        return 0, "", ""

    @property
    def stop_count(self) -> int:
        return sum(1 for c in self.commands if c[:2] == ["colab", "stop"])


def _make_manager(colab: FakeColab, profile: str = "default") -> ColabLifecycleManager:
    async def spawn(_cmd: list[str]) -> FakeSSHProcess:
        return FakeSSHProcess()

    async def probe(_url: str, _key: str) -> tuple[bool, list[str]]:
        return True, [f"real-model-of-{manager.active_profile}"]

    async def fast_sleep(_s: float) -> None:
        await asyncio.sleep(0)

    cfg = LocalProxyConfig(
        profile=profile,
        default_model_id="repo/default-gguf",
        model_catalog=CATALOG,
        ready_poll_interval_seconds=0.01,
    )
    manager = ColabLifecycleManager(
        cfg,
        run_command=colab.run,
        spawn_ssh=spawn,
        probe_upstream_models=probe,
        resolve_ssh_keys=lambda: ("/k/id_ed25519.pub", "/k/id_ed25519"),
        sleep=fast_sleep,
    )
    return manager


async def _wait_until(predicate: Any, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.005)


def _chat(model: str, stream: bool = False) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": stream}


def test_discover_profile_models_lists_only_llm_profiles() -> None:
    models = discover_profile_models()
    profiles = {m.profile for m in models}
    assert {"default", "vllm-moe", "llama-dense27b", "llm-only"} <= profiles
    assert "comfyui-only" not in profiles
    assert all(m.model_id == profile_model_id(m.profile) for m in models)
    vllm = next(m for m in models if m.profile == "vllm-moe")
    assert vllm.backend == "vllm"
    assert "AWQ" in vllm.hf_repo


@pytest.mark.asyncio
async def test_idle_models_list_every_profile_and_switching_idle_boots_selected_profile() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    app = create_local_proxy_app(config=manager.config, manager=manager, start_watchdog=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as client:
        ids = [m["id"] for m in (await client.get("/v1/models")).json()["data"]]
        assert {"colab-llm", "colab-default", "colab-vllm-moe", "colab-llama-dense27b"} <= set(ids)

        resp = await client.post("/v1/chat/completions", json=_chat("colab-vllm-moe"))
        assert resp.status_code == 200
        assert manager.active_profile == "vllm-moe"
        await _wait_until(lambda: manager.state == STATE_READY)

    assert colab.booted_profiles == ["vllm-moe"]
    assert colab.stop_count == 0
    assert manager.upstream_model_id == "real-model-of-vllm-moe"
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_switch_while_ready_stops_then_boots_new_profile_once_for_concurrent_requests() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)
    assert colab.booted_profiles == ["default"]

    colab.stop_gate.clear()  # hold shutdown so concurrent requests overlap the switch
    app = create_local_proxy_app(config=manager.config, manager=manager, start_watchdog=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as client:
        responses = await asyncio.gather(
            client.post("/v1/chat/completions", json=_chat("colab-llama-dense27b")),
            client.post("/v1/chat/completions", json=_chat("colab-llama-dense27b", stream=True)),
            client.post("/v1/chat/completions", json=_chat("colab-llm")),
        )
        for resp in responses:
            assert resp.status_code == 200
        assert "切換模型" in responses[0].json()["choices"][0]["message"]["content"]
        assert manager.is_switching

        colab.stop_gate.set()
        await _wait_until(lambda: manager.state == STATE_READY and not manager.is_switching)

    assert colab.stop_count == 1
    assert colab.booted_profiles == ["default", "llama-dense27b"]
    assert manager.active_profile == "llama-dense27b"
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_latest_requested_profile_wins_during_switch() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    colab.stop_gate.clear()
    assert await manager.request_profile("vllm-moe") == "switching"
    assert await manager.request_profile("llama-dense27b") == "switching"
    colab.stop_gate.set()
    await _wait_until(lambda: manager.state == STATE_READY and not manager.is_switching)

    assert colab.booted_profiles == ["default", "llama-dense27b"]
    assert colab.stop_count == 1
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_manual_stop_cancels_pending_switch_and_does_not_boot_new_vm() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    colab.stop_gate.clear()
    assert await manager.request_profile("vllm-moe") == "switching"
    await asyncio.sleep(0.01)
    stop_task = asyncio.create_task(manager.shutdown_colab(reason="manual"))
    await asyncio.sleep(0.01)
    colab.stop_gate.set()
    await stop_task
    await asyncio.sleep(0.05)

    assert manager.state == STATE_IDLE
    assert not manager.is_switching
    assert colab.booted_profiles == ["default"]
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_ready_maps_active_profile_ids_and_lists_catalog_after_upstream_models() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    manager.state = STATE_READY
    manager.upstream_model_id = "real-upstream-id"
    manager.upstream_api_key = "k"

    assert manager.resolve_upstream_model("colab-default") == "real-upstream-id"
    assert manager.resolve_upstream_model("colab-llm") == "real-upstream-id"
    assert manager.resolve_upstream_model("repo/default-gguf") == "real-upstream-id"
    assert manager.profile_for_model("colab-default") == "default"
    assert manager.profile_for_model("colab-llm") is None
    assert manager.profile_for_model("something-else") is None
    assert await manager.request_profile("default") == "active"
    assert not manager.is_switching


@pytest.mark.asyncio
async def test_proxy_start_with_profile_switches_and_rejects_unknown_profile() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    app = create_local_proxy_app(config=manager.config, manager=manager, start_watchdog=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as client:
        page = await client.get("/")
        assert 'id="profile-select"' in page.text

        bad = await client.post("/proxy/start", json={"profile": "no-such-profile"})
        assert bad.status_code == 400
        assert colab.commands == []

        ok = await client.post("/proxy/start", json={"profile": "vllm-moe"})
        assert ok.status_code == 200
        body = ok.json()
        assert body["started"] is True
        assert body["profile"] == "vllm-moe"
        assert {p["model_id"] for p in body["available_profiles"]} == {
            "colab-default",
            "colab-vllm-moe",
            "colab-llama-dense27b",
        }
        await _wait_until(lambda: manager.state == STATE_READY)
    assert colab.booted_profiles == ["vllm-moe"]
    await manager.close_local_resources()


def test_ready_models_keep_upstream_first_and_append_catalog_ids() -> None:
    key = "in-memory-upstream-key-for-models-test"
    server, upstream_port, _state = _start_mock_upstream_gateway(
        expected_api_key=key, upstream_model_id="real-upstream-id"
    )
    try:
        cfg = LocalProxyConfig(upstream_port=upstream_port, model_catalog=CATALOG)
        manager = ColabLifecycleManager(cfg)
        manager.state = STATE_READY
        manager.upstream_api_key = key
        manager.upstream_model_id = "real-upstream-id"
        app = create_local_proxy_app(config=cfg, manager=manager, start_watchdog=False)
        with TestClient(app) as client:
            resp = client.get("/v1/models")
        assert resp.status_code == 200
        ids = [m["id"] for m in resp.json()["data"]]
        assert ids[0] == "real-upstream-id"
        assert {"colab-llm", "colab-default", "colab-vllm-moe", "colab-llama-dense27b"} <= set(ids)
        assert len(ids) == len(set(ids))
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_cross_site_chat_cannot_trigger_model_switch() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    app = create_local_proxy_app(config=manager.config, manager=manager, start_watchdog=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as client:
        await client.post(
            "/v1/chat/completions",
            content=b'{"model": "colab-vllm-moe", "messages": []}',
            headers={"Origin": "https://evil.example", "Content-Type": "text/plain"},
        )
    assert not manager.is_switching
    assert manager.active_profile == "default"
    assert colab.stop_count == 0
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_failed_stop_aborts_switch_and_never_boots_second_vm() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    original_run = colab.run

    async def failing_stop(cmd: list[str], timeout: float | None = None) -> tuple[int, str, str]:
        if cmd[:2] == ["colab", "stop"]:
            colab.commands.append(cmd)
            return 1, "", "stop failed"
        if cmd[:2] == ["colab", "sessions"]:
            return 0, "ai-node  L4  RUNNING", ""  # the VM is still alive
        return await original_run(cmd, timeout)

    manager._run_command = failing_stop
    assert await manager.request_profile("vllm-moe") == "switching"
    await _wait_until(lambda: not manager.is_switching)

    assert manager.state == STATE_ERROR
    assert manager.active_profile == "default"
    assert manager.pending_profile is None
    assert colab.booted_profiles == ["default"]
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_manual_stop_during_switch_reports_stopped_message() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    colab.stop_gate.clear()
    await manager.request_profile("vllm-moe")
    await asyncio.sleep(0.01)
    stop_task = asyncio.create_task(manager.shutdown_colab(reason="manual"))
    await asyncio.sleep(0.01)
    colab.stop_gate.set()
    snapshot = await stop_task

    assert snapshot["state"] == STATE_IDLE
    assert "重新開機" not in snapshot["stage_message"]
    assert manager.stage_message == "Colab 已關機，待命中。"
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_selecting_other_profile_while_stopping_only_retargets() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    colab.stop_gate.clear()
    stop_task = asyncio.create_task(manager.shutdown_colab(reason="manual"))
    await asyncio.sleep(0.01)
    assert await manager.request_profile("vllm-moe") == "active"
    assert not manager.is_switching
    colab.stop_gate.set()
    await stop_task
    await asyncio.sleep(0.05)

    assert manager.state == STATE_IDLE
    assert manager.active_profile == "vllm-moe"
    assert colab.booted_profiles == ["default"]
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_pending_switch_blocks_forwarding_to_old_vm() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    colab.stop_gate.clear()
    await manager.request_profile("vllm-moe")
    assert manager.is_ready and not manager.is_serving

    app = create_local_proxy_app(config=manager.config, manager=manager, start_watchdog=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as client:
        img = await client.post("/v1/images/generations", json={"prompt": "x"})
        assert img.status_code == 503
        models = await client.get("/v1/models")
        assert "colab-vllm-moe" in [m["id"] for m in models.json()["data"]]
    colab.stop_gate.set()
    await _wait_until(lambda: manager.is_serving)
    await manager.close_local_resources()


def test_ready_models_fall_back_when_upstream_returns_error() -> None:
    key = "in-memory-upstream-key-for-fallback-test"
    server, upstream_port, _state = _start_mock_upstream_gateway(expected_api_key=key)
    try:
        cfg = LocalProxyConfig(upstream_port=upstream_port, model_catalog=CATALOG)
        manager = ColabLifecycleManager(cfg)
        manager.state = STATE_READY
        manager.upstream_api_key = "wrong-key-so-upstream-returns-401"
        app = create_local_proxy_app(config=cfg, manager=manager, start_watchdog=False)
        with TestClient(app) as client:
            resp = client.get("/v1/models")
        assert resp.status_code == 200
        ids = [m["id"] for m in resp.json()["data"]]
        assert {"colab-llm", "colab-vllm-moe"} <= set(ids)
        assert manager.active_requests == 0
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_switch_proceeds_when_failed_stop_is_because_session_is_gone() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    original_run = colab.run

    async def stop_fails_session_gone(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        if cmd[:2] == ["colab", "stop"]:
            colab.commands.append(cmd)
            return 1, "", "[colab] Session 'ai-node' not found."
        return await original_run(cmd, timeout)  # sessions -> no assignments

    manager._run_command = stop_fails_session_gone
    assert await manager.request_profile("vllm-moe") == "switching"
    await _wait_until(lambda: manager.state == STATE_READY and not manager.is_switching)

    assert colab.booted_profiles == ["default", "vllm-moe"]
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_override_is_cleared_when_manual_stop_during_switch_fails() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    original_run = colab.run
    stop_gate = asyncio.Event()

    async def slow_failing_stop(
        cmd: list[str], timeout: float | None = None
    ) -> tuple[int, str, str]:
        if cmd[:2] == ["colab", "stop"]:
            colab.commands.append(cmd)
            await stop_gate.wait()
            return 1, "", "stop failed"
        if cmd[:2] == ["colab", "sessions"]:
            return 0, "ai-node  L4  RUNNING", ""
        return await original_run(cmd, timeout)

    manager._run_command = slow_failing_stop
    await manager.request_profile("vllm-moe")
    await asyncio.sleep(0.01)
    stop_task = asyncio.create_task(manager.shutdown_colab(reason="manual"))
    await asyncio.sleep(0.01)
    # F3: the cancelled switch is dropped at once, so new picks only retarget.
    assert not manager.is_switching
    assert await manager.request_profile("llama-dense27b") == "active"
    stop_gate.set()
    await stop_task

    assert manager.state == STATE_ERROR
    assert manager._shutdown_reason_override is None
    assert manager.pending_profile is None  # F4: dropped because the stop failed
    assert manager.active_profile == "default"
    assert colab.booted_profiles == ["default"]
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_cross_site_switch_request_is_rejected_with_403() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    app = create_local_proxy_app(config=manager.config, manager=manager, start_watchdog=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json=_chat("colab-vllm-moe"),
            headers={"Origin": "https://evil.example"},
        )
    assert resp.status_code == 403
    assert manager.active_profile == "default"
    assert colab.commands == []


def test_discover_skips_unreadable_profiles(tmp_path: Path) -> None:
    (tmp_path / "broken.yaml").write_text("modules: [unclosed", encoding="utf-8")
    assert discover_profile_models(tmp_path) == ()


@pytest.mark.asyncio
async def test_unnamed_orphan_assignment_never_counts_as_stopped() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    original_run = colab.run

    async def orphan_left(cmd: list[str], timeout: float | None = None) -> tuple[int, str, str]:
        if cmd[:2] == ["colab", "stop"]:
            colab.commands.append(cmd)
            return 1, "", "[colab] Session 'ai-node' not found."
        if cmd[:2] == ["colab", "sessions"]:
            return 0, "[?] gpu-l4-s-abc123 | Hardware: L4 GPU\n", ""
        return await original_run(cmd, timeout)

    manager._run_command = orphan_left
    assert await manager.request_profile("vllm-moe") == "switching"
    await _wait_until(lambda: not manager.is_switching)

    assert manager.state == STATE_ERROR
    assert colab.booted_profiles == ["default"]  # no second L4 while an orphan may bill
    snapshot = await manager.shutdown_colab(reason="manual")
    assert snapshot["state"] == STATE_ERROR
    assert snapshot["last_error"]
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_reselecting_active_profile_while_stopping_clears_retarget() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    colab.stop_gate.clear()
    stop_task = asyncio.create_task(manager.shutdown_colab(reason="manual"))
    await asyncio.sleep(0.01)
    await manager.request_profile("vllm-moe")
    assert manager.get_status_snapshot()["pending_profile"] == "vllm-moe"
    await manager.request_profile("default")
    colab.stop_gate.set()
    await stop_task

    assert manager.active_profile == "default"
    assert manager.pending_profile is None
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_cross_site_cannot_redirect_a_switch_in_progress() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    colab.stop_gate.clear()
    await manager.request_profile("vllm-moe")
    app = create_local_proxy_app(config=manager.config, manager=manager, start_watchdog=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            content=b'{"model": "colab-default", "messages": []}',
            headers={"Origin": "https://evil.example", "Content-Type": "text/plain"},
        )
    assert resp.status_code == 403
    assert manager.pending_profile == "vllm-moe"
    colab.stop_gate.set()
    await _wait_until(lambda: manager.state == STATE_READY and not manager.is_switching)
    assert colab.booted_profiles == ["default", "vllm-moe"]
    await manager.close_local_resources()



async def _ready_manager_with_stop(stop_result: tuple[int, str, str], sessions_out: str):
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)
    original_run = colab.run

    async def run(cmd: list[str], timeout: float | None = None) -> tuple[int, str, str]:
        if cmd[:2] == ["colab", "stop"]:
            colab.commands.append(cmd)
            return stop_result
        if cmd[:2] == ["colab", "sessions"]:
            return 0, sessions_out, ""
        return await original_run(cmd, timeout)

    manager._run_command = run
    return colab, manager


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sessions_out",
    [
        "A new version of colab-cli is available: 0.9.0 (run: colab update)\n"
        "[colab] No active sessions found on server.\n",
        "[colab] Pruned 1 stale local session(s).\n"
        "[colab] No active sessions found on server.\n",
    ],
)
async def test_cli_noise_does_not_block_switch_when_session_is_gone(sessions_out: str) -> None:
    colab, manager = await _ready_manager_with_stop(
        (1, "", "[colab] Session 'ai-node' not found."), sessions_out
    )
    assert await manager.request_profile("vllm-moe") == "switching"
    await _wait_until(lambda: manager.state == STATE_READY and not manager.is_switching)
    assert colab.booted_profiles == ["default", "vllm-moe"]
    await manager.close_local_resources()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stop_result", "sessions_out"),
    [
        # Auth failures make `sessions` print the no-sessions line too: not proof.
        ((1, "", "Authentication failed"), "[colab] No active sessions found on server.\n"),
        (
            (1, "", "[colab] Session 'ai-node' not found."),
            "[colab] No active sessions found on server.\n"
            "[?] gpu-l4-s-abc | Hardware: L4 GPU (variant=GPU, shape=STANDARD)\n",
        ),
    ],
)
async def test_unconfirmed_stop_never_boots_second_vm(
    stop_result: tuple[int, str, str], sessions_out: str
) -> None:
    colab, manager = await _ready_manager_with_stop(stop_result, sessions_out)
    assert await manager.request_profile("vllm-moe") == "switching"
    await _wait_until(lambda: not manager.is_switching)
    assert manager.state == STATE_ERROR
    assert colab.booted_profiles == ["default"]
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_cross_site_cannot_cancel_retarget_recorded_while_stopping() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    await manager.ensure_starting()
    await _wait_until(lambda: manager.state == STATE_READY)

    colab.stop_gate.clear()
    stop_task = asyncio.create_task(manager.shutdown_colab(reason="manual"))
    await asyncio.sleep(0.01)
    await manager.request_profile("vllm-moe")
    assert not manager.is_switching and manager.pending_profile == "vllm-moe"

    app = create_local_proxy_app(config=manager.config, manager=manager, start_watchdog=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8000"
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            content=b'{"model": "colab-default", "messages": []}',
            headers={"Origin": "https://evil.example", "Content-Type": "text/plain"},
        )
    assert resp.status_code == 403
    assert manager.pending_profile == "vllm-moe"
    colab.stop_gate.set()
    await stop_task
    assert manager.active_profile == "vllm-moe"
    await manager.close_local_resources()


@pytest.mark.asyncio
async def test_plain_wakeup_during_switch_does_not_boot_old_profile() -> None:
    colab = FakeColab()
    manager = _make_manager(colab)
    # Old VM already stopped (IDLE) but the switch task has not applied its target yet.
    hold = asyncio.Event()
    manager._switch_task = asyncio.create_task(hold.wait())
    manager.pending_profile = "vllm-moe"
    assert manager.state == STATE_IDLE and manager.is_switching

    assert await manager.ensure_starting() is False
    assert colab.commands == []
    assert await manager.ensure_starting(from_switch=True) is True

    hold.set()
    await manager.close_local_resources()

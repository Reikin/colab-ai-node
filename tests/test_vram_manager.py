"""Tests for VRAMManager mutual exclusion, locking, and module helpers."""

# 1. Standard Library
import asyncio
import io
from pathlib import Path
import subprocess
import tarfile
from unittest.mock import patch

# 2. Third-Party Libraries
import httpx
import pytest

# 3. Local Application / Library
from colab_node.config import ComfyUIModuleConfig, LLMModuleConfig, load_config
from colab_node.modules.base import BaseModule
from colab_node.modules.image_comfyui import ComfyUIModule
from colab_node.modules.llm_llama import (
    LLAMA_CPP_RELEASES_API,
    LlamaServerModule,
    collect_library_dirs,
    select_cuda_release_asset,
    select_release_and_assets,
)
from colab_node.vram_manager import VRAMManager, get_gpu_vram_info


class RecordingMockModule(BaseModule):
    """Mock GPU module that records lifecycle events and tracks concurrency."""

    def __init__(
        self,
        name: str,
        port: int,
        events: list[str],
        running_set: set[str],
        concurrency_tracker: dict[str, int],
        enabled: bool = True,
        start_delay: float = 0.02,
        stop_delay: float = 0.02,
    ) -> None:
        self.name = name
        self.port = port
        self.enabled = enabled
        self.startup_timeout_seconds = 5.0
        self.stop_timeout_seconds = 5.0
        self._events = events
        self._running_set = running_set
        self._tracker = concurrency_tracker
        self._start_delay = start_delay
        self._stop_delay = stop_delay
        self._running = False

    async def install(self) -> None:
        return None

    async def start(self) -> None:
        self._events.append(f"start_begin:{self.name}")
        await asyncio.sleep(self._start_delay)
        self._running = True
        self._running_set.add(self.name)
        self._tracker["max_concurrent"] = max(
            self._tracker["max_concurrent"], len(self._running_set)
        )
        self._events.append(f"start_done:{self.name}")

    async def stop(self) -> None:
        if not self._running:
            return
        self._events.append(f"stop_begin:{self.name}")
        await asyncio.sleep(self._stop_delay)
        self._running = False
        self._running_set.discard(self.name)
        self._events.append(f"stop_done:{self.name}")

    async def is_healthy(self) -> bool:
        return self._running


async def test_mutual_exclusion_stops_old_module_before_starting_new() -> None:
    events: list[str] = []
    running_set: set[str] = set()
    tracker = {"max_concurrent": 0}

    llm = RecordingMockModule("llm", 8081, events, running_set, tracker)
    comfy = RecordingMockModule("comfyui", 8188, events, running_set, tracker)
    manager = VRAMManager(
        modules={"llm": llm, "comfyui": comfy}, health_poll_interval=0.01
    )

    await manager.switch_to("llm")
    assert manager.active_module == "llm"
    assert running_set == {"llm"}

    await manager.switch_to("comfyui")
    assert manager.active_module == "comfyui"
    assert running_set == {"comfyui"}
    assert tracker["max_concurrent"] == 1

    # Confirm LLM finished stopping before ComfyUI began starting
    stop_done_idx = events.index("stop_done:llm")
    start_begin_idx = events.index("start_begin:comfyui")
    assert stop_done_idx < start_begin_idx


async def test_switch_to_none_unloads_all_modules() -> None:
    events: list[str] = []
    running_set: set[str] = set()
    tracker = {"max_concurrent": 0}

    llm = RecordingMockModule("llm", 8081, events, running_set, tracker)
    comfy = RecordingMockModule("comfyui", 8188, events, running_set, tracker)
    manager = VRAMManager(
        modules={"llm": llm, "comfyui": comfy}, health_poll_interval=0.01
    )

    await manager.switch_to("llm")
    assert manager.active_module == "llm"

    status = await manager.switch_to("none")
    assert status["active_module"] is None
    assert manager.active_module is None
    assert running_set == set()
    assert "stop_done:llm" in events


async def test_concurrent_switches_are_serialized_by_lock() -> None:
    events: list[str] = []
    running_set: set[str] = set()
    tracker = {"max_concurrent": 0}

    llm = RecordingMockModule(
        "llm", 8081, events, running_set, tracker, start_delay=0.03, stop_delay=0.02
    )
    comfy = RecordingMockModule(
        "comfyui", 8188, events, running_set, tracker, start_delay=0.03, stop_delay=0.02
    )
    manager = VRAMManager(
        modules={"llm": llm, "comfyui": comfy}, health_poll_interval=0.01
    )

    await asyncio.gather(
        manager.switch_to("llm"),
        manager.switch_to("comfyui"),
        manager.switch_to("llm"),
        manager.switch_to("comfyui"),
    )

    assert tracker["max_concurrent"] == 1
    assert len(running_set) == 1
    assert manager.active_module in {"llm", "comfyui"}


async def test_switch_rejects_unknown_or_disabled_module() -> None:
    events: list[str] = []
    running_set: set[str] = set()
    tracker = {"max_concurrent": 0}

    llm = RecordingMockModule("llm", 8081, events, running_set, tracker, enabled=True)
    comfy = RecordingMockModule(
        "comfyui", 8188, events, running_set, tracker, enabled=False
    )
    manager = VRAMManager(modules={"llm": llm, "comfyui": comfy})

    with pytest.raises(ValueError, match="Unknown module"):
        await manager.switch_to("tts")

    with pytest.raises(ValueError, match="disabled"):
        await manager.switch_to("comfyui")


def test_gpu_vram_info_graceful_degradation_when_no_gpu() -> None:
    with patch(
        "colab_node.vram_manager.subprocess.run",
        side_effect=FileNotFoundError("nvidia-smi not found"),
    ):
        info = get_gpu_vram_info()
        assert info["available"] is False
        assert info["gpus"] == []


def test_gpu_vram_info_parses_nvidia_smi_csv() -> None:
    fake_proc = subprocess.CompletedProcess(
        args=["nvidia-smi"],
        returncode=0,
        stdout="NVIDIA L4, 16500, 23034, 6534, 42\n",
        stderr="",
    )
    with patch("colab_node.vram_manager.subprocess.run", return_value=fake_proc):
        info = get_gpu_vram_info()
        assert info["available"] is True
        assert len(info["gpus"]) == 1
        gpu = info["gpus"][0]
        assert gpu["name"] == "NVIDIA L4"
        assert gpu["memory_used_mb"] == 16500.0
        assert gpu["memory_total_mb"] == 23034.0
        assert gpu["memory_free_mb"] == 6534.0
        assert gpu["utilization_gpu_percent"] == 42.0


def test_llama_command_and_cuda_asset_selection() -> None:
    llm = LlamaServerModule(LLMModuleConfig())
    cmd = llm.build_command(binary_path="/opt/llama/llama-server")
    assert cmd[0] == "/opt/llama/llama-server"
    assert "-hf" in cmd
    assert (
        "mradermacher/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated-i1-GGUF:Q4_K_M"
        in cmd
    )
    assert "-fa" in cmd and "on" in cmd
    assert "-ctk" in cmd and "q8_0" in cmd
    assert "-ctv" in cmd and "q8_0" in cmd
    assert "-c" in cmd and cmd[cmd.index("-c") + 1] == "65536"
    assert "-ngl" in cmd and "99" in cmd

    default_profile_cmd = LlamaServerModule(
        load_config("default", env={"NODE_API_KEY": "k"}).llm
    ).build_command(binary_path="/opt/llama/llama-server")
    assert default_profile_cmd[default_profile_cmd.index("-c") + 1] == "65536"
    assert default_profile_cmd[default_profile_cmd.index("-np") + 1] == "1"

    assets = [
        {
            "name": "llama-b5000-bin-ubuntu-vulkan-x64.tar.gz",
            "browser_download_url": "https://example.com/vulkan.tar.gz",
        },
        {
            "name": "llama-b5000-bin-ubuntu-x64-cuda-12.4.tar.gz",
            "browser_download_url": "https://example.com/cuda12.tar.gz",
        },
        {
            "name": "cudart-llama-bin-win-cuda-12.4-x64.zip",
            "browser_download_url": "https://example.com/win.zip",
        },
    ]
    chosen = select_cuda_release_asset(assets, cuda_major=12)
    assert chosen is not None
    assert chosen["name"] == "llama-b5000-bin-ubuntu-x64-cuda-12.4.tar.gz"


def test_comfyui_command_and_workflow_sync(tmp_path: Path) -> None:
    cfg = ComfyUIModuleConfig(work_dir=str(tmp_path / "ComfyUI"))
    mod = ComfyUIModule(cfg)
    cmd = mod.build_command()
    assert "--listen" in cmd and "127.0.0.1" in cmd
    assert "--port" in cmd and "8188" in cmd
    assert "--normalvram" not in cmd

    lowvram_mod = ComfyUIModule(
        ComfyUIModuleConfig(
            work_dir=str(tmp_path / "ComfyUI"), vram_mode="--lowvram"
        )
    )
    assert "--lowvram" in lowvram_mod.build_command()

    copied = mod.sync_workflows()
    copied_names = [p.name for p in copied]
    assert "flux_dev_fp8_basic.json" in copied_names
    assert "flux_dev_fp8_api.json" not in copied_names


def _make_tar_gz_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for arcname, content in files.items():
            info = tarfile.TarInfo(name=arcname)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def test_select_release_skips_nightly_marker_and_picks_matching_cudart() -> None:
    releases = [
        {
            "tag_name": "v1.1.1",
            "draft": False,
            "assets": [
                {
                    "name": "nightly-tag.txt",
                    "browser_download_url": "https://example.com/v1.1.1/nightly-tag.txt",
                }
            ],
        },
        {
            "tag_name": "b13171",
            "draft": False,
            "assets": [
                {
                    "name": "llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz",
                    "browser_download_url": "https://example.com/b13171/llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz",
                },
                {
                    "name": "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz",
                    "browser_download_url": "https://example.com/b13171/cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz",
                },
                {
                    "name": "llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz",
                    "browser_download_url": "https://example.com/b13171/llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz",
                },
                {
                    "name": "cudart-llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz",
                    "browser_download_url": "https://example.com/b13171/cudart-llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz",
                },
            ],
        },
    ]

    # CUDA 12 host skips v1.1.1 and selects cuda-12.8 binary + matching cudart
    selected_12 = select_release_and_assets(releases, cuda_major=12)
    assert selected_12 is not None
    rel_12, bin_12, cudart_12 = selected_12
    assert rel_12["tag_name"] == "b13171"
    assert bin_12["name"] == "llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"
    assert cudart_12 is not None
    assert (
        cudart_12["name"]
        == "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"
    )

    # CUDA 13 host skips v1.1.1 and selects cuda-13.5 binary + matching cudart
    selected_13 = select_release_and_assets(releases, cuda_major=13)
    assert selected_13 is not None
    rel_13, bin_13, cudart_13 = selected_13
    assert rel_13["tag_name"] == "b13171"
    assert bin_13["name"] == "llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz"
    assert cudart_13 is not None
    assert (
        cudart_13["name"]
        == "cudart-llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz"
    )


async def test_llama_install_downloads_binary_and_cudart_and_collects_so_dirs(
    tmp_path: Path,
) -> None:
    binary_tar = _make_tar_gz_bytes(
        {
            "build/bin/llama-server": b"#!/bin/sh\necho mock\n",
            "build/bin/libllama.so": b"fake-libllama",
        }
    )
    cudart_tar = _make_tar_gz_bytes(
        {
            "cudart/lib/libcudart.so.12": b"fake-libcudart",
            "cudart/lib/libcublas.so.12": b"fake-libcublas",
        }
    )
    releases_payload = [
        {
            "tag_name": "v1.1.1",
            "draft": False,
            "assets": [
                {
                    "name": "nightly-tag.txt",
                    "browser_download_url": "https://example.com/v1.1.1/nightly-tag.txt",
                }
            ],
        },
        {
            "tag_name": "b13171",
            "draft": False,
            "assets": [
                {
                    "name": "llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz",
                    "browser_download_url": "https://example.com/b13171/llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz",
                },
                {
                    "name": "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz",
                    "browser_download_url": "https://example.com/b13171/cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz",
                },
            ],
        },
    ]

    requested_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested_urls.append(url)
        if url == LLAMA_CPP_RELEASES_API:
            return httpx.Response(200, json=releases_payload)
        if url.endswith("/llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"):
            return httpx.Response(200, content=binary_tar)
        if url.endswith("/cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz"):
            return httpx.Response(200, content=cudart_tar)
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    real_async_client = httpx.AsyncClient

    def _mock_async_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    work_dir = tmp_path / "llama"
    mod = LlamaServerModule(LLMModuleConfig(work_dir=str(work_dir)))

    with (
        patch("colab_node.modules.llm_llama.detect_cuda_major_version", return_value=12),
        patch("colab_node.modules.llm_llama.shutil.which", return_value=None),
        patch("colab_node.modules.llm_llama.httpx.AsyncClient", side_effect=_mock_async_client),
    ):
        await mod.install()

    assert LLAMA_CPP_RELEASES_API in requested_urls
    assert any(
        u.endswith("llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz")
        for u in requested_urls
    )
    assert any(
        u.endswith("cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz")
        for u in requested_urls
    )

    binary = mod.resolve_binary()
    assert binary is not None
    assert binary.name == "llama-server"
    assert (work_dir / "release" / "cudart" / "lib" / "libcudart.so.12").is_file()

    lib_dirs = collect_library_dirs(binary, work_dir)
    assert str(binary.parent) in lib_dirs
    assert str(work_dir / "release" / "cudart" / "lib") in lib_dirs


class SleepableMockModule(BaseModule):
    """Mock GPU module supporting suspend/resume/warm_up lifecycle hooks."""

    def __init__(
        self,
        name: str,
        port: int,
        events: list[str],
        *,
        fail_suspend: bool = False,
        fail_resume: bool = False,
        fail_warmup: bool = False,
    ) -> None:
        self.name = name
        self.port = port
        self.enabled = True
        self.startup_timeout_seconds = 5.0
        self.stop_timeout_seconds = 5.0
        self._events = events
        self._running = False
        self._suspended = False
        self._fail_suspend = fail_suspend
        self._fail_resume = fail_resume
        self._fail_warmup = fail_warmup

    @property
    def is_suspended(self) -> bool:
        return self._suspended

    async def install(self) -> None:
        return None

    async def start(self) -> None:
        self._events.append(f"start:{self.name}")
        self._running = True
        self._suspended = False

    async def stop(self) -> None:
        self._events.append(f"stop:{self.name}")
        self._running = False
        self._suspended = False

    async def suspend(self) -> None:
        self._events.append(f"suspend:{self.name}")
        if self._fail_suspend:
            raise RuntimeError("sleep failed")
        if self._running:
            self._suspended = True

    async def resume(self) -> None:
        self._events.append(f"resume:{self.name}")
        if self._fail_resume:
            raise RuntimeError("wake_up failed")
        self._suspended = False
        self._running = True

    async def warm_up(self) -> None:
        self._events.append(f"warm_up:{self.name}")
        if self._fail_warmup:
            raise RuntimeError("warm_up timed out")

    async def is_healthy(self) -> bool:
        return self._running and not self._suspended


async def test_vram_manager_hot_swap_uses_suspend_resume_and_none_calls_stop() -> None:
    events: list[str] = []
    llm = SleepableMockModule("llm", 8081, events)
    comfy = SleepableMockModule("comfyui", 8188, events)
    manager = VRAMManager(
        modules={"llm": llm, "comfyui": comfy}, health_poll_interval=0.01
    )

    # 1. Start LLM
    await manager.switch_to("llm")
    assert manager.active_module == "llm"
    assert "start:llm" in events
    assert "warm_up:llm" in events

    # 2. Switch llm -> comfyui: LLM is suspended (not stopped)
    events.clear()
    status = await manager.switch_to("comfyui")
    assert manager.active_module == "comfyui"
    assert llm.is_suspended is True
    assert status["modules"]["llm"]["suspended"] is True
    assert status["modules"]["llm"]["healthy"] is False
    assert "suspend:llm" in events
    assert "stop:llm" not in events
    assert "start:comfyui" in events
    assert "warm_up:comfyui" in events

    # 3. Switch comfyui -> llm: LLM is resumed (not restarted)
    events.clear()
    status = await manager.switch_to("llm")
    assert manager.active_module == "llm"
    assert llm.is_suspended is False
    assert status["modules"]["llm"]["suspended"] is False
    assert status["modules"]["llm"]["healthy"] is True
    assert "suspend:comfyui" in events
    assert "resume:llm" in events
    assert "start:llm" not in events
    assert "warm_up:llm" in events

    # 4. Switch to 'none': calls stop() on all modules (including suspended ones)
    events.clear()
    status = await manager.switch_to("none")
    assert status["active_module"] is None
    assert "stop:llm" in events
    assert "stop:comfyui" in events
    assert llm.is_suspended is False
    assert comfy.is_suspended is False


async def test_vram_manager_fallbacks_for_suspend_resume_and_warmup_errors() -> None:
    events: list[str] = []
    llm = SleepableMockModule("llm", 8081, events, fail_suspend=True, fail_warmup=True)
    comfy = SleepableMockModule("comfyui", 8188, events, fail_resume=True)
    manager = VRAMManager(
        modules={"llm": llm, "comfyui": comfy}, health_poll_interval=0.01
    )

    # warm_up failure does not block switch_to("llm")
    await manager.switch_to("llm")
    assert manager.active_module == "llm"
    assert "warm_up:llm" in events

    # suspend failure on llm falls back to stop() before starting comfyui
    events.clear()
    await manager.switch_to("comfyui")
    assert manager.active_module == "comfyui"
    assert events.index("suspend:llm") < events.index("stop:llm") < events.index("start:comfyui")

    # Simulate comfyui suspended, then fail_resume triggers stop() + start() fallback
    await manager.switch_to("llm")
    assert comfy.is_suspended is True
    events.clear()
    await manager.switch_to("comfyui")
    assert manager.active_module == "comfyui"
    assert events.index("resume:comfyui") < events.index("stop:comfyui") < events.index("start:comfyui")

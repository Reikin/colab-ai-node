"""Tests for VRAMManager mutual exclusion, locking, and module helpers."""

# 1. Standard Library
import asyncio
from pathlib import Path
import subprocess
from unittest.mock import patch

# 2. Third-Party Libraries
import pytest

# 3. Local Application / Library
from colab_node.config import ComfyUIModuleConfig, LLMModuleConfig
from colab_node.modules.base import BaseModule
from colab_node.modules.image_comfyui import ComfyUIModule
from colab_node.modules.llm_llama import LlamaServerModule, select_cuda_release_asset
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
    assert "mradermacher/Huihui-Qwen3.5-27B-abliterated-i1-GGUF:Q4_K_M" in cmd
    assert "-fa" in cmd and "on" in cmd
    assert "-ctk" in cmd and "q8_0" in cmd
    assert "-ctv" in cmd and "q8_0" in cmd
    assert "-c" in cmd and "16384" in cmd
    assert "-ngl" in cmd and "99" in cmd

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
    assert "--normalvram" in cmd

    copied = mod.sync_workflows()
    copied_names = [p.name for p in copied]
    assert "flux_dev_fp8_basic.json" in copied_names
    assert "flux_dev_fp8_api.json" not in copied_names

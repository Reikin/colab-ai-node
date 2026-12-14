"""Mutually exclusive GPU VRAM module manager protected by asyncio.Lock."""

# 1. Standard Library
import asyncio
import logging
import subprocess
import time
from typing import Any

# 3. Local Application / Library
from colab_node.modules.base import BaseModule


logger = logging.getLogger(__name__)


def get_gpu_vram_info() -> dict[str, Any]:
    """Query nvidia-smi for GPU VRAM telemetry, degrading gracefully without a GPU."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "gpus": [],
            "reason": str(exc),
        }

    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "available": False,
            "gpus": [],
            "reason": (proc.stderr or "nvidia-smi returned no GPU info").strip(),
        }

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            used_mb = float(parts[1])
            total_mb = float(parts[2])
            free_mb = float(parts[3])
            util_pct = float(parts[4])
        except ValueError:
            continue
        gpus.append(
            {
                "name": parts[0],
                "memory_used_mb": used_mb,
                "memory_total_mb": total_mb,
                "memory_free_mb": free_mb,
                "utilization_gpu_percent": util_pct,
            }
        )

    if not gpus:
        return {
            "available": False,
            "gpus": [],
            "reason": "Unable to parse nvidia-smi output",
        }

    return {
        "available": True,
        "gpus": gpus,
    }


class VRAMManager:
    """Ensures at most one heavy GPU module runs on the L4 card at any time."""

    def __init__(
        self,
        modules: dict[str, BaseModule],
        health_poll_interval: float = 0.5,
    ) -> None:
        self._modules: dict[str, BaseModule] = dict(modules)
        self._lock = asyncio.Lock()
        self._active_module: str | None = None
        self._switching_to: str | None = None
        self._last_error: str | None = None
        self._health_poll_interval = health_poll_interval

    @property
    def active_module(self) -> str | None:
        """Return currently active module name or None."""
        return self._active_module

    @property
    def switching_to(self) -> str | None:
        """Return target module name while a switch is in progress."""
        return self._switching_to

    @property
    def last_error(self) -> str | None:
        """Return last module switch error message if any."""
        return self._last_error

    @property
    def modules(self) -> dict[str, BaseModule]:
        """Return registered module mapping."""
        return self._modules

    def get_module(self, name: str) -> BaseModule | None:
        """Return registered module by name."""
        return self._modules.get(name)

    async def _wait_for_healthy(self, module: BaseModule) -> None:
        deadline = time.monotonic() + module.startup_timeout_seconds
        while True:
            if module.has_exited_unexpectedly():
                raise RuntimeError(
                    f"Module '{module.name}' exited unexpectedly during startup."
                )
            if await module.is_healthy():
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Module '{module.name}' did not become healthy within "
                    f"{module.startup_timeout_seconds:.1f}s."
                )
            await asyncio.sleep(self._health_poll_interval)

    async def _suspend_module_with_fallback(self, module: BaseModule) -> None:
        """Suspend module to free VRAM, falling back to stop() on any error."""
        try:
            await module.suspend()
        except Exception as exc:
            logger.warning(
                "Failed to suspend module '%s' (%s); falling back to stop().",
                module.name,
                exc,
            )
            await module.stop()

    async def _release_other_modules_locked(self, target: str) -> None:
        """Release GPU VRAM held by any module other than target."""
        if self._active_module and self._active_module != target:
            active = self._modules.get(self._active_module)
            if active is not None:
                await self._suspend_module_with_fallback(active)

        for name, module in self._modules.items():
            if name == target or name == self._active_module:
                continue
            if not module.enabled or module.is_suspended:
                continue
            await self._suspend_module_with_fallback(module)

    async def switch_to(self, target: str) -> dict[str, Any]:
        """Atomically suspend/stop any active module and activate the target (or 'none')."""
        normalized = target.strip().lower()
        if normalized not in {"none", *self._modules.keys()}:
            raise ValueError(f"Unknown module: {target}")

        if normalized != "none" and not self._modules[normalized].enabled:
            raise ValueError(f"Module '{normalized}' is disabled in current profile.")

        async with self._lock:
            if normalized == "none":
                self._switching_to = "none"
                self._last_error = None
                try:
                    await self._stop_all_locked()
                    self._active_module = None
                finally:
                    self._switching_to = None
                return await self.get_status()

            target_module = self._modules[normalized]
            if (
                self._active_module == normalized
                and await target_module.is_healthy()
            ):
                return await self.get_status()

            self._switching_to = normalized
            self._last_error = None
            try:
                was_active_target = self._active_module == normalized
                await self._release_other_modules_locked(target=normalized)
                self._active_module = None

                if target_module.is_suspended:
                    logger.info("Resuming suspended GPU module: %s", normalized)
                    try:
                        await target_module.resume()
                    except Exception as resume_exc:
                        logger.warning(
                            "Failed to resume module '%s' (%s); falling back to stop() + start().",
                            normalized,
                            resume_exc,
                        )
                        try:
                            await target_module.stop()
                        except Exception:
                            logger.exception(
                                "Error stopping module '%s' during resume fallback",
                                normalized,
                            )
                        await target_module.start()
                else:
                    if was_active_target:
                        await target_module.stop()
                    logger.info("Starting target GPU module: %s", normalized)
                    await target_module.start()

                await self._wait_for_healthy(target_module)
                self._active_module = normalized
                logger.info("Module '%s' is active and healthy.", normalized)

                try:
                    await target_module.warm_up()
                except Exception as warmup_exc:
                    logger.warning(
                        "Warm-up failed for module '%s' (continuing anyway): %s",
                        normalized,
                        warmup_exc,
                    )
            except Exception as exc:
                self._last_error = str(exc)
                logger.exception("Failed to switch to module '%s'", normalized)
                try:
                    await target_module.stop()
                except Exception:
                    logger.exception(
                        "Error cleaning up failed module '%s'", normalized
                    )
                self._active_module = None
                raise RuntimeError(
                    f"Failed to switch to module '{normalized}': {exc}"
                ) from exc
            finally:
                self._switching_to = None

        return await self.get_status()

    async def _stop_all_locked(self, exclude: str | None = None) -> None:
        if self._active_module and self._active_module != exclude:
            active = self._modules.get(self._active_module)
            if active is not None:
                await active.stop()

        for name, module in self._modules.items():
            if name == exclude or name == self._active_module:
                continue
            if module.enabled:
                await module.stop()

    async def stop_all(self) -> None:
        """Stop all running modules under the VRAM lock."""
        async with self._lock:
            self._switching_to = "none"
            try:
                await self._stop_all_locked()
                self._active_module = None
            finally:
                self._switching_to = None

    async def get_status(self) -> dict[str, Any]:
        """Return current active module, per-module health, and GPU VRAM telemetry."""
        module_statuses: dict[str, dict[str, Any]] = {}
        for name, module in self._modules.items():
            module_statuses[name] = await module.status_info()

        vram_info = await asyncio.to_thread(get_gpu_vram_info)
        return {
            "active_module": self._active_module,
            "switching_to": self._switching_to,
            "last_error": self._last_error,
            "modules": module_statuses,
            "vram": vram_info,
        }

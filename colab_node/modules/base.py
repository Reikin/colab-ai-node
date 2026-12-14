"""Abstract base interface for swappable GPU modules."""

# 1. Standard Library
from abc import ABC, abstractmethod
from typing import Any


class BaseModule(ABC):
    """Base contract for GPU-intensive modules managed by VRAMManager.

    Future modules (e.g., TTS, STT, Video generation) implement this interface
    to participate in mutually exclusive GPU VRAM scheduling.
    """

    name: str
    host: str = "127.0.0.1"
    port: int
    enabled: bool = True
    startup_timeout_seconds: float = 240.0
    stop_timeout_seconds: float = 20.0

    @property
    def base_url(self) -> str:
        """Return local HTTP base URL for this module."""
        return f"http://{self.host}:{self.port}"

    @abstractmethod
    async def install(self) -> None:
        """Ensure runtime binaries, repositories, and default models are present."""

    @abstractmethod
    async def start(self) -> None:
        """Launch the module process in the background."""

    @abstractmethod
    async def stop(self) -> None:
        """Gracefully stop the module process and release GPU VRAM."""

    @abstractmethod
    async def is_healthy(self) -> bool:
        """Return True when the module is running and ready to serve requests."""

    @property
    def is_suspended(self) -> bool:
        """Return True when the module is suspended (e.g., sleep mode) with VRAM released."""
        return False

    async def suspend(self) -> None:
        """Suspend the module to release GPU VRAM (defaults to full stop)."""
        await self.stop()

    async def resume(self) -> None:
        """Resume a suspended module (defaults to full start)."""
        await self.start()

    async def warm_up(self) -> None:
        """Optional warm-up hook invoked after the module becomes healthy."""
        return None

    def has_exited_unexpectedly(self) -> bool:
        """Optional hook to detect early crash while waiting for startup health."""
        return False

    async def status_info(self) -> dict[str, Any]:
        """Return serializable status summary for control plane."""
        healthy = False
        if self.enabled:
            try:
                healthy = await self.is_healthy()
            except Exception:
                healthy = False
        return {
            "name": self.name,
            "enabled": self.enabled,
            "host": self.host,
            "port": self.port,
            "healthy": healthy,
            "suspended": self.is_suspended,
        }

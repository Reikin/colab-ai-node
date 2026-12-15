"""vLLM OpenAI-compatible server LLM module with isolated venv and Sleep Mode."""

# 1. Standard Library
import asyncio
from collections.abc import Mapping
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from typing import Any

# 2. Third-Party Libraries
import httpx

# 3. Local Application / Library
from colab_node.config import LLMModuleConfig
from colab_node.modules.base import BaseModule


logger = logging.getLogger(__name__)


async def _run_subprocess(
    cmd: list[str],
    env: dict[str, str] | None = None,
) -> None:
    """Execute a subprocess command and raise RuntimeError on non-zero exit."""
    logger.info("Running command: %s", " ".join(cmd))
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    stdout, _ = await proc.communicate()
    if proc.returncode != 0:
        output = stdout.decode("utf-8", errors="replace") if stdout else ""
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n{output[-1500:]}"
        )


class VllmServerModule(BaseModule):
    """Manages an isolated vLLM server process supporting Sleep Mode hot-swap."""

    def __init__(
        self,
        config: LLMModuleConfig,
        hf_token: str = "",
    ) -> None:
        self.config = config
        self.hf_token = hf_token
        self.name = "llm"
        self.host = config.host
        self.port = config.port
        self.enabled = config.enabled
        self.startup_timeout_seconds = config.startup_timeout_seconds
        self.stop_timeout_seconds = config.stop_timeout_seconds
        self._process: asyncio.subprocess.Process | None = None
        self._suspended: bool = False

    @property
    def is_suspended(self) -> bool:
        """Return True when vLLM is currently in Sleep Mode with GPU VRAM released."""
        return self._suspended

    def resolve_venv_python(self) -> Path:
        """Return the Python executable path inside the isolated vLLM venv."""
        return Path(self.config.venv_dir) / "bin" / "python"

    def resolve_vllm_binary(self) -> Path:
        """Return configured binary_path or the isolated venv vllm executable path."""
        if self.config.binary_path:
            return Path(self.config.binary_path)
        return Path(self.config.venv_dir) / "bin" / "vllm"

    def build_command(self, binary_path: str | Path | None = None) -> list[str]:
        """Assemble vLLM serve CLI arguments for Colab L4 MoE / AWQ tuning."""
        binary = (
            str(binary_path)
            if binary_path is not None
            else str(self.resolve_vllm_binary())
        )
        model_target = self.config.model_path or self.config.model_hf_repo
        cmd = [
            binary,
            "serve",
            model_target,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--max-model-len",
            str(self.config.context_size),
            "--gpu-memory-utilization",
            str(self.config.gpu_memory_utilization),
        ]

        kv_cache_dtype = self.config.kv_cache_dtype.strip()
        if kv_cache_dtype:
            cmd.extend(["--kv-cache-dtype", kv_cache_dtype])

        attention_backend = self.config.attention_backend.strip()
        if attention_backend:
            cmd.extend(["--attention-backend", attention_backend])

        if self.config.enable_prefix_caching:
            cmd.append("--enable-prefix-caching")

        if self.config.enable_sleep_mode:
            cmd.append("--enable-sleep-mode")

        if self.config.enable_speculative and self.config.speculative_config:
            cmd.extend(
                [
                    "--speculative-config",
                    json.dumps(
                        self.config.speculative_config, separators=(",", ":")
                    ),
                ]
            )

        if self.config.extra_args:
            cmd.extend(self.config.extra_args)

        return cmd

    def build_env(
        self,
        base_env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Construct runtime environment variables for vLLM V1 & Sleep Mode."""
        env = dict(os.environ if base_env is None else base_env)
        env["VLLM_SERVER_DEV_MODE"] = "1"
        env["VLLM_USE_V1"] = "1"
        env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        # Colab has no ninja/nvcc, so FlashInfer kernels cannot be JIT-compiled and
        # no prebuilt flashinfer-cubin matches vLLM's flashinfer-python 0.7.x.
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        if self.hf_token:
            env["HF_TOKEN"] = self.hf_token
        return env

    async def install(self) -> None:
        """Create an isolated venv and install vllm + hf_transfer without polluting system Python."""
        vllm_bin = self.resolve_vllm_binary()
        if vllm_bin.is_file():
            logger.info("Using existing vLLM binary: %s", vllm_bin)
            return

        venv_dir = Path(self.config.venv_dir)
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        venv_python = self.resolve_venv_python()
        uv_bin = shutil.which("uv")

        if uv_bin:
            if not venv_python.is_file():
                await _run_subprocess([uv_bin, "venv", str(venv_dir)])
            await _run_subprocess(
                [
                    uv_bin,
                    "pip",
                    "install",
                    "--python",
                    str(venv_python),
                    "vllm",
                    "hf_transfer",
                ]
            )
        else:
            py_bin = shutil.which("python3") or sys.executable
            if not venv_python.is_file():
                await _run_subprocess([py_bin, "-m", "venv", str(venv_dir)])
            await _run_subprocess(
                [
                    str(venv_python),
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "vllm",
                    "hf_transfer",
                ]
            )

        if not vllm_bin.is_file():
            raise RuntimeError(
                f"vLLM installation completed but binary not found at {vllm_bin}"
            )
        logger.info("Installed isolated vLLM environment at %s", venv_dir)

    async def start(self) -> None:
        """Install isolated vLLM venv (if needed) and launch vllm serve in background."""
        if self._process is not None and self._process.returncode is None:
            if self._suspended:
                await self.resume()
                return
            logger.info("vLLM server is already running (pid=%s)", self._process.pid)
            return

        await self.install()
        cmd = self.build_command()
        env = self.build_env()

        log_dir = Path(self.config.work_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = (log_dir / "vllm_server.log").open("ab")

        logger.info("Starting vLLM server: %s", " ".join(cmd))
        try:
            self._process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=log_file,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )
        finally:
            log_file.close()
        self._suspended = False

    async def stop(self) -> None:
        """Gracefully terminate vLLM server (SIGTERM -> timeout -> SIGKILL)."""
        self._suspended = False
        proc = self._process
        self._process = None
        if proc is None or proc.returncode is not None:
            return

        logger.info("Stopping vLLM server (pid=%s)...", proc.pid)
        try:
            proc.terminate()
        except ProcessLookupError:
            return

        try:
            await asyncio.wait_for(
                proc.wait(), timeout=self.stop_timeout_seconds
            )
        except asyncio.TimeoutError:
            logger.warning(
                "vLLM server did not exit in %.1fs; sending SIGKILL",
                self.stop_timeout_seconds,
            )
            try:
                proc.kill()
            except ProcessLookupError:
                return
            await proc.wait()

        logger.info("vLLM server stopped (returncode=%s)", proc.returncode)

    async def suspend(self) -> None:
        """Enter vLLM Sleep Mode (level=1) to offload weights from GPU VRAM; fallback to stop()."""
        process_alive = (
            self._process is not None and self._process.returncode is None
        )
        if not self.config.enable_sleep_mode or not process_alive:
            await self.stop()
            return

        if self._suspended:
            return

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
                resp = await client.post(f"{self.base_url}/sleep?level=1")
                resp.raise_for_status()
            self._suspended = True
            logger.info("vLLM server entered sleep mode (level=1).")
        except (httpx.HTTPError, RuntimeError) as exc:
            logger.warning(
                "vLLM sleep request failed (%s); falling back to stop().",
                exc,
            )
            await self.stop()

    async def resume(self) -> None:
        """Wake vLLM from Sleep Mode via /wake_up; fallback to stop() + start()."""
        process_alive = (
            self._process is not None and self._process.returncode is None
        )
        if self._suspended and process_alive:
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
                    resp = await client.post(f"{self.base_url}/wake_up")
                    resp.raise_for_status()
                self._suspended = False
                logger.info("vLLM server woke up from sleep mode.")
                return
            except (httpx.HTTPError, RuntimeError) as exc:
                logger.warning(
                    "vLLM wake_up request failed (%s); falling back to stop() + start().",
                    exc,
                )

        await self.stop()
        await self.start()

    async def warm_up(self) -> None:
        """Send a short completion request after health check to trigger CUDA graph capture."""
        if not self.config.warmup_enabled:
            return

        model_id = self.config.model_path or self.config.model_hf_repo or "default"
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
            try:
                models_resp = await client.get(f"{self.base_url}/v1/models")
                if models_resp.status_code == 200:
                    models_data: list[Any] = models_resp.json().get("data") or []
                    if models_data and isinstance(models_data[0], dict):
                        model_id = str(models_data[0].get("id") or model_id)
            except httpx.HTTPError:
                pass

            resp = await client.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                    "temperature": 0,
                },
            )
            resp.raise_for_status()
        logger.info("vLLM warm-up completed (model=%s).", model_id)

    def has_exited_unexpectedly(self) -> bool:
        return self._process is not None and self._process.returncode is not None

    async def is_healthy(self) -> bool:
        """Check vLLM /health endpoint; immediately False when suspended."""
        if self._suspended:
            return False
        if self._process is not None and self._process.returncode is not None:
            return False

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(3.0)) as client:
                resp = await client.get(f"{self.base_url}/health")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

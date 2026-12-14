"""ComfyUI image generation module implementation."""

# 1. Standard Library
import asyncio
import logging
import os
from pathlib import Path
import shutil
import sys

# 2. Third-Party Libraries
import httpx

# 3. Local Application / Library
from colab_node.config import ComfyUIModuleConfig, PROJECT_ROOT
from colab_node.modules.base import BaseModule


logger = logging.getLogger(__name__)


async def _run_command(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> None:
    logger.info("Running command: %s", " ".join(cmd))
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd) if cwd is not None else None,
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


class ComfyUIModule(BaseModule):
    """Manages a local ComfyUI server with ComfyUI-Manager and FLUX FP8 weights."""

    def __init__(
        self,
        config: ComfyUIModuleConfig,
        hf_token: str = "",
    ) -> None:
        self.config = config
        self.hf_token = hf_token
        self.name = "comfyui"
        self.host = config.host
        self.port = config.port
        self.enabled = config.enabled
        self.startup_timeout_seconds = config.startup_timeout_seconds
        self.stop_timeout_seconds = config.stop_timeout_seconds
        self._process: asyncio.subprocess.Process | None = None

    def resolve_python(self) -> str:
        """Select Python interpreter for ComfyUI (preferring configured or system Python)."""
        if self.config.python_executable:
            return self.config.python_executable
        return sys.executable

    def resolve_workflows_source(self) -> Path:
        """Resolve local workflows source directory."""
        source = Path(self.config.workflows_source_dir)
        if not source.is_absolute():
            source = PROJECT_ROOT / source
        return source

    def sync_workflows(self) -> list[Path]:
        """Copy repository workflow JSON files into ComfyUI user/default/workflows/."""
        source_dir = self.resolve_workflows_source()
        if not source_dir.is_dir():
            return []

        target_dir = Path(self.config.work_dir) / "user" / "default" / "workflows"
        target_dir.mkdir(parents=True, exist_ok=True)

        copied: list[Path] = []
        for workflow_file in sorted(source_dir.glob("*.json")):
            if workflow_file.stem.endswith("_api"):
                continue
            dest = target_dir / workflow_file.name
            shutil.copy2(workflow_file, dest)
            copied.append(dest)
        return copied

    def build_command(self) -> list[str]:
        """Assemble ComfyUI launch command listening on localhost with optional VRAM flag."""
        cmd = [
            self.resolve_python(),
            "main.py",
            "--listen",
            self.host,
            "--port",
            str(self.port),
        ]
        vram_flag = self.config.vram_mode.strip()
        if vram_flag:
            cmd.append(vram_flag)
        if self.config.extra_args:
            cmd.extend(self.config.extra_args)
        return cmd

    async def _download_checkpoint(self) -> Path:
        checkpoints_dir = Path(self.config.work_dir) / "models" / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        dest_path = checkpoints_dir / self.config.checkpoint_filename

        if dest_path.is_file() and dest_path.stat().st_size > 0:
            logger.info("Checkpoint already present: %s", dest_path)
            return dest_path

        headers: dict[str, str] = {}
        if self.hf_token:
            headers["Authorization"] = f"Bearer {self.hf_token}"

        temp_path = checkpoints_dir / f"{self.config.checkpoint_filename}.part"
        logger.info(
            "Downloading checkpoint %s -> %s",
            self.config.checkpoint_url,
            dest_path,
        )
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(1800.0), follow_redirects=True
        ) as client:
            async with client.stream(
                "GET", self.config.checkpoint_url, headers=headers
            ) as resp:
                resp.raise_for_status()
                with temp_path.open("wb") as fh:
                    async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)

        temp_path.replace(dest_path)
        logger.info("Checkpoint downloaded: %s", dest_path)
        return dest_path

    async def install(self) -> None:
        """Clone ComfyUI + ComfyUI-Manager, sync workflows, and fetch default checkpoint."""
        work_dir = Path(self.config.work_dir)
        python_exe = self.resolve_python()

        if not (work_dir / "main.py").is_file():
            work_dir.parent.mkdir(parents=True, exist_ok=True)
            await _run_command(
                ["git", "clone", "--depth", "1", self.config.repo_url, str(work_dir)]
            )
            requirements_file = work_dir / "requirements.txt"
            if requirements_file.is_file():
                await _run_command(
                    [
                        python_exe,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "-r",
                        str(requirements_file),
                    ]
                )

        manager_dir = work_dir / "custom_nodes" / "ComfyUI-Manager"
        if not manager_dir.exists():
            manager_dir.parent.mkdir(parents=True, exist_ok=True)
            await _run_command(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    self.config.manager_repo_url,
                    str(manager_dir),
                ]
            )
            manager_reqs = manager_dir / "requirements.txt"
            if manager_reqs.is_file():
                await _run_command(
                    [
                        python_exe,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "-r",
                        str(manager_reqs),
                    ]
                )

        await asyncio.to_thread(self.sync_workflows)

        if self.config.checkpoint_url and self.config.checkpoint_filename:
            await self._download_checkpoint()

    async def start(self) -> None:
        """Install (if needed) and launch ComfyUI in the background."""
        if self._process is not None and self._process.returncode is None:
            logger.info("ComfyUI is already running (pid=%s)", self._process.pid)
            return

        await self.install()

        work_dir = Path(self.config.work_dir)
        cmd = self.build_command()
        env = os.environ.copy()
        if self.hf_token:
            env["HF_TOKEN"] = self.hf_token

        log_file = (work_dir / "comfyui.log").open("ab")
        logger.info("Starting ComfyUI: %s", " ".join(cmd))
        try:
            self._process = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(work_dir),
                stdout=log_file,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )
        finally:
            log_file.close()

    async def stop(self) -> None:
        """Gracefully stop ComfyUI (SIGTERM -> timeout -> SIGKILL)."""
        proc = self._process
        self._process = None
        if proc is None or proc.returncode is not None:
            return

        logger.info("Stopping ComfyUI (pid=%s)...", proc.pid)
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
                "ComfyUI did not exit in %.1fs; sending SIGKILL",
                self.stop_timeout_seconds,
            )
            try:
                proc.kill()
            except ProcessLookupError:
                return
            await proc.wait()

        logger.info("ComfyUI stopped (returncode=%s)", proc.returncode)

    def has_exited_unexpectedly(self) -> bool:
        return self._process is not None and self._process.returncode is not None

    async def is_healthy(self) -> bool:
        """Check ComfyUI /system_stats endpoint."""
        if self._process is not None and self._process.returncode is not None:
            return False

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(3.0)) as client:
                resp = await client.get(f"{self.base_url}/system_stats")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

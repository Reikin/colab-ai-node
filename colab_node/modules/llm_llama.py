"""llama-server (llama.cpp CUDA) LLM module implementation."""

# 1. Standard Library
import asyncio
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from typing import Any
import zipfile

# 2. Third-Party Libraries
import httpx

# 3. Local Application / Library
from colab_node.config import LLMModuleConfig
from colab_node.modules.base import BaseModule


logger = logging.getLogger(__name__)

LLAMA_CPP_RELEASES_API = (
    "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
)


def detect_cuda_major_version() -> int | None:
    """Detect installed NVIDIA CUDA major version using nvidia-smi or nvcc."""
    for cmd in (["nvidia-smi"], ["nvcc", "--version"]):
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            combined = f"{proc.stdout}\n{proc.stderr}"
            match = re.search(r"CUDA Version:\s*(\d+)\.", combined)
            if match:
                return int(match.group(1))
            match = re.search(r"release\s+(\d+)\.", combined)
            if match:
                return int(match.group(1))
        except (FileNotFoundError, OSError, subprocess.SubprocessError):
            continue
    return None


def select_cuda_release_asset(
    assets: list[dict[str, Any]],
    cuda_major: int | None = 12,
) -> dict[str, Any] | None:
    """Select the best Linux x64 CUDA precompiled release asset from GitHub API."""
    candidates: list[tuple[int, dict[str, Any]]] = []

    for asset in assets:
        name = str(asset.get("name", "")).lower()
        url = str(asset.get("browser_download_url", ""))
        if not name or not url:
            continue
        if not name.endswith((".tar.gz", ".tgz", ".zip")):
            continue
        if "ubuntu" not in name and "linux" not in name:
            continue
        if "x64" not in name and "x86_64" not in name:
            continue
        if "cudart" in name:
            continue

        score = 0
        has_cuda = "cuda" in name or "cu12" in name or "cu13" in name
        if has_cuda:
            score += 100
            if cuda_major is not None and (
                f"cuda-{cuda_major}" in name
                or f"cuda{cuda_major}" in name
                or f"cu{cuda_major}" in name
            ):
                score += 50
            elif "cu12" in name or "cuda-12" in name or "cuda12" in name:
                score += 20
        elif "vulkan" in name or "rocm" in name or "sycl" in name:
            continue
        else:
            # Generic ubuntu-x64 build as last fallback if no explicit CUDA tag
            score += 10

        if "bin-" in name:
            score += 10

        candidates.append((score, asset))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _extract_archive(archive_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    lower = archive_path.name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    elif lower.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(target_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.name}")


def _find_llama_server_binary(root: Path) -> Path | None:
    if not root.exists():
        return None
    for candidate in root.rglob("llama-server"):
        if candidate.is_file():
            return candidate
    for candidate in root.rglob("llama-server.exe"):
        if candidate.is_file():
            return candidate
    return None


class LlamaServerModule(BaseModule):
    """Manages a local llama-server process serving OpenAI-compatible /v1 APIs."""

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
        self._resolved_binary: Path | None = None

    def resolve_binary(self) -> Path | None:
        """Locate existing llama-server binary from config, work_dir, or PATH."""
        if self.config.binary_path:
            configured = Path(self.config.binary_path)
            if configured.is_file():
                return configured

        work_dir = Path(self.config.work_dir)
        found = _find_llama_server_binary(work_dir)
        if found is not None:
            return found

        in_path = shutil.which("llama-server")
        if in_path:
            return Path(in_path)

        return None

    def build_command(self, binary_path: str | Path | None = None) -> list[str]:
        """Assemble llama-server CLI arguments for Colab L4 KV-cache tuning."""
        binary = str(
            binary_path
            or self._resolved_binary
            or self.resolve_binary()
            or "llama-server"
        )
        cmd = [
            binary,
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]

        if self.config.model_path:
            cmd.extend(["-m", self.config.model_path])
        else:
            cmd.extend(["-hf", self.config.model_hf_repo])

        cmd.extend(
            [
                "-fa",
                self.config.flash_attention,
                "-ctk",
                self.config.cache_type_k,
                "-ctv",
                self.config.cache_type_v,
                "-c",
                str(self.config.context_size),
                "-ngl",
                str(self.config.n_gpu_layers),
            ]
        )

        if self.config.extra_args:
            cmd.extend(self.config.extra_args)

        return cmd

    async def install(self) -> None:
        """Download precompiled llama.cpp Linux CUDA binary if not installed."""
        existing = self.resolve_binary()
        if existing is not None:
            self._resolved_binary = existing
            logger.info("Using existing llama-server binary: %s", existing)
            return

        work_dir = Path(self.config.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        cuda_major = detect_cuda_major_version()
        logger.info(
            "Downloading latest llama.cpp release (detected CUDA major=%s)...",
            cuda_major,
        )

        headers = {"Accept": "application/vnd.github+json"}
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(300.0), follow_redirects=True
        ) as client:
            resp = await client.get(LLAMA_CPP_RELEASES_API, headers=headers)
            resp.raise_for_status()
            release = resp.json()

            assets = release.get("assets", [])
            chosen = select_cuda_release_asset(assets, cuda_major=cuda_major)
            if chosen is None:
                raise RuntimeError(
                    "Unable to find a compatible Linux x64 llama.cpp release "
                    "asset. Set LLAMA_SERVER_BIN to a prebuilt llama-server."
                )

            archive_name = str(chosen["name"])
            download_url = str(chosen["browser_download_url"])
            archive_path = work_dir / archive_name
            temp_path = work_dir / f"{archive_name}.part"

            logger.info("Downloading %s ...", download_url)
            async with client.stream("GET", download_url) as stream:
                stream.raise_for_status()
                with temp_path.open("wb") as fh:
                    async for chunk in stream.aiter_bytes(chunk_size=1024 * 512):
                        fh.write(chunk)
            temp_path.replace(archive_path)

        extract_dir = work_dir / "release"
        await asyncio.to_thread(_extract_archive, archive_path, extract_dir)

        binary = _find_llama_server_binary(extract_dir)
        if binary is None:
            raise RuntimeError(
                f"Extracted {archive_name}, but llama-server binary not found."
            )

        try:
            binary.chmod(binary.stat().st_mode | 0o755)
        except OSError:
            pass

        self._resolved_binary = binary
        logger.info("Installed llama-server at %s", binary)

    async def start(self) -> None:
        """Install (if needed) and launch llama-server in the background."""
        if self._process is not None and self._process.returncode is None:
            logger.info("llama-server is already running (pid=%s)", self._process.pid)
            return

        await self.install()
        binary = self._resolved_binary or self.resolve_binary()
        if binary is None:
            raise RuntimeError("llama-server binary is unavailable after install")

        cmd = self.build_command(binary_path=binary)
        env = os.environ.copy()
        bin_dir = str(binary.parent)
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = (
            f"{bin_dir}:{existing_ld}" if existing_ld else bin_dir
        )
        if self.hf_token:
            env["HF_TOKEN"] = self.hf_token

        log_dir = Path(self.config.work_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = (log_dir / "llama_server.log").open("ab")

        logger.info("Starting llama-server: %s", " ".join(cmd))
        try:
            self._process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=log_file,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )
        finally:
            log_file.close()

    async def stop(self) -> None:
        """Gracefully terminate llama-server (SIGTERM -> timeout -> SIGKILL)."""
        proc = self._process
        self._process = None
        if proc is None or proc.returncode is not None:
            return

        logger.info("Stopping llama-server (pid=%s)...", proc.pid)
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
                "llama-server did not exit in %.1fs; sending SIGKILL",
                self.stop_timeout_seconds,
            )
            try:
                proc.kill()
            except ProcessLookupError:
                return
            await proc.wait()

        logger.info("llama-server stopped (returncode=%s)", proc.returncode)

    def has_exited_unexpectedly(self) -> bool:
        return self._process is not None and self._process.returncode is not None

    async def is_healthy(self) -> bool:
        """Check llama-server /health endpoint."""
        if self._process is not None and self._process.returncode is not None:
            return False

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(3.0)) as client:
                resp = await client.get(f"{self.base_url}/health")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

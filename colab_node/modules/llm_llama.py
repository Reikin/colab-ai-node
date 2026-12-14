"""llama-server (llama.cpp CUDA) LLM module implementation."""

# 1. Standard Library
import asyncio
from collections.abc import Mapping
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
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
)


def _extract_cuda_version_tag(name: str) -> str | None:
    """Extract normalized CUDA version string (e.g. '12.8', '13.5') from asset name."""
    match = re.search(r"(?:cuda[-_]?|cu)(\d+(?:\.\d+)?)", name.lower())
    return match.group(1) if match else None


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


def select_cudart_asset(
    assets: list[dict[str, Any]],
    binary_asset: dict[str, Any],
) -> dict[str, Any] | None:
    """Find matching Linux x64 cudart runtime archive for the chosen CUDA binary."""
    binary_name = str(binary_asset.get("name", "")).lower()
    target_cuda = _extract_cuda_version_tag(binary_name)
    if not target_cuda:
        return None

    target_major = target_cuda.split(".", 1)[0]
    exact_match: dict[str, Any] | None = None
    major_match: dict[str, Any] | None = None

    for asset in assets:
        name = str(asset.get("name", "")).lower()
        url = str(asset.get("browser_download_url", ""))
        if not name or not url:
            continue
        if "cudart" not in name:
            continue
        if not name.endswith((".tar.gz", ".tgz", ".zip")):
            continue
        if "ubuntu" not in name and "linux" not in name:
            continue
        if "x64" not in name and "x86_64" not in name:
            continue

        asset_cuda = _extract_cuda_version_tag(name)
        if not asset_cuda:
            continue
        if asset_cuda == target_cuda:
            exact_match = asset
            break
        if "." not in target_cuda and asset_cuda.split(".", 1)[0] == target_major:
            major_match = asset

    return exact_match or major_match


def select_release_and_assets(
    releases: list[dict[str, Any]],
    cuda_major: int | None = 12,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None] | None:
    """Scan releases in order and pick the first with a compatible Linux x64 CUDA asset."""
    for release in releases:
        if not isinstance(release, dict) or release.get("draft"):
            continue
        assets = release.get("assets") or []
        if not isinstance(assets, list) or not assets:
            continue

        binary_asset = select_cuda_release_asset(assets, cuda_major=cuda_major)
        if binary_asset is not None:
            cudart_asset = select_cudart_asset(assets, binary_asset)
            return release, binary_asset, cudart_asset

    return None


def collect_library_dirs(binary: Path, work_dir: Path) -> list[str]:
    """Collect deduplicated directories containing llama-server and extracted .so files."""
    dirs: list[str] = []
    seen: set[str] = set()

    def _add(directory: Path) -> None:
        resolved = str(directory)
        if resolved not in seen:
            seen.add(resolved)
            dirs.append(resolved)

    _add(binary.parent)

    release_root = work_dir / "release"
    search_root = release_root if release_root.exists() else work_dir
    if search_root.exists():
        for candidate in sorted(search_root.rglob("*.so*")):
            if candidate.is_file() and (
                candidate.name.endswith(".so") or ".so." in candidate.name
            ):
                _add(candidate.parent)

    return dirs


def _extract_archive(archive_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    lower = archive_path.name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    elif lower.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            if hasattr(tarfile, "tar_filter"):
                tf.extractall(target_dir, filter="tar")
            else:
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
        downloaded_archives: list[Path] = []
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(300.0), follow_redirects=True
        ) as client:
            resp = await client.get(LLAMA_CPP_RELEASES_API, headers=headers)
            resp.raise_for_status()
            payload = resp.json()
            releases = payload if isinstance(payload, list) else [payload]

            selected = select_release_and_assets(
                releases, cuda_major=cuda_major
            )
            if selected is None:
                raise RuntimeError(
                    "Unable to find a compatible Linux x64 llama.cpp release "
                    "asset. Set LLAMA_SERVER_BIN to a prebuilt llama-server."
                )

            release, binary_asset, cudart_asset = selected
            logger.info(
                "Selected llama.cpp release %s: binary=%s, cudart=%s",
                release.get("tag_name", "unknown"),
                binary_asset.get("name"),
                cudart_asset.get("name") if cudart_asset else None,
            )

            assets_to_download = [binary_asset]
            if cudart_asset is not None:
                assets_to_download.append(cudart_asset)

            for asset in assets_to_download:
                archive_name = str(asset["name"])
                download_url = str(asset["browser_download_url"])
                archive_path = work_dir / archive_name
                temp_path = work_dir / f"{archive_name}.part"

                logger.info("Downloading %s ...", download_url)
                async with client.stream("GET", download_url) as stream:
                    stream.raise_for_status()
                    with temp_path.open("wb") as fh:
                        async for chunk in stream.aiter_bytes(
                            chunk_size=1024 * 512
                        ):
                            fh.write(chunk)
                temp_path.replace(archive_path)
                downloaded_archives.append(archive_path)

        extract_dir = work_dir / "release"
        for archive_path in downloaded_archives:
            await asyncio.to_thread(_extract_archive, archive_path, extract_dir)

        binary = _find_llama_server_binary(extract_dir)
        if binary is None:
            archive_names = ", ".join(p.name for p in downloaded_archives)
            raise RuntimeError(
                f"Extracted {archive_names}, but llama-server binary not found."
            )

        try:
            binary.chmod(binary.stat().st_mode | 0o755)
        except OSError:
            pass

        self._resolved_binary = binary
        logger.info("Installed llama-server at %s", binary)

    def build_env(
        self,
        binary: Path,
        base_env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Construct runtime environment variables for llama-server."""
        env = dict(os.environ if base_env is None else base_env)
        lib_dirs = collect_library_dirs(binary, Path(self.config.work_dir))
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        if existing_ld:
            lib_dirs.append(existing_ld)
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs)
        env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        if self.hf_token:
            env["HF_TOKEN"] = self.hf_token
        return env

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
        env = self.build_env(binary=binary)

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

    async def warm_up(self) -> None:
        """Send a short completion request after health check to warm up kernels."""
        if not self.config.warmup_enabled:
            return

        model_id = self.config.model_path or self.config.model_hf_repo or "default"
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
            try:
                models_resp = await client.get(f"{self.base_url}/v1/models")
                if models_resp.status_code == 200:
                    models_data = models_resp.json().get("data") or []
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
        logger.info("llama-server warm-up completed (model=%s).", model_id)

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

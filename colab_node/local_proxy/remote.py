"""Colab CLI, SSH tunnel command builders and upstream readiness probes."""

# 1. Standard Library
import asyncio
import os
from pathlib import Path
import re
import shlex
from typing import Any

# 2. Third-Party Libraries
import httpx

# 3. Local Application / Library
from colab_node.local_proxy.config import _validate_session_name


def session_exists_in_output(output: str, session_name: str) -> bool:
    """Detect whether `colab sessions` output lists the exact session name."""
    pattern = re.compile(
        r"(?m)(?:^|[\s\[])" + re.escape(session_name) + r"(?:[\s\]]|$)"
    )
    return pattern.search(output) is not None


def is_colab_ssh_404(stdout: str, stderr: str) -> bool:
    """Return True if colab ssh output indicates an HTTP 404 unsupported runtime."""
    combined = f"{stdout}\n{stderr}"
    return re.search(r"\b404\b", combined) is not None


def resolve_ssh_key_pair(
    requested_pubkey: str = "",
    ssh_dir: Path | None = None,
) -> tuple[str, str | None]:
    """Resolve an ed25519 or ecdsa SSH public/private key pair for Colab SSH."""
    if requested_pubkey:
        pub = Path(requested_pubkey).expanduser()
        if not pub.is_file():
            raise FileNotFoundError(f"找不到指定的 SSH 公鑰檔案：{pub}")
        resolved_pub = str(pub.resolve())
        priv_path: str | None = None
        if resolved_pub.endswith(".pub"):
            candidate_priv = Path(resolved_pub[:-4])
            if candidate_priv.is_file():
                priv_path = str(candidate_priv)
        return resolved_pub, priv_path

    base_dir = ssh_dir if ssh_dir is not None else (Path.home() / ".ssh")
    for name in ("id_ed25519.pub", "id_ecdsa.pub"):
        candidate = base_dir / name
        if candidate.is_file():
            resolved_pub = str(candidate.resolve())
            priv = candidate.with_suffix("")
            priv_path = str(priv.resolve()) if priv.is_file() else None
            return resolved_pub, priv_path

    raise FileNotFoundError(
        f"在 {base_dir} 找不到相容的 SSH 公鑰（Google Colab SSH 僅接受 ed25519 或 ecdsa）。"
        "請先執行 ssh-keygen -t ed25519 建立金鑰。"
    )


def build_remote_bootstrap_script(
    repo_url: str,
    profile: str,
    auth_user: str,
    api_key: str,
    hf_token: str = "",
) -> str:
    """Build remote bash bootstrap script that runs Gateway without public tunnel."""
    lines = [
        "set -euo pipefail",
        f"REPO_URL={shlex.quote(repo_url)}",
        "REPO_DIR='/content/colab-ai-node'",
        'if [ ! -d "$REPO_DIR" ]; then',
        '  git clone --depth 1 "$REPO_URL" "$REPO_DIR"',
        "else",
        '  git -C "$REPO_DIR" pull --ff-only',
        "fi",
        "export ENABLE_TUNNEL=0",
        "export KEEP_ALIVE=0",
        f"export NODE_PROFILE={shlex.quote(profile)}",
        f"export NODE_AUTH_USER={shlex.quote(auth_user)}",
        f"export NODE_API_KEY={shlex.quote(api_key)}",
    ]
    if hf_token:
        lines.append(f"export HF_TOKEN={shlex.quote(hf_token)}")
    lines.append('bash "$REPO_DIR/scripts/bootstrap_colab.sh"')
    return "\n".join(lines) + "\n"


def build_ssh_forward_command(
    session_name: str,
    pubkey_path: str,
    privkey_path: str | None,
    upstream_port: int,
    upstream_host: str = "127.0.0.1",
    is_windows: bool | None = None,
) -> list[str]:
    """Build OpenSSH local port-forwarding command targeting Colab Gateway."""
    safe_session = _validate_session_name(session_name)
    windows_mode = (os.name == "nt") if is_windows is None else is_windows
    known_hosts = "NUL" if windows_mode else "/dev/null"
    quoted_pub = f'"{pubkey_path}"' if " " in pubkey_path else pubkey_path
    proxy_command = (
        f"colab ssh --proxy-mode -s {safe_session} -i {quoted_pub}"
    )
    cmd = [
        "ssh",
        "-N",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={known_hosts}",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        f"ProxyCommand={proxy_command}",
        "-L",
        f"{upstream_host}:{upstream_port}:127.0.0.1:8000",
    ]
    if privkey_path:
        cmd.extend(["-i", privkey_path])
    cmd.append("root@colab")
    return cmd


async def _default_run_command(
    cmd: list[str],
    timeout: float | None = None,
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(), timeout=timeout
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        cmd_label = " ".join(cmd[:2]) if cmd else "unknown"
        raise TimeoutError(f"指令執行逾時：{cmd_label}（>{timeout}s）")
    except asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise
    return (
        proc.returncode if proc.returncode is not None else -1,
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


async def _default_spawn_ssh(cmd: list[str]) -> Any:
    # Redirect stdout/stderr to DEVNULL so long-lived SSH never deadlocks on unread pipe buffers.
    return await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )


async def _default_probe_upstream_models(
    upstream_base_url: str,
    api_key: str,
) -> tuple[bool, list[str]]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"{upstream_base_url}/v1/models", headers=headers
            )
        if resp.status_code != 200:
            return False, []
        data = resp.json()
        items = data.get("data") if isinstance(data, dict) else None
        model_ids: list[str] = []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("id"):
                    model_ids.append(str(item["id"]))
        return True, model_ids
    except Exception:
        return False, []


async def _default_probe_upstream_admin_status(
    upstream_base_url: str,
    api_key: str,
) -> tuple[bool, list[str]]:
    """Readiness probe for non-LLM profiles (e.g. comfyui-only)."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"{upstream_base_url}/admin/status", headers=headers
            )
        if resp.status_code != 200:
            return False, []
        data = resp.json()
        if not isinstance(data, dict):
            return False, []
        modules = data.get("modules") or {}
        comfy = modules.get("comfyui") if isinstance(modules, dict) else None
        if isinstance(comfy, dict) and comfy.get("healthy"):
            return True, []
        return False, []
    except Exception:
        return False, []

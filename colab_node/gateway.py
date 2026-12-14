"""FastAPI Gateway with unified auth, VRAM auto-swap, HTTP/SSE and WebSocket proxy."""

# 1. Standard Library
import asyncio
import base64
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import copy
import html
import json
import logging
import os
from pathlib import Path
import secrets
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit
import uuid

# 2. Third-Party Libraries
from fastapi import Depends, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect, status
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
import httpx
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
import websockets

# 3. Local Application / Library
from colab_node.auth import AuthManager
from colab_node.config import NodeConfig, PROJECT_ROOT, load_config
from colab_node.modules.base import BaseModule
from colab_node.modules.image_comfyui import ComfyUIModule
from colab_node.modules.llm_llama import LlamaServerModule
from colab_node.modules.llm_vllm import VllmServerModule
from colab_node.vram_manager import VRAMManager


logger = logging.getLogger(__name__)

HTTP_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)


def _filter_request_headers(
    headers: Any,
    upstream_host: str,
) -> dict[str, str]:
    filtered: dict[str, str] = {}
    for key, value in headers.items():
        lower = key.lower()
        if lower in HOP_BY_HOP_HEADERS or lower in {"host", "authorization"}:
            continue
        if lower == "origin":
            filtered["Origin"] = f"http://{upstream_host}"
            continue
        if lower == "referer":
            try:
                parsed = urlsplit(value)
            except ValueError:
                continue
            if not parsed.scheme or not parsed.netloc:
                continue
            filtered["Referer"] = urlunsplit(
                ("http", upstream_host, parsed.path, parsed.query, "")
            )
            continue
        filtered[key] = value
    filtered["Host"] = upstream_host
    return filtered


def _filter_response_headers(headers: httpx.Headers) -> dict[str, str]:
    filtered: dict[str, str] = {}
    for key, value in headers.items():
        if key.lower() in HOP_BY_HOP_HEADERS:
            continue
        filtered[key] = value
    return filtered


def _render_admin_html(
    profile_name: str,
    description: str,
    llm_backend: str = "llama_server",
) -> str:
    safe_profile = html.escape(profile_name)
    safe_desc = html.escape(description or "Colab L4 單卡互斥切換節點")
    safe_backend = html.escape(llm_backend or "llama_server")
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Colab AI Node 控制面板</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .wrap {{
      max-width: 920px;
      margin: 0 auto;
      padding: 24px 16px 48px;
    }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 24px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 16px;
    }}
    h1 {{ margin: 0; font-size: 1.5rem; }}
    .sub {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
    .badge {{
      display: inline-block;
      padding: 4px 12px;
      border-radius: 999px;
      font-size: 0.85rem;
      font-weight: 600;
      background: #0ea5e933;
      color: var(--accent);
      border: 1px solid #38bdf855;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 16px;
      margin-bottom: 16px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
    }}
    .card h2 {{
      margin: 0 0 12px;
      font-size: 1.05rem;
      color: var(--accent);
    }}
    .kv {{
      display: flex;
      justify-content: space-between;
      padding: 6px 0;
      border-bottom: 1px solid #33415566;
      font-size: 0.92rem;
    }}
    .kv:last-child {{ border-bottom: none; }}
    .bar-wrap {{
      height: 12px;
      background: #0f172a;
      border-radius: 6px;
      overflow: hidden;
      margin: 10px 0;
      border: 1px solid var(--border);
    }}
    .bar-fill {{
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--ok), var(--accent));
      transition: width 0.3s ease;
    }}
    .btn-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 12px;
    }}
    button, a.btn {{
      appearance: none;
      border: 1px solid var(--border);
      background: #0f172a;
      color: var(--text);
      padding: 10px 16px;
      border-radius: 8px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}
    button:hover, a.btn:hover {{
      border-color: var(--accent);
      background: #172554;
    }}
    button:disabled {{
      opacity: 0.5;
      cursor: not-allowed;
    }}
    button.primary {{ background: #0369a1; border-color: #38bdf8; }}
    button.primary:hover {{ background: #0284c7; }}
    button.danger {{ background: #7f1d1d; border-color: var(--danger); }}
    button.danger:hover {{ background: #991b1b; }}
    a.btn.active-link {{ background: #15803d; border-color: var(--ok); }}
    code {{
      background: #0f172a;
      padding: 3px 6px;
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.88rem;
      word-break: break-all;
    }}
    .notice {{
      margin-top: 12px;
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 0.9rem;
      display: none;
    }}
    .notice.show {{ display: block; }}
    .notice.info {{ background: #0c4a6e; border: 1px solid var(--accent); }}
    .notice.error {{ background: #7f1d1d; border: 1px solid var(--danger); }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Colab AI Node 控制面板</h1>
        <div class="sub">{safe_desc}</div>
      </div>
      <span class="badge">Profile: {safe_profile}</span>
    </header>

    <div class="grid">
      <section class="card">
        <h2>目前模組狀態</h2>
        <div class="kv"><span>啟用中模組</span><strong id="active-module">讀取中...</strong></div>
        <div class="kv"><span>切換狀態</span><span id="switching-state">待命</span></div>
        <div class="kv"><span>LLM 引擎</span><code id="llm-backend">{safe_backend}</code></div>
        <div class="kv"><span>LLM (<span id="llm-backend-label">{safe_backend}</span>)</span><span id="llm-state">-</span></div>
        <div class="kv"><span>ComfyUI</span><span id="comfyui-state">-</span></div>
      </section>

      <section class="card">
        <h2>GPU VRAM 即時狀態</h2>
        <div id="vram-summary">讀取中...</div>
        <div class="bar-wrap"><div id="vram-bar" class="bar-fill"></div></div>
        <div class="sub" id="vram-detail">等待 nvidia-smi 回報...</div>
      </section>
    </div>

    <section class="card" style="margin-bottom: 16px;">
      <h2>VRAM 互斥模式切換</h2>
      <div class="sub">Colab L4 單卡（約 22.5 GB VRAM）同一時間僅常駐一個重型模組，切換時會自動先釋放舊模組。</div>
      <div class="btn-row">
        <button id="btn-llm" class="primary" onclick="switchModule('llm')">切換至 LLM 模式</button>
        <button id="btn-comfyui" class="primary" onclick="switchModule('comfyui')">切換至 ComfyUI 模式</button>
        <button id="btn-none" class="danger" onclick="switchModule('none')">卸載釋放 VRAM</button>
        <button onclick="refreshStatus()">重新整理狀態</button>
      </div>
      <div id="notice" class="notice"></div>
    </section>

    <section class="card">
      <h2>服務入口資訊</h2>
      <div class="kv">
        <span>ComfyUI 完整介面</span>
        <a id="comfyui-link" class="btn" href="/">開啟 ComfyUI (/)</a>
      </div>
      <div class="kv">
        <span>OpenAI 相容 API Base URL</span>
        <code id="openai-url">-</code>
      </div>
      <div class="sub" style="margin-top: 8px;">
        Open WebUI 或 OpenAI SDK 請設定 Base URL 為上方 <code>/v1</code> 位址，並使用啟動密碼作為 API Key（Bearer Token）。呼叫 <code>/v1/chat/completions</code> 會自動切換至 LLM，呼叫 <code>/v1/images/generations</code> 會自動切換至 ComfyUI 生圖。
      </div>
    </section>
  </div>

  <script>
    document.getElementById("openai-url").textContent = window.location.origin + "/v1";

    function showNotice(msg, kind) {{
      const el = document.getElementById("notice");
      el.textContent = msg;
      el.className = "notice show " + kind;
    }}

    function clearNotice() {{
      const el = document.getElementById("notice");
      el.className = "notice";
    }}

    function setButtonsDisabled(disabled) {{
      ["btn-llm", "btn-comfyui", "btn-none"].forEach((id) => {{
        const btn = document.getElementById(id);
        if (btn) btn.disabled = disabled;
      }});
    }}

    async function refreshStatus() {{
      try {{
        const res = await fetch("/admin/status", {{ credentials: "same-origin" }});
        if (!res.ok) {{
          showNotice("讀取狀態失敗：HTTP " + res.status, "error");
          return;
        }}
        const data = await res.json();
        const active = data.active_module || "none (已卸載)";
        document.getElementById("active-module").textContent = active;
        document.getElementById("switching-state").textContent =
          data.switching_to ? "正在切換至 " + data.switching_to + "..." : "待命";

        function formatModuleState(mod) {{
          if (!mod) return "未註冊";
          if (!mod.enabled) return "已停用";
          if (mod.healthy) return "運行中 (Port " + mod.port + ")";
          if (mod.suspended) return "休眠中 (suspended / VRAM 已釋放)";
          return "未啟動";
        }}

        if (data.llm_backend) {{
          document.getElementById("llm-backend").textContent = data.llm_backend;
          document.getElementById("llm-backend-label").textContent = data.llm_backend;
        }}

        const llm = data.modules && data.modules.llm;
        const comfy = data.modules && data.modules.comfyui;
        document.getElementById("llm-state").textContent = formatModuleState(llm);
        document.getElementById("comfyui-state").textContent = formatModuleState(comfy);

        const comfyLink = document.getElementById("comfyui-link");
        if (data.active_module === "comfyui") {{
          comfyLink.classList.add("active-link");
          comfyLink.textContent = "開啟 ComfyUI 介面 (已就緒)";
        }} else {{
          comfyLink.classList.remove("active-link");
          comfyLink.textContent = "開啟 ComfyUI (需先切換至 ComfyUI 模式)";
        }}

        const vram = data.vram || {{ available: false, gpus: [] }};
        if (vram.available && vram.gpus && vram.gpus.length > 0) {{
          const gpu = vram.gpus[0];
          const pct = gpu.memory_total_mb > 0
            ? Math.min(100, Math.round((gpu.memory_used_mb / gpu.memory_total_mb) * 100))
            : 0;
          document.getElementById("vram-summary").textContent =
            gpu.name + "：" + Math.round(gpu.memory_used_mb) + " / " + Math.round(gpu.memory_total_mb) + " MB (" + pct + "%)";
          document.getElementById("vram-bar").style.width = pct + "%";
          document.getElementById("vram-detail").textContent =
            "可用 VRAM：" + Math.round(gpu.memory_free_mb) + " MB｜GPU 使用率：" + gpu.utilization_gpu_percent + "%";
        }} else {{
          document.getElementById("vram-summary").textContent = "未偵測到 NVIDIA GPU";
          document.getElementById("vram-bar").style.width = "0%";
          document.getElementById("vram-detail").textContent = vram.reason || "本機開發或 CPU 環境降級模式";
        }}

        if (data.last_error) {{
          showNotice("上次切換發生錯誤：" + data.last_error, "error");
        }}
      }} catch (err) {{
        showNotice("無法連線至 Gateway：" + err, "error");
      }}
    }}

    async function switchModule(target) {{
      setButtonsDisabled(true);
      showNotice("正在切換至 " + target + "，首次下載模型可能需要數分鐘，請稍候...", "info");
      try {{
        const res = await fetch("/admin/switch/" + encodeURIComponent(target), {{
          method: "POST",
          credentials: "same-origin"
        }});
        const payload = await res.json().catch(() => ({{}}));
        if (!res.ok) {{
          showNotice("切換失敗：" + (payload.detail || ("HTTP " + res.status)), "error");
        }} else {{
          clearNotice();
          showNotice("已成功切換至：" + (payload.active_module || "none (已卸載)"), "info");
        }}
      }} catch (err) {{
        showNotice("切換請求失敗：" + err, "error");
      }} finally {{
        setButtonsDisabled(false);
        await refreshStatus();
      }}
    }}

    refreshStatus();
    setInterval(refreshStatus, 5000);
  </script>
</body>
</html>
"""


class ImageGenerationRequest(BaseModel):
    """OpenAI-compatible /v1/images/generations request payload."""

    prompt: str = Field(..., min_length=1)
    model: str | None = None
    n: int = Field(default=1, ge=1, le=4)
    size: str | None = None
    width: int | None = Field(default=None, ge=256, le=2048)
    height: int | None = Field(default=None, ge=256, le=2048)
    seed: int | None = Field(default=None, ge=0)
    steps: int | None = Field(default=None, ge=1, le=100)
    response_format: str = "b64_json"


def _parse_image_dimensions(
    size: str | None,
    width: int | None,
    height: int | None,
) -> tuple[int, int]:
    resolved_w = width
    resolved_h = height
    if size and (resolved_w is None or resolved_h is None):
        parts = size.lower().split("x")
        if len(parts) != 2:
            raise ValueError(
                f"Invalid size format '{size}'. Expected '<width>x<height>', e.g. '1024x1024'."
            )
        try:
            parsed_w, parsed_h = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(f"Invalid size values in '{size}'.") from exc
        if not (256 <= parsed_w <= 2048 and 256 <= parsed_h <= 2048):
            raise ValueError("Image width and height must be between 256 and 2048.")
        resolved_w = resolved_w if resolved_w is not None else parsed_w
        resolved_h = resolved_h if resolved_h is not None else parsed_h

    return (
        resolved_w if resolved_w is not None else 1024,
        resolved_h if resolved_h is not None else 1024,
    )


def load_comfyui_api_workflow(workflow_path: Path | None = None) -> dict[str, Any]:
    """Load ComfyUI API prompt JSON template."""
    path = (
        workflow_path
        if workflow_path is not None
        else PROJECT_ROOT / "workflows" / "flux_dev_fp8_api.json"
    )
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not data:
        raise RuntimeError(f"Invalid ComfyUI API workflow template: {path}")
    return data


def build_comfyui_api_prompt(
    template: dict[str, Any],
    prompt: str,
    width: int,
    height: int,
    seed: int,
    batch_size: int = 1,
    steps: int | None = None,
    checkpoint_filename: str | None = None,
) -> dict[str, Any]:
    """Populate a ComfyUI API workflow template with generation parameters."""
    workflow = copy.deepcopy(template)

    positive_injected = False
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        class_type = node.get("class_type", "")
        inputs = node.setdefault("inputs", {})
        meta_title = str((node.get("_meta") or {}).get("title", "")).lower()

        if class_type == "CheckpointLoaderSimple" and checkpoint_filename:
            inputs["ckpt_name"] = checkpoint_filename
        elif class_type == "CLIPTextEncode" and not positive_injected:
            if "negative" not in meta_title:
                inputs["text"] = prompt
                positive_injected = True
        elif class_type in {"EmptySD3LatentImage", "EmptyLatentImage"}:
            inputs["width"] = width
            inputs["height"] = height
            inputs["batch_size"] = batch_size
        elif class_type == "KSampler":
            inputs["seed"] = seed
            if steps is not None:
                inputs["steps"] = steps

    if not positive_injected:
        raise RuntimeError("No positive CLIPTextEncode node found in API workflow.")

    return workflow


def build_default_vram_manager(config: NodeConfig) -> VRAMManager:
    """Create default VRAMManager populated with configured LLM backend and ComfyUI."""
    backend = config.llm.backend.strip().lower()
    llm_module: BaseModule
    if backend == "llama_server":
        llm_module = LlamaServerModule(config.llm, hf_token=config.hf_token)
    elif backend == "vllm":
        llm_module = VllmServerModule(config.llm, hf_token=config.hf_token)
    else:
        raise ValueError(
            f"Unsupported LLM backend '{config.llm.backend}'. "
            "Expected 'llama_server' or 'vllm'."
        )

    modules: dict[str, BaseModule] = {
        "llm": llm_module,
        "comfyui": ComfyUIModule(config.comfyui, hf_token=config.hf_token),
    }
    return VRAMManager(modules=modules)


def create_app(
    config: NodeConfig | None = None,
    vram_manager: VRAMManager | None = None,
    auto_start: bool | None = None,
    image_poll_interval: float = 1.0,
    image_generation_timeout: float = 300.0,
    comfyui_api_workflow_path: Path | None = None,
) -> FastAPI:
    """Construct the FastAPI Gateway application."""
    node_config = config if config is not None else load_config()
    manager = (
        vram_manager
        if vram_manager is not None
        else build_default_vram_manager(node_config)
    )
    auth = AuthManager(
        username=node_config.auth.username,
        api_key=node_config.auth.api_key,
    )
    should_auto_start = (
        auto_start
        if auto_start is not None
        else os.environ.get("NODE_AUTO_START", "").strip().lower()
        in {"1", "true", "yes"}
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        timeout = httpx.Timeout(
            connect=30.0,
            read=node_config.gateway.proxy_timeout_seconds,
            write=60.0,
            pool=30.0,
        )
        app.state.http_client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
        )
        startup_task: asyncio.Task[Any] | None = None

        if node_config.auth.api_key_generated:
            logger.warning(
                "NODE_API_KEY was not set; generated temporary password for "
                "user '%s': %s",
                node_config.auth.username,
                node_config.auth.api_key,
            )

        if should_auto_start and node_config.initial_module in {
            "llm",
            "comfyui",
        }:
            target = node_config.initial_module
            mod = manager.get_module(target)
            if mod is not None and mod.enabled:
                logger.info(
                    "Scheduling initial module startup in background: %s",
                    target,
                )
                startup_task = asyncio.create_task(manager.switch_to(target))

        try:
            yield
        finally:
            if startup_task is not None and not startup_task.done():
                startup_task.cancel()
                try:
                    await startup_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception("Background initial module task failed")
            await manager.stop_all()
            await app.state.http_client.aclose()

    app = FastAPI(
        title="Colab AI Node Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config = node_config
    app.state.vram_manager = manager
    app.state.auth = auth
    app.state.http_client = None

    async def _get_http_client() -> httpx.AsyncClient:
        client: httpx.AsyncClient | None = app.state.http_client
        if client is None or client.is_closed:
            timeout = httpx.Timeout(
                connect=30.0,
                read=node_config.gateway.proxy_timeout_seconds,
                write=60.0,
                pool=30.0,
            )
            client = httpx.AsyncClient(timeout=timeout, follow_redirects=False)
            app.state.http_client = client
        return client

    async def _proxy_http(
        request: Request,
        target_module: BaseModule,
        upstream_path: str,
    ) -> Response:
        client = await _get_http_client()
        query = request.url.query
        normalized_path = (
            upstream_path if upstream_path.startswith("/") else f"/{upstream_path}"
        )
        upstream_url = f"{target_module.base_url}{normalized_path}"
        if query:
            upstream_url = f"{upstream_url}?{query}"

        headers = _filter_request_headers(
            request.headers, f"{target_module.host}:{target_module.port}"
        )
        body = await request.body()

        upstream_req = client.build_request(
            method=request.method,
            url=upstream_url,
            headers=headers,
            content=body if body else None,
        )

        try:
            upstream_resp = await client.send(upstream_req, stream=True)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"無法連線至上游模組 '{target_module.name}': {exc}",
            ) from exc

        resp_headers = _filter_response_headers(upstream_resp.headers)
        content_type = upstream_resp.headers.get("content-type", "")
        if "text/event-stream" in content_type.lower():
            resp_headers.setdefault("Cache-Control", "no-cache")
            resp_headers.setdefault("X-Accel-Buffering", "no")

        return StreamingResponse(
            upstream_resp.aiter_raw(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            background=BackgroundTask(upstream_resp.aclose),
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Unauthenticated liveness probe for Tunnel and bootstrap scripts."""
        return {"status": "ok"}

    @app.get(
        "/admin",
        response_class=HTMLResponse,
        dependencies=[Depends(auth.require_http_auth)],
    )
    async def admin_panel() -> HTMLResponse:
        """Render Traditional Chinese VRAM & module control panel."""
        return HTMLResponse(
            content=_render_admin_html(
                node_config.profile_name,
                node_config.description,
                llm_backend=node_config.llm.backend,
            )
        )

    @app.get(
        "/admin/status",
        dependencies=[Depends(auth.require_http_auth)],
    )
    async def admin_status() -> dict[str, Any]:
        """Return live module and GPU VRAM status."""
        status_payload = await manager.get_status()
        status_payload["profile"] = node_config.profile_name
        status_payload["auth_user"] = node_config.auth.username
        status_payload["llm_backend"] = node_config.llm.backend
        return status_payload

    @app.post(
        "/admin/switch/{module}",
        dependencies=[Depends(auth.require_http_auth)],
    )
    async def admin_switch(module: str) -> dict[str, Any]:
        """Switch active GPU module or unload all ('none')."""
        try:
            return await manager.switch_to(module)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

    @app.post(
        "/v1/images/generations",
        dependencies=[Depends(auth.require_http_auth)],
    )
    async def openai_images_generations(
        payload: ImageGenerationRequest,
    ) -> dict[str, Any]:
        """OpenAI-compatible image generation backed by ComfyUI API workflow."""
        if payload.response_format != "b64_json":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="目前僅支援 response_format='b64_json'。",
            )

        try:
            width, height = _parse_image_dimensions(
                payload.size, payload.width, payload.height
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        comfyui_module = manager.get_module("comfyui")
        if comfyui_module is None or not comfyui_module.enabled:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ComfyUI 模組在目前 Profile 中未啟用。",
            )

        if manager.active_module != "comfyui":
            try:
                await manager.switch_to("comfyui")
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc
            except RuntimeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=str(exc),
                ) from exc

        seed = (
            payload.seed
            if payload.seed is not None
            else secrets.randbelow(2**32)
        )
        template = load_comfyui_api_workflow(comfyui_api_workflow_path)
        workflow_prompt = build_comfyui_api_prompt(
            template=template,
            prompt=payload.prompt,
            width=width,
            height=height,
            seed=seed,
            batch_size=payload.n,
            steps=payload.steps,
            checkpoint_filename=node_config.comfyui.checkpoint_filename,
        )

        client = await _get_http_client()
        client_id = uuid.uuid4().hex
        try:
            submit_resp = await client.post(
                f"{comfyui_module.base_url}/prompt",
                json={"prompt": workflow_prompt, "client_id": client_id},
            )
            submit_resp.raise_for_status()
            submit_data = submit_resp.json()
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"提交 ComfyUI 生圖任務失敗：{exc}",
            ) from exc

        prompt_id = submit_data.get("prompt_id")
        if not prompt_id:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="ComfyUI 未回傳有效的 prompt_id。",
            )

        deadline = time.monotonic() + image_generation_timeout
        image_refs: list[dict[str, Any]] = []
        while True:
            try:
                history_resp = await client.get(
                    f"{comfyui_module.base_url}/history/{prompt_id}"
                )
                history_resp.raise_for_status()
                history_data = history_resp.json()
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"查詢 ComfyUI 生圖進度失敗：{exc}",
                ) from exc

            entry = (
                history_data.get(prompt_id)
                if isinstance(history_data, dict)
                else None
            )
            if isinstance(entry, dict):
                status_block = entry.get("status") or {}
                if status_block.get("status_str") == "error":
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail="ComfyUI 執行工作流時發生錯誤。",
                    )
                outputs = entry.get("outputs") or {}
                for node_output in outputs.values():
                    if isinstance(node_output, dict) and node_output.get("images"):
                        image_refs.extend(node_output["images"])
                if image_refs:
                    break

            if time.monotonic() >= deadline:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="ComfyUI 生圖逾時，請稍後再試或檢查 Colab 日誌。",
                )
            await asyncio.sleep(image_poll_interval)

        encoded_items: list[dict[str, str]] = []
        for ref in image_refs[: payload.n]:
            filename = ref.get("filename")
            if not filename:
                continue
            params = {
                "filename": filename,
                "subfolder": ref.get("subfolder", ""),
                "type": ref.get("type", "output"),
            }
            try:
                view_resp = await client.get(
                    f"{comfyui_module.base_url}/view",
                    params=params,
                )
                view_resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"下載 ComfyUI 產出圖片失敗：{exc}",
                ) from exc

            encoded_items.append(
                {
                    "b64_json": base64.b64encode(view_resp.content).decode(
                        "ascii"
                    )
                }
            )

        if not encoded_items:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="ComfyUI 任務完成但未取得任何圖片檔案。",
            )

        return {
            "created": int(time.time()),
            "data": encoded_items,
        }

    @app.api_route(
        "/v1",
        methods=HTTP_METHODS,
        dependencies=[Depends(auth.require_http_auth)],
    )
    @app.api_route(
        "/v1/{path:path}",
        methods=HTTP_METHODS,
        dependencies=[Depends(auth.require_http_auth)],
    )
    async def proxy_openai_v1(request: Request, path: str = "") -> Response:
        """Auto-switch to LLM module and transparently proxy OpenAI /v1/* requests."""
        llm_module = manager.get_module("llm")
        if llm_module is None or not llm_module.enabled:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="LLM 模組在目前 Profile 中未啟用。",
            )

        if manager.active_module != "llm":
            try:
                await manager.switch_to("llm")
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc
            except RuntimeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=str(exc),
                ) from exc

        upstream_path = f"/v1/{path}" if path else "/v1"
        return await _proxy_http(request, llm_module, upstream_path)

    async def _proxy_comfyui_websocket(
        websocket: WebSocket,
        upstream_path: str,
    ) -> None:
        if not await auth.require_websocket_auth(websocket):
            return

        comfyui_module = manager.get_module("comfyui")
        if (
            comfyui_module is None
            or not comfyui_module.enabled
            or manager.active_module != "comfyui"
        ):
            await websocket.close(
                code=status.WS_1013_TRY_AGAIN_LATER,
                reason="ComfyUI module is not active",
            )
            return

        await websocket.accept()
        query = websocket.url.query
        normalized_path = (
            upstream_path if upstream_path.startswith("/") else f"/{upstream_path}"
        )
        upstream_ws_url = (
            f"ws://{comfyui_module.host}:{comfyui_module.port}{normalized_path}"
        )
        if query:
            upstream_ws_url = f"{upstream_ws_url}?{query}"

        upstream_origin = websockets.Origin(
            f"http://{comfyui_module.host}:{comfyui_module.port}"
        )

        try:
            async with websockets.connect(
                upstream_ws_url,
                origin=upstream_origin,
                max_size=None,
                open_timeout=15,
            ) as upstream_ws:
                async def client_to_upstream() -> None:
                    try:
                        while True:
                            message = await websocket.receive()
                            msg_type = message.get("type")
                            if msg_type == "websocket.disconnect":
                                break
                            if message.get("text") is not None:
                                await upstream_ws.send(message["text"])
                            elif message.get("bytes") is not None:
                                await upstream_ws.send(message["bytes"])
                    except WebSocketDisconnect:
                        pass

                async def upstream_to_client() -> None:
                    try:
                        async for message in upstream_ws:
                            if isinstance(message, bytes):
                                await websocket.send_bytes(message)
                            else:
                                await websocket.send_text(message)
                    except websockets.ConnectionClosed:
                        pass

                tasks = [
                    asyncio.create_task(client_to_upstream()),
                    asyncio.create_task(upstream_to_client()),
                ]
                _, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
        except Exception as exc:
            logger.warning("ComfyUI WebSocket proxy error: %s", exc)
            try:
                await websocket.close(
                    code=status.WS_1011_INTERNAL_ERROR,
                    reason="Upstream WebSocket error",
                )
            except Exception:
                pass

    @app.websocket("/ws")
    async def comfyui_ws_root(websocket: WebSocket) -> None:
        """Authenticated WebSocket proxy for ComfyUI /ws."""
        await _proxy_comfyui_websocket(websocket, "/ws")

    @app.websocket("/{path:path}")
    async def comfyui_ws_catchall(websocket: WebSocket, path: str) -> None:
        """Authenticated WebSocket proxy for any ComfyUI WebSocket path."""
        await _proxy_comfyui_websocket(websocket, f"/{path}")

    @app.api_route(
        "/",
        methods=HTTP_METHODS,
        dependencies=[Depends(auth.require_http_auth)],
    )
    @app.api_route(
        "/{path:path}",
        methods=HTTP_METHODS,
        dependencies=[Depends(auth.require_http_auth)],
    )
    async def proxy_comfyui_http(request: Request, path: str = "") -> Response:
        """Proxy ComfyUI at root when active; redirect to /admin otherwise."""
        comfyui_module = manager.get_module("comfyui")
        if (
            comfyui_module is None
            or not comfyui_module.enabled
            or manager.active_module != "comfyui"
        ):
            return RedirectResponse(
                url="/admin",
                status_code=status.HTTP_302_FOUND,
            )

        upstream_path = f"/{path}" if path else "/"
        return await _proxy_http(request, comfyui_module, upstream_path)

    return app


app = create_app()

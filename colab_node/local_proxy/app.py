"""FastAPI application wiring: control endpoints, OpenAI routes and HTTP/WS proxying."""

# 1. Standard Library
import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
import logging
import time
from typing import Any

# 2. Third-Party Libraries
from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import httpx
import websockets

# 3. Local Application / Library
from colab_node.local_proxy.config import (
    is_local_control_request,
    is_trusted_origin,
    load_local_proxy_config,
    LocalProxyConfig,
)
from colab_node.local_proxy.constants import (
    HTTP_METHODS,
    STATE_ERROR,
    UPSTREAM_DISCONNECT_HTTP_ERRORS,
)
from colab_node.local_proxy.headers import (
    filter_proxy_request_headers,
    filter_proxy_response_headers,
)
from colab_node.local_proxy.lifecycle import ColabLifecycleManager
from colab_node.local_proxy.openai_compat import (
    build_chat_completion_json,
    build_wakeup_message,
    iter_chat_completion_sse,
)
from colab_node.local_proxy.ui import render_wakeup_status_html


logger = logging.getLogger("colab_node.local_proxy")


def create_local_proxy_app(
    config: LocalProxyConfig | None = None,
    manager: ColabLifecycleManager | None = None,
    start_watchdog: bool = True,
) -> FastAPI:
    """Create the FastAPI application for the local Scale-to-Zero wakeup proxy."""
    proxy_config = config if config is not None else load_local_proxy_config()
    lifecycle = (
        manager if manager is not None else ColabLifecycleManager(proxy_config)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        timeout = httpx.Timeout(
            connect=15.0,
            read=proxy_config.proxy_timeout_seconds,
            write=60.0,
            pool=30.0,
        )
        app.state.http_client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
        )
        if start_watchdog:
            lifecycle.start_watchdog()
        try:
            yield
        finally:
            await lifecycle.close_local_resources()
            if app.state.http_client is not None:
                await app.state.http_client.aclose()

    app = FastAPI(
        title="Colab AI Node Local Auto-Wakeup Proxy",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.config = proxy_config
    app.state.manager = lifecycle
    app.state.http_client = None

    async def _get_http_client() -> httpx.AsyncClient:
        client: httpx.AsyncClient | None = app.state.http_client
        if client is None or client.is_closed:
            timeout = httpx.Timeout(
                connect=15.0,
                read=proxy_config.proxy_timeout_seconds,
                write=60.0,
                pool=30.0,
            )
            client = httpx.AsyncClient(timeout=timeout, follow_redirects=False)
            app.state.http_client = client
        return client

    async def _proxy_http_to_upstream(
        request: Request,
        upstream_path: str,
        override_body: bytes | None = None,
    ) -> Response:
        client = await _get_http_client()
        query = request.url.query
        normalized_path = (
            upstream_path if upstream_path.startswith("/") else f"/{upstream_path}"
        )
        upstream_url = f"{proxy_config.upstream_base_url}{normalized_path}"
        if query:
            upstream_url = f"{upstream_url}?{query}"

        headers = filter_proxy_request_headers(
            request.headers,
            proxy_config.upstream_host_port,
            lifecycle.upstream_api_key,
        )
        body = (
            override_body
            if override_body is not None
            else await request.body()
        )

        lifecycle.begin_request()
        upstream_req = client.build_request(
            method=request.method,
            url=upstream_url,
            headers=headers,
            content=body if body else None,
        )

        try:
            upstream_resp = await client.send(upstream_req, stream=True)
        except httpx.TimeoutException as exc:
            lifecycle.end_request()
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"上游 Colab 處理逾時（SSH 通道維持連線）：{exc}",
            ) from exc
        except UPSTREAM_DISCONNECT_HTTP_ERRORS as exc:
            lifecycle.end_request()
            await lifecycle.mark_upstream_disconnected(str(exc))
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    f"上游 Colab 連線失敗（{exc}），已重設為待喚醒狀態，"
                    "請稍後重試以自動重新啟動。"
                ),
            ) from exc
        except httpx.HTTPError as exc:
            lifecycle.end_request()
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"上游請求發生錯誤：{exc}",
            ) from exc

        try:
            resp_headers = filter_proxy_response_headers(upstream_resp.headers)
            content_type = upstream_resp.headers.get("content-type", "")
            if "text/event-stream" in content_type.lower():
                resp_headers.setdefault("Cache-Control", "no-cache")
                resp_headers.setdefault("X-Accel-Buffering", "no")

            async def _stream_body() -> AsyncIterator[bytes]:
                try:
                    async for chunk in upstream_resp.aiter_raw():
                        lifecycle.touch_activity()
                        yield chunk
                except httpx.TimeoutException as exc:
                    logger.warning(
                        "Upstream response stream timed out (keeping tunnel): %s",
                        exc,
                    )
                    raise
                except UPSTREAM_DISCONNECT_HTTP_ERRORS as exc:
                    await lifecycle.mark_upstream_disconnected(str(exc))
                    raise
                finally:
                    await upstream_resp.aclose()
                    lifecycle.end_request()

            return StreamingResponse(
                _stream_body(),
                status_code=upstream_resp.status_code,
                headers=resp_headers,
            )
        except BaseException:
            await upstream_resp.aclose()
            lifecycle.end_request()
            raise

    @app.get("/health")
    async def health() -> dict[str, Any]:
        """Always-available local proxy health endpoint."""
        return {
            "status": "ok",
            "proxy": True,
            "colab_state": lifecycle.state,
        }

    @app.get("/proxy/status")
    async def proxy_status() -> dict[str, Any]:
        """Return detailed proxy lifecycle and idle watchdog status."""
        return lifecycle.get_status_snapshot()

    def _require_local_control(request: Request) -> None:
        client_host = request.client.host if request.client else None
        if not is_local_control_request(client_host, request.headers.get("origin")):
            logger.warning(
                "Rejected non-local control request %s from %s (origin=%s)",
                request.url.path,
                client_host,
                request.headers.get("origin"),
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="此操作僅允許由本機發起。",
            )

    @app.post("/proxy/start")
    async def proxy_start(request: Request) -> dict[str, Any]:
        """Manually trigger background Colab startup, optionally with `{"profile": ...}`."""
        _require_local_control(request)
        requested_profile: str | None = None
        raw_body = await request.body()
        if raw_body.strip():
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="請求內容必須是 JSON。",
                ) from exc
            if isinstance(body, dict) and body.get("profile") is not None:
                requested_profile = str(body["profile"])

        switching = False
        if requested_profile is not None:
            try:
                outcome = await lifecycle.request_profile(requested_profile)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc
            switching = outcome == "switching"
        started = switching or await lifecycle.ensure_starting()
        payload = lifecycle.get_status_snapshot()
        payload["started"] = started
        return payload

    @app.post("/proxy/stop")
    async def proxy_stop(request: Request) -> dict[str, Any]:
        """Manually stop SSH tunnel and Colab session immediately."""
        _require_local_control(request)
        snapshot = await lifecycle.shutdown_colab(reason="manual")
        snapshot["stopped"] = snapshot.get("state") != STATE_ERROR
        return snapshot

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        """Forward /v1/models when ready; return valid fallback model list otherwise."""
        if not lifecycle.is_serving:
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=lifecycle.get_fallback_models_payload(),
            )
        fallback = JSONResponse(
            status_code=status.HTTP_200_OK,
            content=lifecycle.get_fallback_models_payload(),
        )
        try:
            upstream_resp = await _proxy_http_to_upstream(request, "/v1/models")
        except HTTPException:
            return fallback
        body = b""
        try:
            if isinstance(upstream_resp, StreamingResponse):
                body = b"".join(
                    [chunk async for chunk in upstream_resp.body_iterator]
                )
            else:
                body = bytes(upstream_resp.body)
        except httpx.HTTPError:
            return fallback
        finally:
            iterator = getattr(upstream_resp, "body_iterator", None)
            aclose = getattr(iterator, "aclose", None)
            if aclose is not None:
                await aclose()
        try:
            listing = json.loads(body.decode("utf-8"))
            data = listing["data"]
            if upstream_resp.status_code != 200 or not isinstance(data, list):
                raise ValueError("unexpected upstream /v1/models payload")
        except (UnicodeDecodeError, ValueError, KeyError, TypeError):
            # e.g. comfyui-only profile: keep the picker usable so users can switch.
            return fallback
        # Keep upstream models first, then append every selectable profile model.
        known = {item.get("id") for item in data if isinstance(item, dict)}
        for model_id in lifecycle.catalog_model_ids():
            if model_id not in known:
                data.append(
                    {
                        "id": model_id,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "colab-ai-node",
                    }
                )
        return JSONResponse(status_code=status.HTTP_200_OK, content=listing)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        """A-mode chat endpoint: instant wakeup response when offline, transparent proxy when ready."""
        raw_body = await request.body()
        payload: dict[str, Any] = {}
        parsed_ok = False
        if raw_body:
            try:
                loaded = json.loads(raw_body.decode("utf-8"))
                if isinstance(loaded, dict):
                    payload = loaded
                    parsed_ok = True
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed_ok = False

        target_profile = lifecycle.profile_for_model(
            payload.get("model") if isinstance(payload.get("model"), str) else None
        )
        switching = lifecycle.is_switching
        # A model switch stops the running VM, so only same-machine clients may
        # trigger it: browsers always send Origin on cross-site simple POSTs.
        if (
            target_profile is not None
            and (
                target_profile != lifecycle.active_profile
                or lifecycle.is_switching
                or lifecycle.pending_profile is not None
            )
            and not is_trusted_origin(request.headers.get("origin"))
        ):
            logger.warning(
                "Rejected model switch to '%s' from untrusted origin %s",
                target_profile,
                request.headers.get("origin"),
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="切換模型僅允許由本機發起。",
            )
        if target_profile is not None:
            switching = (await lifecycle.request_profile(target_profile)) == "switching"

        if switching or not lifecycle.is_ready:
            if not switching:
                await lifecycle.ensure_starting()
            snapshot = lifecycle.get_status_snapshot()
            requested_model = str(
                payload.get("model") or lifecycle.effective_model_id
            )
            message_text = build_wakeup_message(snapshot, proxy_config.port)
            if bool(payload.get("stream", False)):
                chunks = iter_chat_completion_sse(requested_model, message_text)

                async def _sse_gen() -> AsyncIterator[bytes]:
                    for item in chunks:
                        yield item

                return StreamingResponse(
                    _sse_gen(),
                    status_code=status.HTTP_200_OK,
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                    },
                )

            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=build_chat_completion_json(
                    requested_model, message_text
                ),
            )

        override_body = raw_body
        if parsed_ok and isinstance(payload.get("model"), str):
            mapped_model = lifecycle.resolve_upstream_model(payload["model"])
            if mapped_model and mapped_model != payload["model"]:
                payload["model"] = mapped_model
                override_body = json.dumps(payload, ensure_ascii=False).encode(
                    "utf-8"
                )

        return await _proxy_http_to_upstream(
            request,
            "/v1/chat/completions",
            override_body=override_body,
        )

    @app.post("/v1/images/generations")
    async def images_generations(request: Request) -> Response:
        """Forward image generation when ready; trigger wakeup and return 503 otherwise."""
        if not lifecycle.is_serving:
            await lifecycle.ensure_starting()
            snapshot = lifecycle.get_status_snapshot()
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "detail": (
                        f"正在自動啟動 Colab {proxy_config.gpu}，約 2–3 分鐘就緒，請稍後再試。"
                        f"（目前進度：{snapshot['stage_message']}）"
                    ),
                    "colab_state": snapshot["state"],
                    "stage_message": snapshot["stage_message"],
                },
            )
        return await _proxy_http_to_upstream(request, "/v1/images/generations")

    async def _proxy_websocket(
        websocket: WebSocket,
        upstream_path: str,
    ) -> None:
        if not lifecycle.is_serving:
            await websocket.close(
                code=status.WS_1013_TRY_AGAIN_LATER,
                reason="Colab is not ready",
            )
            return

        await websocket.accept()
        query = websocket.url.query
        normalized_path = (
            upstream_path if upstream_path.startswith("/") else f"/{upstream_path}"
        )
        upstream_ws_url = f"{proxy_config.upstream_ws_base_url}{normalized_path}"
        if query:
            upstream_ws_url = f"{upstream_ws_url}?{query}"

        upstream_origin = websockets.Origin(proxy_config.upstream_base_url)
        extra_headers = (
            {"Authorization": f"Bearer {lifecycle.upstream_api_key}"}
            if lifecycle.upstream_api_key
            else {}
        )

        lifecycle.begin_request()
        try:
            async with websockets.connect(
                upstream_ws_url,
                origin=upstream_origin,
                additional_headers=extra_headers,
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
                            lifecycle.touch_activity()
                            if message.get("text") is not None:
                                await upstream_ws.send(message["text"])
                            elif message.get("bytes") is not None:
                                await upstream_ws.send(message["bytes"])
                    except (WebSocketDisconnect, websockets.ConnectionClosed):
                        pass

                async def upstream_to_client() -> None:
                    try:
                        async for message in upstream_ws:
                            lifecycle.touch_activity()
                            if isinstance(message, bytes):
                                await websocket.send_bytes(message)
                            else:
                                await websocket.send_text(message)
                    except (websockets.ConnectionClosed, WebSocketDisconnect):
                        pass

                tasks = [
                    asyncio.create_task(client_to_upstream()),
                    asyncio.create_task(upstream_to_client()),
                ]
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                for task in done:
                    if not task.cancelled():
                        exc = task.exception()
                        if exc is not None:
                            logger.debug("WebSocket relay task ended with: %s", exc)
        except websockets.exceptions.InvalidStatus as exc:
            # Protocol-level rejection (e.g. Gateway returns HTTP 403 when ComfyUI is not active)
            # does NOT mean the SSH tunnel or Colab VM is dead.
            logger.info("Upstream WebSocket rejected handshake (keeping tunnel): %s", exc)
            try:
                await websocket.close(
                    code=status.WS_1013_TRY_AGAIN_LATER,
                    reason="Upstream WebSocket unavailable",
                )
            except Exception:
                pass
        except (
            OSError,
            TimeoutError,
            asyncio.TimeoutError,
            EOFError,
            websockets.exceptions.InvalidHandshake,
        ) as exc:
            logger.warning("Local proxy WebSocket transport error: %s", exc)
            await lifecycle.mark_upstream_disconnected(str(exc))
            try:
                await websocket.close(
                    code=status.WS_1011_INTERNAL_ERROR,
                    reason="Upstream WebSocket error",
                )
            except Exception:
                pass
        finally:
            lifecycle.end_request()

    @app.websocket("/ws")
    async def proxy_ws_root(websocket: WebSocket) -> None:
        """Transparent WebSocket proxy for /ws when Colab is ready."""
        await _proxy_websocket(websocket, "/ws")

    @app.websocket("/{path:path}")
    async def proxy_ws_catchall(websocket: WebSocket, path: str) -> None:
        """Transparent WebSocket proxy for any upstream WebSocket path."""
        await _proxy_websocket(websocket, f"/{path}")

    @app.api_route("/", methods=HTTP_METHODS)
    @app.api_route("/{path:path}", methods=HTTP_METHODS)
    async def proxy_catchall_http(request: Request, path: str = "") -> Response:
        """Proxy all remaining HTTP routes when ready; serve status page for / and /admin offline."""
        upstream_path = f"/{path}" if path else "/"
        if lifecycle.is_serving:
            return await _proxy_http_to_upstream(request, upstream_path)

        normalized = upstream_path.rstrip("/") or "/"
        if request.method == "GET" and normalized in {"/", "/admin"}:
            return HTMLResponse(
                content=render_wakeup_status_html(proxy_config),
                status_code=status.HTTP_200_OK,
            )

        snapshot = lifecycle.get_status_snapshot()
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": (
                    f"Colab {proxy_config.gpu} 尚未就緒（目前狀態：{snapshot['state']}）。"
                    "可透過 POST /proxy/start 或瀏覽 /admin 觸發開機。"
                ),
                "colab_state": snapshot["state"],
                "stage_message": snapshot["stage_message"],
            },
        )

    return app

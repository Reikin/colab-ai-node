"""OpenAI-compatible wake-up replies (JSON and SSE) served while Colab is not ready."""

# 1. Standard Library
import json
import time
from typing import Any, Mapping
import uuid

# 3. Local Application / Library
from colab_node.local_proxy.constants import STATE_IDLE, STATE_STOPPING


def build_wakeup_message(
    snapshot: Mapping[str, Any],
    proxy_port: int,
) -> str:
    """Build friendly Traditional Chinese A-mode status message while Colab wakes up."""
    state = str(snapshot.get("state", STATE_IDLE))
    state_label = str(snapshot.get("state_label", state))
    stage_message = str(snapshot.get("stage_message", ""))
    gpu = str(snapshot.get("gpu", "L4"))
    elapsed = snapshot.get("startup_elapsed_seconds")
    prev_error = snapshot.get("previous_error") or snapshot.get("last_error")

    pending_profile = snapshot.get("pending_profile")
    if snapshot.get("switching") and pending_profile:
        return "\n".join(
            [
                f"🔄 正在切換模型至 colab-{pending_profile}（Profile：{pending_profile}）。",
                f"目前進度：{stage_message}",
                "切換需要先關閉目前的 Colab 再重新開機與載入模型，預估 5–8 分鐘，完成後再發送一次訊息即可開始對話。",
                f"進度看板：http://127.0.0.1:{proxy_port}/admin",
            ]
        )

    if state == STATE_STOPPING:
        return "\n".join(
            [
                f"⏳ 正在關閉 Google Colab {gpu} AI 節點（狀態：{state_label}）。",
                f"目前進度：{stage_message}",
                "請稍候數秒待關機完成後，再發送一次訊息即可重新自動喚醒。",
                f"進度看板：http://127.0.0.1:{proxy_port}/admin",
            ]
        )

    elapsed_text = (
        f"已等待約 {int(elapsed)} 秒"
        if isinstance(elapsed, (int, float)) and elapsed >= 1
        else "剛剛觸發背景開機"
    )
    lines = [
        f"⏳ 正在自動啟動 Google Colab {gpu} AI 節點（狀態：{state_label}）。",
        f"目前進度：{stage_message}",
        f"耗時資訊：{elapsed_text}，完整開機與載入模型預估需要 2–3 分鐘，請稍候再發送一次訊息即可開始對話。",
        f"進度看板：http://127.0.0.1:{proxy_port}/admin",
    ]
    if prev_error:
        lines.append(f"⚠️ 上次啟動紀錄到錯誤（{prev_error}），系統正在自動重試中。")
    return "\n".join(lines)


def build_chat_completion_json(model: str, content: str) -> dict[str, Any]:
    """Build standard OpenAI non-streaming chat.completion response."""
    return {
        "id": f"chatcmpl-wakeup-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


def iter_chat_completion_sse(model: str, content: str) -> list[bytes]:
    """Build standard OpenAI SSE chunks (role -> content -> stop -> [DONE])."""
    chunk_id = f"chatcmpl-wakeup-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    chunks = [
        {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": content},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        },
    ]
    encoded = [
        f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8")
        for item in chunks
    ]
    encoded.append(b"data: [DONE]\n\n")
    return encoded

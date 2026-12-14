"""End-to-end smoke test script: Q&A (/v1/chat/completions) + Image Gen (/v1/images/generations)."""

# 1. Standard Library
import argparse
import base64
from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

# 2. Third-Party Libraries
import httpx


DEFAULT_QUESTION = "請用繁體中文一句話自我介紹，並告訴我 17 乘以 23 等於多少？"
DEFAULT_IMAGE_PROMPT = (
    "a cute orange tabby cat wearing tiny round glasses reading a book "
    "in a cozy sunlit cafe, detailed digital illustration"
)


@dataclass
class ChatTestResult:
    """Structured result and throughput metrics from a streaming chat test."""

    text: str
    model: str
    ttft_ms: float
    generation_seconds: float
    total_seconds: float
    output_tokens: int
    tokens_estimated: bool
    tokens_per_second: float

    def format_metrics(self) -> str:
        """Format TTFT, duration, output token count, and throughput."""
        token_suffix = "（以 chunk 數估算）" if self.tokens_estimated else ""
        return (
            f"模型：{self.model}｜"
            f"TTFT：{self.ttft_ms:.1f} ms｜"
            f"生成耗時：{self.generation_seconds:.2f} s｜"
            f"輸出 Token：{self.output_tokens}{token_suffix}｜"
            f"平均速度：{self.tokens_per_second:.2f} tokens/sec"
        )


def normalize_base_url(raw_url: str) -> str:
    """Normalize tunnel URL to root origin without trailing slash or /v1."""
    url = raw_url.strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    return url


def run_chat_test(
    client: httpx.Client,
    base_url: str,
    headers: dict[str, str],
    question: str,
    clock: Callable[[], float] = time.perf_counter,
) -> ChatTestResult:
    """Query /v1/models and run a streaming chat completion measuring TTFT and tok/s."""
    model_id = "default"
    try:
        models_resp = client.get(f"{base_url}/v1/models", headers=headers)
        if models_resp.status_code == 200:
            models_data = models_resp.json().get("data") or []
            if models_data and isinstance(models_data[0], dict):
                model_id = str(models_data[0].get("id") or "default")
    except httpx.HTTPError:
        pass

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "user", "content": question},
        ],
        "temperature": 0.3,
        "max_tokens": 1024,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    token_chunks = 0
    usage_completion_tokens: int | None = None
    t_first_token: float | None = None

    t_start = clock()
    with client.stream(
        "POST",
        f"{base_url}/v1/chat/completions",
        headers=headers,
        json=payload,
    ) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()

        if "application/json" in content_type and "text/event-stream" not in content_type:
            raw_body = resp.read()
            t_first_token = clock()
            data = json.loads(raw_body.decode("utf-8"))
            usage = data.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                usage_completion_tokens = int(usage["completion_tokens"])
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"Unexpected chat response (no choices): {data}")
            message = choices[0].get("message") or {}
            msg_content = str(message.get("content") or "")
            msg_reasoning = str(message.get("reasoning_content") or "")
            if msg_content:
                content_parts.append(msg_content)
                token_chunks += 1
            if msg_reasoning:
                reasoning_parts.append(msg_reasoning)
                if not msg_content:
                    token_chunks += 1
        else:
            for line in resp.iter_lines():
                stripped = line.strip()
                if not stripped or stripped.startswith(":"):
                    continue
                if not stripped.startswith("data:"):
                    continue
                raw_data = stripped[5:].strip()
                if raw_data == "[DONE]":
                    break
                chunk = json.loads(raw_data)
                usage = chunk.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    usage_completion_tokens = int(usage["completion_tokens"])
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                delta_content = delta.get("content")
                delta_reasoning = delta.get("reasoning_content")
                has_token = False
                if delta_content:
                    content_parts.append(str(delta_content))
                    has_token = True
                if delta_reasoning:
                    reasoning_parts.append(str(delta_reasoning))
                    has_token = True
                if has_token:
                    if t_first_token is None:
                        t_first_token = clock()
                    token_chunks += 1

    t_end = clock()
    total_seconds = max(t_end - t_start, 1e-6)
    if t_first_token is None:
        t_first_token = t_end

    ttft_ms = max(0.0, (t_first_token - t_start) * 1000.0)
    decode_elapsed = t_end - t_first_token
    generation_seconds = decode_elapsed if decode_elapsed > 0 else total_seconds

    if usage_completion_tokens is not None and usage_completion_tokens > 0:
        output_tokens = usage_completion_tokens
        tokens_estimated = False
    else:
        output_tokens = token_chunks
        tokens_estimated = True

    tokens_per_second = (
        output_tokens / generation_seconds if generation_seconds > 0 else 0.0
    )

    content = "".join(content_parts).strip()
    reasoning = "".join(reasoning_parts).strip()
    if content:
        text = content
    elif reasoning:
        text = f"[reasoning_content]\n{reasoning}"
    else:
        raise RuntimeError("Empty streaming chat response content")

    return ChatTestResult(
        text=text,
        model=model_id,
        ttft_ms=ttft_ms,
        generation_seconds=generation_seconds,
        total_seconds=total_seconds,
        output_tokens=output_tokens,
        tokens_estimated=tokens_estimated,
        tokens_per_second=tokens_per_second,
    )


def run_image_test(
    client: httpx.Client,
    base_url: str,
    headers: dict[str, str],
    prompt: str,
    size: str,
    output_path: Path,
) -> Path:
    """Call /v1/images/generations and save decoded PNG to output_path."""
    payload = {
        "prompt": prompt,
        "size": size,
        "n": 1,
        "response_format": "b64_json",
    }
    resp = client.post(
        f"{base_url}/v1/images/generations",
        headers=headers,
        json=payload,
    )
    resp.raise_for_status()
    data = resp.json()
    items = data.get("data") or []
    if not items or not items[0].get("b64_json"):
        raise RuntimeError(f"Unexpected image response (no b64_json): {data}")

    image_bytes = base64.b64decode(items[0]["b64_json"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(image_bytes)
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Colab AI Node 一鍵煙霧測試（問答 + 生圖）"
    )
    parser.add_argument(
        "--url",
        required=True,
        help="Cloudflare Quick Tunnel 網址（例：https://xxxx.trycloudflare.com）",
    )
    parser.add_argument(
        "--password",
        required=True,
        help="節點登入密碼 / Bearer Token（NODE_API_KEY）",
    )
    parser.add_argument(
        "--question",
        default=DEFAULT_QUESTION,
        help="LLM 測試問題（預設為繁體中文簡單問答）",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_IMAGE_PROMPT,
        help="ComfyUI 生圖測試提示詞",
    )
    parser.add_argument(
        "--size",
        default="1024x1024",
        help="產圖尺寸，格式 <寬>x<高>（預設 1024x1024）",
    )
    parser.add_argument(
        "--output",
        default="test_output.png",
        help="產出圖片儲存路徑（預設 test_output.png）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="單一請求逾時秒數（預設 600 秒，容納首次下載模型與 VRAM 切換）",
    )
    parser.add_argument(
        "--skip-chat",
        action="store_true",
        help="略過 LLM 問答測試",
    )
    parser.add_argument(
        "--skip-image",
        action="store_true",
        help="略過 ComfyUI 生圖測試",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_url = normalize_base_url(args.url)
    headers = {"Authorization": f"Bearer {args.password}"}

    timeout = httpx.Timeout(connect=30.0, read=args.timeout, write=60.0, pool=30.0)
    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        print(f"[1/3] 檢查節點健康狀態：{base_url}/health")
        health_resp = client.get(f"{base_url}/health")
        health_resp.raise_for_status()
        print(f"      狀態正常：{health_resp.json()}")

        if not args.skip_chat:
            print(f"\n[2/3] 執行簡單問答測試（首次會自動切換至 LLM 模式）...")
            print(f"      問題：{args.question}")
            chat_result = run_chat_test(client, base_url, headers, args.question)
            print(f"      效能：{chat_result.format_metrics()}")
            print(f"      回覆：\n{chat_result.text}")
        else:
            print("\n[2/3] 已略過 LLM 問答測試。")

        if not args.skip_image:
            print(
                f"\n[3/3] 執行簡單指令產圖測試（會自動釋放 LLM 並切換至 ComfyUI，首次下載權重需數分鐘）..."
            )
            print(f"      Prompt：{args.prompt}")
            saved_path = run_image_test(
                client,
                base_url,
                headers,
                prompt=args.prompt,
                size=args.size,
                output_path=Path(args.output),
            )
            size_kb = saved_path.stat().st_size / 1024
            print(f"      生圖完成！已儲存至：{saved_path.resolve()} ({size_kb:.1f} KB)")
        else:
            print("\n[3/3] 已略過 ComfyUI 生圖測試。")

    print("\n煙霧測試全部通過！")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except httpx.HTTPStatusError as exc:
        print(
            f"ERROR: HTTP {exc.response.status_code} - {exc.response.text[:500]}",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

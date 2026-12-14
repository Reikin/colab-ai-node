"""End-to-end smoke test script: Q&A (/v1/chat/completions) + Image Gen (/v1/images/generations)."""

# 1. Standard Library
import argparse
import base64
from pathlib import Path
import sys
from typing import Any

# 2. Third-Party Libraries
import httpx


DEFAULT_QUESTION = "請用繁體中文一句話自我介紹，並告訴我 17 乘以 23 等於多少？"
DEFAULT_IMAGE_PROMPT = (
    "a cute orange tabby cat wearing tiny round glasses reading a book "
    "in a cozy sunlit cafe, detailed digital illustration"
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
) -> str:
    """Query /v1/models and send a simple chat completion question."""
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
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = client.post(
        f"{base_url}/v1/chat/completions",
        headers=headers,
        json=payload,
    )
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Unexpected chat response (no choices): {data}")
    message = choices[0].get("message") or {}
    content = str(message.get("content") or "").strip()
    if content:
        return content
    reasoning = str(message.get("reasoning_content") or "").strip()
    if reasoning:
        return f"[reasoning_content]\n{reasoning}"
    raise RuntimeError(f"Empty chat response content: {data}")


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
            answer = run_chat_test(client, base_url, headers, args.question)
            print(f"      回覆：\n{answer}")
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

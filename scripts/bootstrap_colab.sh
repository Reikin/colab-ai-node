#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export NODE_PROFILE="${NODE_PROFILE:-default}"
export NODE_AUTH_USER="${NODE_AUTH_USER:-admin}"
export GATEWAY_HOST="${GATEWAY_HOST:-127.0.0.1}"
export GATEWAY_PORT="${GATEWAY_PORT:-8000}"
export NODE_AUTO_START="${NODE_AUTO_START:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
ENABLE_TUNNEL="${ENABLE_TUNNEL:-1}"
KEEP_ALIVE="${KEEP_ALIVE:-0}"

GATEWAY_LOG="/tmp/colab_gateway.log"
TUNNEL_LOG="/tmp/cloudflared.log"

if [[ -z "${NODE_API_KEY:-}" ]]; then
  NODE_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
  export NODE_API_KEY
  GENERATED_NOTE="（自動產生的隨機密碼，請妥善保存）"
else
  GENERATED_NOTE="（使用自訂密碼）"
fi

if [[ "${ENABLE_TUNNEL}" == "1" ]]; then
  TOTAL_STEPS=4
else
  TOTAL_STEPS=2
fi

echo "==> [1/${TOTAL_STEPS}] 安裝 Gateway Python 套件..."
cd "${REPO_DIR}"
if command -v uv >/dev/null 2>&1; then
  uv pip install --system --python "$(command -v python3)" -q -e .
  if ! python3 -c "import hf_transfer" >/dev/null 2>&1; then
    uv pip install --system --python "$(command -v python3)" -q hf_transfer || true
  fi
else
  python3 -m pip install -q -e .
  if ! python3 -c "import hf_transfer" >/dev/null 2>&1; then
    python3 -m pip install -q hf_transfer || true
  fi
fi

if [[ "${ENABLE_TUNNEL}" == "1" ]]; then
  echo "==> [2/${TOTAL_STEPS}] 檢查並安裝 cloudflared..."
  if ! command -v cloudflared >/dev/null 2>&1; then
    curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
      -o /usr/local/bin/cloudflared
    chmod +x /usr/local/bin/cloudflared
  fi
fi

# 清理先前殘留的背景程序（若有）
pkill -f "uvicorn colab_node.gateway:app" >/dev/null 2>&1 || true
if [[ "${ENABLE_TUNNEL}" == "1" ]]; then
  pkill -f "cloudflared tunnel --no-autoupdate --url" >/dev/null 2>&1 || true
fi
sleep 1

GATEWAY_STEP=$((ENABLE_TUNNEL == 1 ? 3 : 2))
echo "==> [${GATEWAY_STEP}/${TOTAL_STEPS}] 啟動 FastAPI Gateway (http://${GATEWAY_HOST}:${GATEWAY_PORT})..."
: > "${GATEWAY_LOG}"
nohup python3 -m uvicorn colab_node.gateway:app \
  --host "${GATEWAY_HOST}" \
  --port "${GATEWAY_PORT}" \
  --log-level info \
  </dev/null > "${GATEWAY_LOG}" 2>&1 &
GATEWAY_PID=$!

HEALTH_OK=0
for _ in $(seq 1 45); do
  if curl -fsS "http://${GATEWAY_HOST}:${GATEWAY_PORT}/health" >/dev/null 2>&1; then
    HEALTH_OK=1
    break
  fi
  if ! kill -0 "${GATEWAY_PID}" >/dev/null 2>&1; then
    echo "ERROR: Gateway 程序提前退出，日誌如下：" >&2
    tail -n 50 "${GATEWAY_LOG}" >&2
    exit 1
  fi
  sleep 1
done

if [[ "${HEALTH_OK}" -ne 1 ]]; then
  echo "ERROR: Gateway 健康檢查逾時，日誌如下：" >&2
  tail -n 50 "${GATEWAY_LOG}" >&2
  exit 1
fi

TUNNEL_PID=""
TUNNEL_URL=""

if [[ "${ENABLE_TUNNEL}" == "1" ]]; then
  echo "==> [4/${TOTAL_STEPS}] 啟動 Cloudflare Quick Tunnel..."
  : > "${TUNNEL_LOG}"
  nohup cloudflared tunnel --no-autoupdate --url "http://${GATEWAY_HOST}:${GATEWAY_PORT}" \
    </dev/null > "${TUNNEL_LOG}" 2>&1 &
  TUNNEL_PID=$!

  for _ in $(seq 1 60); do
    TUNNEL_URL="$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "${TUNNEL_LOG}" | head -n 1 || true)"
    if [[ -n "${TUNNEL_URL}" ]]; then
      break
    fi
    if ! kill -0 "${TUNNEL_PID}" >/dev/null 2>&1; then
      echo "ERROR: cloudflared 程序提前退出，日誌如下：" >&2
      tail -n 50 "${TUNNEL_LOG}" >&2
      exit 1
    fi
    sleep 1
  done

  if [[ -z "${TUNNEL_URL}" ]]; then
    echo "ERROR: 無法在 60 秒內擷取 Cloudflare Quick Tunnel URL，日誌如下：" >&2
    tail -n 50 "${TUNNEL_LOG}" >&2
    exit 1
  fi

  echo ""
  echo "========================================================================"
  echo "  Colab AI Node 已成功啟動！（Cloudflare Quick Tunnel 模式）"
  echo "========================================================================"
  echo "  Profile           : ${NODE_PROFILE}"
  echo "  Public Tunnel URL : ${TUNNEL_URL}"
  echo "  控制面板 (/admin) : ${TUNNEL_URL}/admin"
  echo "  OpenAI Base URL   : ${TUNNEL_URL}/v1"
  echo "  登入帳號          : ${NODE_AUTH_USER}"
  echo "  密碼 / API Key    : ${NODE_API_KEY} ${GENERATED_NOTE}"
  echo "------------------------------------------------------------------------"
  echo "  Gateway 日誌      : ${GATEWAY_LOG} (PID: ${GATEWAY_PID})"
  echo "  Tunnel 日誌       : ${TUNNEL_LOG} (PID: ${TUNNEL_PID})"
  echo "  提示：初始模組正在背景載入（首次下載模型需數分鐘），可開啟 /admin 查看進度。"
  echo "  提示：本機端可執行以下指令驗證問答＋生圖："
  echo "        uv run python scripts/smoke_test.py --url ${TUNNEL_URL} --password ${NODE_API_KEY}"
  echo "========================================================================"
  echo ""
else
  echo ""
  echo "========================================================================"
  echo "  Colab AI Node 已成功啟動！（SSH 本地 Port Forwarding 模式，無公網暴露）"
  echo "========================================================================"
  echo "  Profile           : ${NODE_PROFILE}"
  echo "  遠端 Gateway 位址 : http://${GATEWAY_HOST}:${GATEWAY_PORT}"
  echo "  登入帳號          : ${NODE_AUTH_USER}"
  echo "  密碼 / API Key    : ${NODE_API_KEY} ${GENERATED_NOTE}"
  echo "------------------------------------------------------------------------"
  echo "  Gateway 日誌      : ${GATEWAY_LOG} (PID: ${GATEWAY_PID})"
  echo "  提示：已略過 cloudflared（ENABLE_TUNNEL=0），請透過 SSH -L 8000:${GATEWAY_HOST}:${GATEWAY_PORT} 存取。"
  echo "  提示：初始模組正在背景載入（首次下載模型需數分鐘），可開啟本機 /admin 查看進度。"
  echo "========================================================================"
  echo ""
fi

if [[ "${KEEP_ALIVE}" == "1" ]]; then
  trap 'echo "正在停止 Gateway 與 Tunnel..."; kill "${GATEWAY_PID}" ${TUNNEL_PID:+${TUNNEL_PID}} 2>/dev/null || true; exit 0' INT TERM
  echo "==> 即時追蹤 Gateway 日誌（按停止鍵可結束整個節點）..."
  tail -n 30 -f "${GATEWAY_LOG}"
fi

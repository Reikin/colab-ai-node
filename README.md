# colab-ai-node

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Reikin/colab-ai-node/blob/main/notebooks/colab_ai_node.ipynb)

模組化 **Google Colab L4 AI 節點**：單卡整合 **Qwen3.5-27B Abliterated（`llama-server`）** 與 **ComfyUI 完整介面（FLUX.1 Dev FP8 + ComfyUI-Manager）**，透過統一 **FastAPI Gateway** 進行 **VRAM 互斥自動切換** 與 **Cloudflare Quick Tunnel 認證保護**，並搭配本機 Windows Docker **Open WebUI** 持久化對話紀錄與長期記憶。

---

## 系統架構

Google Colab L4 單卡可用 VRAM 約 **22.5 GB**，無法同時常駐 27B GGUF 模型（約 16.6 GB + KV Cache）與 FLUX.1 Dev FP8 模型。本專案透過 `VRAMManager`（`asyncio.Lock` 互斥鎖）保證**同一時間最多僅有一個重型 GPU 模組運行**，切換時會先優雅停止舊程序（`SIGTERM` → 逾時後 `SIGKILL`）釋放顯存，再啟動新模組並等待健康檢查就緒。

```text
+-----------------------------------+       HTTPS / WSS (Cloudflare Quick Tunnel)
|  本機 Windows                     | ---------------------------------------------+
|  - Open WebUI (Docker :3000)      |   Authorization: Bearer <NODE_API_KEY>       |
|  - 瀏覽器 (/admin & ComfyUI /)    |   或 HTTP Basic Auth (admin / <NODE_API_KEY>)|
|  - scripts/smoke_test.py          |                                              v
+-----------------------------------+       +----------------------------------------------+
                                            |  Google Colab L4                             |
                                            |  FastAPI Gateway (127.0.0.1:8000)            |
                                            |  - /health (免驗證探活)                       |
                                            |  - /admin (繁體中文控制面板 + VRAM 監控)      |
                                            |  - /v1/chat/completions -> 自動切至 LLM      |
                                            |  - /v1/images/generations -> 自動切至 ComfyUI|
                                            |  - / 與 /ws -> ComfyUI 完整 WebUI 反向代理   |
                                            +------------------+---------------------------+
                                                               | VRAMManager (互斥鎖)
                                            +------------------+------------------+
                                            | (擇一常駐)                           |
                                            v                                     v
                              +---------------------------+         +---------------------------+
                              | llama-server (:8081)      |         | ComfyUI (:8188)           |
                              | Qwen3.5-27B Abliterated   |         | FLUX.1 Dev FP8 + Manager  |
                              | Q4_K_M + Q8_0 KV Cache    |         | --normalvram              |
                              +---------------------------+         +---------------------------+
```

---

## 快速開始（Google Colab L4）

### 步驟 1：點擊 Open in Colab
點擊本頁最上方的 **Open in Colab** 徽章開啟 [`notebooks/colab_ai_node.ipynb`](notebooks/colab_ai_node.ipynb)。

### 步驟 2：切換執行階段至 L4 GPU
在 Colab 選單點選 **「執行階段」→「變更執行階段類型」→ 硬體加速器選 `L4 GPU`**，接著執行 Cell 1 確認 `nvidia-smi` 顯示 L4（約 22.5 GB VRAM）。

### 步驟 3：填寫表單並啟動節點
在 Cell 2 的 Colab Form 選擇：
- `PROFILE`：預設 `default`（雙模組 Auto-Swap），也可選 `llm-only` 或 `comfyui-only`
- `AUTH_USER`：Basic Auth 帳號，預設 `admin`
- `AUTH_PASSWORD`：留空將自動以 `secrets.token_urlsafe(24)` 產生隨機安全密碼
- `HF_TOKEN`：選填（預設的 Qwen3.5-27B GGUF 與 `Comfy-Org/flux1-dev` FP8 皆為公開模型，無需 token；若在 Profile 覆寫 gated 模型再填寫）

啟動成功後，終端輸出會印出：
- **Public Tunnel URL**：`https://<random>.trycloudflare.com`
- **控制面板**：`https://<random>.trycloudflare.com/admin`
- **OpenAI Base URL**：`https://<random>.trycloudflare.com/v1`
- **登入帳號** 與 **密碼 / API Key**

---

## 一鍵驗證：簡單問答 ＋ 簡單指令產圖

Colab 節點啟動後，可在本機一行指令完成「LLM 問答 → 自動切換 VRAM → ComfyUI 產圖」端對端實測：

```bash
uv run python scripts/smoke_test.py \
  --url https://<your-tunnel>.trycloudflare.com \
  --password <your-generated-password>
```

執行後會依序完成：
1. 呼叫 `GET /health` 確認通道連通。
2. 呼叫 `POST /v1/chat/completions` 發送一題繁體中文簡單問答並印出回覆。
3. 呼叫 `POST /v1/images/generations` 自動卸載 LLM 並切換至 ComfyUI，透過 `workflows/flux_dev_fp8_api.json` 產出圖片並儲存為 `test_output.png`。

也支援自訂問題、提示詞與尺寸：

```bash
uv run python scripts/smoke_test.py \
  --url https://<your-tunnel>.trycloudflare.com \
  --password <your-generated-password> \
  --question "用一句話解釋什麼是量子糾纏" \
  --prompt "a minimalist Japanese zen garden in autumn rain, studio photography" \
  --size 1024x1024 \
  --output my_test.png
```

---

## 使用 `/admin` 控制面板與 ComfyUI 完整介面

1. 在瀏覽器開啟 `https://<your-tunnel>.trycloudflare.com/admin`。
2. 瀏覽器會跳出 HTTP Basic Auth 登入框，輸入帳號（預設 `admin`）與啟動時印出的密碼。
3. 控制面板可即時查看 GPU VRAM 使用量、目前啟用模組，並提供一鍵按鈕：
   - **切換至 LLM 模式**
   - **切換至 ComfyUI 模式**
   - **卸載釋放 VRAM**（切換至 `none`）
4. 切換至 ComfyUI 模式後，點選 **開啟 ComfyUI 介面**（或直接瀏覽根路徑 `/`），即可使用完整的 ComfyUI WebUI（含 ComfyUI-Manager 與預載的 `flux_dev_fp8_basic.json` 工作流）。
5. 當 ComfyUI 未啟用時，開啟 `/` 會自動導向 `/admin`，避免誤開分頁意外中斷正在推論的 LLM。

---

## 本機 Windows Docker 接入 Open WebUI（永久保存對話與記憶）

1. 在本機專案根目錄啟動 Open WebUI（對話紀錄與記憶會持久化於 Docker Named Volume `colab-ai-open-webui-data`）：
   ```powershell
   docker compose -f local/docker-compose.yml up -d
   ```
2. 瀏覽器開啟 `http://localhost:3000` 建立本機管理者帳號。
3. 前往 **管理員設定（Admin Settings）→ 連線（Connections）→ OpenAI API**：
   - **URL**：填入 Colab 印出的 `https://<your-tunnel>.trycloudflare.com/v1`
   - **API Key**：填入 Colab 印出的密碼（`NODE_API_KEY`）
4. 若希望同時在 Open WebUI 使用生圖功能，可於 **影像（Images）** 設定引擎為 OpenAI，同樣指向上述 `/v1` 與 API Key（會呼叫 `POST /v1/images/generations` 並自動切換至 ComfyUI）。
5. 下次重啟 Colab 取得新的 Quick Tunnel 網址時，只需在 Open WebUI 更新 URL 與 API Key，既有歷史對話與記憶完全保留在本機。

---

## 選配：Windows `google-colab-cli` 啟停腳本

若本機有安裝 [`google-colab-cli`](https://pypi.org/project/google-colab-cli/)，可使用 PowerShell 腳本操作：

```powershell
# 啟動 Colab L4 節點
.\scripts\colab_up.ps1 -Profile default

# 使用完畢務必關機，避免持續消耗 Colab Compute Units
.\scripts\colab_down.ps1
```

---

## Profile 設定與模組擴充

設定檔位於 `profiles/`：
- [`profiles/default.yaml`](profiles/default.yaml)：雙模組 Auto-Swap（LLM + ComfyUI）
- [`profiles/llm-only.yaml`](profiles/llm-only.yaml)：僅啟用 `llama-server`
- [`profiles/comfyui-only.yaml`](profiles/comfyui-only.yaml)：僅啟用 ComfyUI

未來擴充 TTS、STT、Video 等重型 GPU 模組時，只需繼承 [`colab_node/modules/base.py`](colab_node/modules/base.py) 的 `BaseModule` 並實作 `install()`、`start()`、`stop()`、`is_healthy()`，註冊進 `VRAMManager` 即可納入單卡互斥排程。

---

## 本機開發與自動化測試

本專案使用 `uv` 管理依賴與測試：

```bash
uv run pytest
```

測試涵蓋：
- `tests/test_auth.py`：Bearer Token、HTTP Basic Auth、401 攔截與 `/health` 免驗證
- `tests/test_vram_manager.py`：互斥切換順序、卸載、`asyncio.Lock` 併發保護與無 GPU 降級
- `tests/test_gateway.py`：控制面板、`/v1/*` 自動切換與 SSE 串流代理、`/v1/images/generations` 生圖流程、ComfyUI 根路徑轉導／代理與 WebSocket `/ws` 認證
- `tests/test_notebook_and_profiles.py`：Profile YAML、ComfyUI UI/API Workflow JSON、Colab Notebook 結構驗證與全 Repo 密鑰掃描

---

## 安全提醒

- **切勿將任何真實 API Key、密碼或 `HF_TOKEN` 寫入本 Public Repository**（`local/.env` 已被 `.gitignore` 排除）。
- Cloudflare Quick Tunnel 網址雖為隨機產生，仍屬於公網位址；本 Gateway 對除 `/health` 外的所有 HTTP 與 WebSocket 路由強制啟用 `secrets.compare_digest` 驗證，請勿關閉認證機制。
- 若使用免費或 Pro Colab 運算單元，使用完畢請務必於 Colab 點選 **「中斷連線並刪除執行階段」**（或執行 `.\scripts\colab_down.ps1`）避免持續計費。

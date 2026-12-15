# colab-ai-node

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Reikin/colab-ai-node/blob/main/notebooks/colab_ai_node.ipynb)

模組化 **Google Colab L4 AI 節點**：單卡整合 **Qwen3-30B-A3B MoE（支援 `llama-server` 與獨立虛擬環境 `vLLM` 雙軌）** 與 **ComfyUI 完整介面（FLUX.1 Dev FP8 + ComfyUI-Manager）**，透過統一 **FastAPI Gateway** 進行 **VRAM 互斥／Sleep Mode 熱切換**，支援 **本機 `colab ssh` Port Forwarding（推薦，零公網暴露、固定 `localhost:8000`）** 與 **Cloudflare Quick Tunnel（備援）** 兩種安全連線模式，並搭配本機 Windows Docker **Open WebUI** 持久化對話紀錄與長期記憶。

---

## 系統架構

Google Colab L4 單卡可用 VRAM 約 **22.5 GB**，無法同時常駐 27B GGUF 模型（約 16.6 GB + KV Cache）與 FLUX.1 Dev FP8 模型。本專案透過 `VRAMManager`（`asyncio.Lock` 互斥鎖）保證**同一時間最多僅有一個重型 GPU 模組運行**，切換時會先優雅停止舊程序（`SIGTERM` → 逾時後 `SIGKILL`）釋放顯存，再啟動新模組並等待健康檢查就緒。

```text
+-----------------------------------+   模式 A（推薦）：SSH Local Port Forwarding (-L 8000:127.0.0.1:8000)
|  本機 Windows                     |   模式 B（備援）：Cloudflare Quick Tunnel (HTTPS / WSS)
|  - Open WebUI (Docker :3000)      | ---------------------------------------------+
|  - 瀏覽器 (/admin & ComfyUI /)    |   Authorization: Bearer <NODE_API_KEY>       |
|  - scripts/smoke_test.py          |   或 HTTP Basic Auth (admin / <NODE_API_KEY>)|
+-----------------------------------+                                              v
                                            +----------------------------------------------+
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
                              | Q4_K_M + Q8_0 KV Cache    |         | 動態 VRAM 管理            |
                              +---------------------------+         +---------------------------+
```

---

## 快速開始

### 本機自動喚醒 Proxy（搭配 OpenCode / Orca Bot / Open WebUI，Scale-to-Zero 最推薦）
> **優勢**：本機常駐輕量代理固定監聽 `http://127.0.0.1:8000`（SSH 內部轉發走 `127.0.0.1:18000`，埠號零衝突）。Colab 關機時 OpenCode / Open WebUI 查詢 `/v1/models` 仍回合法模型清單，發送對話會在 **0.1 秒內立刻回覆開機進度**並於背景自動執行 `colab new`、部署 Gateway 與建立 SSH 通道；閒置達設定時間（預設 20 分鐘）自動 `colab stop` 關機省點數。

#### 一鍵啟動本機自動喚醒 Proxy
```powershell
# 背景常駐啟動（日誌寫入 $env:TEMP\colab-local-proxy.log）
.\scripts\proxy_up.ps1 -Background

# 自訂埠號、Profile、GPU 與閒置自動關機分鐘數
.\scripts\proxy_up.ps1 -Port 8000 -Profile default -Gpu L4 -IdleMinutes 20 -Background
```

#### 接入 OpenCode（Orca Bot）／ Open WebUI ／ ComfyUI
- **OpenAI Base URL（本機 OpenCode / SDK）**：`http://127.0.0.1:8000/v1`（API Key 可填任意字串，代理由記憶體自動注入遠端 `NODE_API_KEY`；本機代理預設僅綁定 `127.0.0.1`，請勿在未加防護下直接改綁 `0.0.0.0` 對區網開放）
- **OpenAI Base URL（Docker Open WebUI）**：`http://host.docker.internal:8000/v1`
- **推薦模型名稱**：填入 Profile 預設模型或簡短別名 `colab-llm`（就緒後會自動映射至遠端實際載入的模型 ID）
- **在介面選擇 LLM（模型選單）**：`/v1/models` 會列出 `colab-llm`（目前啟用中的模型）與每個啟用 LLM 的 Profile 對應的模型 ID：`colab-default`、`colab-llm-only`、`colab-vllm-moe`、`colab-llama-dense27b`。
  - 在 Open WebUI／OpenCode 選擇不同的 `colab-<profile>` 後送出訊息，代理會立即回覆「切換中」，並在背景**先關閉目前的 Colab、再以該 Profile 重新開機**（約 5–8 分鐘）；並發多筆請求只會切換一次，切換期間以最後選擇的模型為準。
  - 切換期間若手動執行 `/proxy/stop` 或 `proxy_down.ps1 -StopColab`，會取消切換、不會再開新機器。
  - 開機中的狀態頁提供「選擇模型」下拉選單；也可呼叫 `POST /proxy/start`，內容為 `{"profile": "vllm-moe"}`。
  - OpenCode 的模型清單來自 `opencode.json` 的 `models` 設定，要在 Orca 的 OpenCode bot 中選到其他模型，需把 `colab-vllm-moe` 等 ID 一併加入該 provider 的 `models`。
- **即時狀態與控制面板**：瀏覽 `http://127.0.0.1:8000/admin`（開機中每 3 秒自動刷新並提供「立即開機／立即關機」按鈕，就緒後自動進入遠端 `/admin` 控制面板）
- **管理 API**：
  - `GET /health`：代理健康檢查與目前 `colab_state`
  - `GET /proxy/status`：查詢喚醒階段、已等待秒數、閒置秒數與進行中請求數
  - `POST /proxy/start`：手動立即觸發背景開機（可帶 `{"profile": "<profile>"}` 指定或切換模型）
  - `POST /proxy/stop`：手動立即關機（停止 SSH 轉發並執行 `colab stop`）
  - 上述兩個控制端點僅接受本機（loopback）來源，且 `Origin` 必須為空或本機位址，其他網站的頁面無法跨站觸發開關機（回 403）

#### 停止本機代理（可選一併關閉 Colab）
```powershell
# 僅停止本機代理
.\scripts\proxy_down.ps1

# 停止本機代理並立即關閉遠端 Colab 實例
.\scripts\proxy_down.ps1 -StopColab
```

---

### 模式 A（手動）：本機 `colab ssh` 啟動 ＋ Port Forwarding
> **優勢**：免開瀏覽器操作 Colab Notebook、**零公網暴露**（`ENABLE_TUNNEL=0` 不啟 `cloudflared`）、本機固定使用 `http://127.0.0.1:8000`（Docker 固定 `http://host.docker.internal:8000/v1`），重啟不用一直換網址。

#### 事前準備（一次性）
1. 安裝並登入 [`google-colab-cli`](https://pypi.org/project/google-colab-cli/)（0.8.1+）：
   ```powershell
   uv tool install google-colab-cli
   colab login
   ```
2. 確認本機已有相容的 SSH 金鑰（預設自動偵測 `~/.ssh/id_ed25519.pub`、`id_ecdsa.pub`；Google Colab SSH 不接受 `ssh-rsa`，若尚未建立請執行 `ssh-keygen -t ed25519`）。

#### 一鍵啟動 L4 節點並建立本機 Port Forwarding
```powershell
.\scripts\colab_up.ps1
```

腳本會自動完成：
1. 檢查 `colab sessions`，若尚無 `ai-node` 則以 `colab new -s ai-node --gpu L4` 建立持久 VM（不使用 `colab run`，避免執行完立即釋放機器）。
2. 於本機產生 24-byte 安全隨機密碼（也可自訂 `-AuthPassword`），透過 `colab ssh` 在遠端拉取最新程式碼並以 `ENABLE_TUNNEL=0` 啟動 FastAPI Gateway。
3. 印出所有本機連線資訊並自動開啟 OpenSSH Local Port Forwarding（`127.0.0.1:8000 -> Colab 127.0.0.1:8000`）：
   - **控制面板**：`http://127.0.0.1:8000/admin`
   - **OpenAI Base URL**：`http://127.0.0.1:8000/v1`
   - **Docker Open WebUI URL**：`http://host.docker.internal:8000/v1`

常用選配參數：
```powershell
# 指定只跑 LLM 模式、自訂本機 Port 與密碼
.\scripts\colab_up.ps1 -Profile llm-only -LocalPort 8000 -AuthPassword "your-strong-password"

# 僅啟動遠端服務，不進入前景 SSH Port Forwarding
.\scripts\colab_up.ps1 -NoPortForward
```

#### 使用完畢關機（防燒 Colab 點數）
按 `Ctrl+C` 只會斷開本機 Port Forwarding，遠端 Colab VM 仍會持續計費。使用完畢請務必執行：
```powershell
# 關閉預設 ai-node session
.\scripts\colab_down.ps1

# 或一次關閉所有執行中的 Colab session
.\scripts\colab_down.ps1 -All
```

---

### 模式 B（備援）：瀏覽器 Open in Colab ＋ Cloudflare Quick Tunnel
若環境不方便安裝 `google-colab-cli` 或需從行動裝置連線，可直接透過瀏覽器啟動：

1. 點擊本頁最上方的 **Open in Colab** 徽章開啟 [`notebooks/colab_ai_node.ipynb`](notebooks/colab_ai_node.ipynb)。
2. 選單點選 **「執行階段」→「變更執行階段類型」→ 硬體加速器選 `L4 GPU`**，執行 Cell 1 確認 `nvidia-smi` 顯示 L4。
3. 在 Cell 2 的 Colab Form 填寫 `PROFILE`、`AUTH_USER`、`AUTH_PASSWORD`（留空自動產生隨機密碼）與選填 `HF_TOKEN`，執行後會即時串流輸出：
   - **Public Tunnel URL**：`https://<random>.trycloudflare.com`
   - **控制面板**：`https://<random>.trycloudflare.com/admin`
   - **OpenAI Base URL**：`https://<random>.trycloudflare.com/v1`
   - **登入帳號** 與 **密碼 / API Key**
4. 可隨時執行 Cell 3 檢視 Gateway、Cloudflared、`llama-server` 與 ComfyUI 的即時日誌（包含模型下載進度）。

---

## 一鍵驗證：簡單問答 ＋ 簡單指令產圖

節點啟動後，開一個新終端機執行一行指令即可完成「LLM 問答 → 自動切換 VRAM → ComfyUI 產圖」端對端實測：

```bash
# 模式 A（SSH Port Forwarding）
uv run python scripts/smoke_test.py \
  --url http://127.0.0.1:8000 \
  --password <your-generated-password>

# 模式 B（Cloudflare Quick Tunnel）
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
  --url http://127.0.0.1:8000 \
  --password <your-generated-password> \
  --question "用一句話解釋什麼是量子糾纏" \
  --prompt "a minimalist Japanese zen garden in autumn rain, studio photography" \
  --size 1024x1024 \
  --output my_test.png
```

---

## 使用 `/admin` 控制面板與 ComfyUI 完整介面

1. 在瀏覽器開啟 `http://127.0.0.1:8000/admin`（模式 B 則開啟 `https://<your-tunnel>.trycloudflare.com/admin`）。
2. 輸入 HTTP Basic Auth 帳號（預設 `admin`）與啟動密碼。
3. 控制面板可即時查看 GPU VRAM 使用量、目前啟用模組，並提供一鍵按鈕：
   - **切換至 LLM 模式**
   - **切換至 ComfyUI 模式**
   - **卸載釋放 VRAM**（切換至 `none`）
4. 切換至 ComfyUI 模式後，點選 **開啟 ComfyUI 介面**（或直接瀏覽根路徑 `/`），即可使用完整的 ComfyUI WebUI（含 ComfyUI-Manager 與預載的 `flux_dev_fp8_basic.json` 工作流）。
5. 當 ComfyUI 未啟用時，開啟 `/` 會自動導向 `/admin`，避免誤開分頁意外中斷正在推論的 LLM。

---

## 本機 Windows Docker 接入 Open WebUI（永久保存對話與記憶）

[`local/docker-compose.yml`](local/docker-compose.yml) 已預先配置 `extra_hosts: ["host.docker.internal:host-gateway"]` 與持久化 Volume `colab-ai-open-webui-data`：

1. 在專案根目錄啟動 Open WebUI：
   ```powershell
   docker compose -f local/docker-compose.yml up -d
   ```
2. 瀏覽器開啟 `http://localhost:3000` 建立本機管理者帳號。
3. 前往 **管理員設定（Admin Settings）→ 連線（Connections）→ OpenAI API**：
   - **URL**：
     - 模式 A（SSH Port Forwarding 推薦）：固定填入 `http://host.docker.internal:8000/v1`
     - 模式 B（Cloudflare Quick Tunnel）：填入 `https://<your-tunnel>.trycloudflare.com/v1`
   - **API Key**：填入啟動時設定或產生的密碼（`NODE_API_KEY`）
4. 若希望同時在 Open WebUI 使用生圖功能，可於 **影像（Images）** 設定引擎為 OpenAI，同樣指向上述 `/v1` 與 API Key（會呼叫 `POST /v1/images/generations` 並自動切換至 ComfyUI）。
5. 歷史對話與長期記憶全部保存於本機 Docker Volume；搭配模式 A 與自訂 `-AuthPassword`，每次重啟 Colab 幾乎無須修改 Open WebUI 設定即可無縫續聊。

---

## Profile 設定與模組擴充

設定檔位於 `profiles/`：
- [`profiles/default.yaml`](profiles/default.yaml)：雙模組 Auto-Swap（`llama-server` 搭配 `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated-i1-GGUF:Q4_K_M` + ComfyUI）
- [`profiles/llm-only.yaml`](profiles/llm-only.yaml)：僅啟用 `llama-server`（Qwen3-30B-A3B MoE）
- [`profiles/vllm-moe.yaml`](profiles/vllm-moe.yaml)：高吞吐雙模組熱切換（獨立 venv `vLLM` + `Qwen3-30B-A3B-Instruct-2507-AWQ-4bit` + FP8 KV Cache + Sleep Mode + N-gram Speculative + ComfyUI）
- [`profiles/llama-dense27b.yaml`](profiles/llama-dense27b.yaml)：回退版 Dense 27B（`llama-server` 搭配 `Huihui-Qwen3.5-27B-abliterated-i1-GGUF:Q4_K_M` + ComfyUI）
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
- `tests/test_vram_manager.py`：互斥切換順序、卸載、`asyncio.Lock` 併發保護、無 GPU 降級與 `llama.cpp` Release / `cudart` 篩選
- `tests/test_gateway.py`：控制面板、`/v1/*` 自動切換與 SSE 串流代理、`/v1/images/generations` 生圖流程、ComfyUI 根路徑轉導／代理與 WebSocket `/ws` 認證
- `tests/test_local_proxy.py`：本機 Scale-to-Zero 自動喚醒代理狀態機（含 HTTP 404 重建）、單飛鎖、A 模式非串流與 SSE 秒回、模型別名映射、閒置自動關機 Watchdog 與上游斷線自癒
- `tests/test_local_proxy_models.py`：模型選單（Profile 目錄探索、`/v1/models` 列出所有模型、閒置時直接以指定 Profile 開機、運行中單次切換、最後選擇優先、手動停機取消切換）
- `tests/test_notebook_and_profiles.py`：Profile YAML、ComfyUI UI/API Workflow JSON、Colab Notebook、SSH 與本機 Proxy 啟動腳本、Docker Compose 與全 Repo 密鑰及 LF 換行掃描

---

## 安全提醒

- **切勿將任何真實 API Key、密碼或 `HF_TOKEN` 寫入本 Public Repository**（`local/.env` 已被 `.gitignore` 排除）。
- 模式 A 透過 SSH Local Port Forwarding 僅監聽本機 `127.0.0.1`，完全不對公網暴露；模式 B 使用 Cloudflare Quick Tunnel 時，Gateway 仍對除 `/health` 外的所有 HTTP 與 WebSocket 路由強制啟用 `secrets.compare_digest` 驗證，請勿關閉認證機制。
- 使用完畢請務必執行 `.\scripts\colab_down.ps1`（或於 Colab 網頁點選 **「中斷連線並刪除執行階段」**）避免持續消耗運算單元。

"""Self-refreshing Traditional Chinese wake-up status page."""

# 1. Standard Library
import html

# 3. Local Application / Library
from colab_node.local_proxy.config import LocalProxyConfig


def render_wakeup_status_html(config: LocalProxyConfig) -> str:
    """Render auto-refreshing Traditional Chinese status page when Colab is not ready."""
    safe_session = html.escape(config.session_name)
    safe_gpu = html.escape(config.gpu)
    safe_profile = html.escape(config.profile)
    safe_model = html.escape(config.default_model_id)
    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Colab AI Node 本機自動喚醒代理</title>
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
      line-height: 1.6;
    }}
    .wrap {{ max-width: 760px; margin: 0 auto; padding: 32px 16px; }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 22px;
      margin-bottom: 16px;
    }}
    h1 {{ margin: 0 0 6px; font-size: 1.45rem; }}
    .sub {{ color: var(--muted); font-size: 0.92rem; }}
    .badge {{
      display: inline-block;
      padding: 4px 12px;
      border-radius: 999px;
      font-size: 0.85rem;
      font-weight: 600;
      background: #0ea5e933;
      color: var(--accent);
      border: 1px solid #38bdf855;
      margin-top: 10px;
    }}
    .kv {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      padding: 8px 0;
      border-bottom: 1px solid #33415566;
      font-size: 0.94rem;
    }}
    .kv:last-child {{ border-bottom: none; }}
    .btn-row {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }}
    button {{
      border: 1px solid var(--border);
      background: #0f172a;
      color: var(--text);
      padding: 10px 16px;
      border-radius: 8px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
    }}
    button.primary {{ background: #0369a1; border-color: var(--accent); }}
    button.danger {{ background: #7f1d1d; border-color: var(--danger); }}
    .error-box {{
      margin-top: 12px;
      padding: 10px 12px;
      border-radius: 8px;
      background: #7f1d1d;
      border: 1px solid var(--danger);
      font-size: 0.9rem;
      display: none;
    }}
    .error-box.show {{ display: block; }}
    code {{
      background: #0f172a;
      padding: 2px 6px;
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-size: 0.86rem;
      word-break: break-all;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="card">
      <h1>Colab AI Node 本機自動喚醒代理（Scale-to-Zero）</h1>
      <div class="sub">固定本機端點：<code>http://127.0.0.1:{config.port}</code>（每 3 秒自動更新，就緒後將自動進入 /admin）</div>
      <div id="state-badge" class="badge">讀取狀態中...</div>
      <p id="stage-message" style="margin: 14px 0 6px;">正在查詢代理狀態...</p>
      <div id="error-box" class="error-box"></div>
      <div class="btn-row">
        <button class="primary" onclick="triggerStart()">立即開機</button>
        <button class="danger" onclick="triggerStop()">立即關機</button>
        <button onclick="refreshStatus()">立即重新整理</button>
      </div>
      <div class="btn-row">
        <label for="profile-select">選擇模型：</label>
        <select id="profile-select"></select>
        <button class="primary" onclick="triggerSwitch()">以此模型開機／切換</button>
      </div>
    </section>

    <section class="card">
      <div class="kv"><span>Session / GPU</span><strong>{safe_session} / {safe_gpu}</strong></div>
      <div class="kv"><span>Profile</span><code id="profile">{safe_profile}</code></div>
      <div class="kv"><span>預設模型</span><code id="model-id">{safe_model}</code></div>
      <div class="kv"><span>啟動已耗時</span><span id="startup-elapsed">-</span></div>
      <div class="kv"><span>閒置自動關機設定</span><span id="idle-info">-</span></div>
      <div class="kv"><span>進行中請求數</span><span id="active-requests">0</span></div>
    </section>
  </div>

  <script>
    async function refreshStatus() {{
      try {{
        const res = await fetch("/proxy/status");
        if (!res.ok) return;
        const data = await res.json();
        document.getElementById("state-badge").textContent =
          (data.state_label || data.state) + " (" + data.state + ")";
        document.getElementById("stage-message").textContent = data.stage_message || "";
        document.getElementById("model-id").textContent = data.model_id || "-";
        document.getElementById("profile").textContent =
          data.switching && data.pending_profile
            ? data.profile + " → " + data.pending_profile + "（切換中）"
            : (data.profile || "-");
        renderProfileOptions(data.available_profiles || [], data.pending_profile || data.profile);
        document.getElementById("active-requests").textContent = String(data.active_requests ?? 0);
        document.getElementById("startup-elapsed").textContent =
          data.startup_elapsed_seconds != null ? Math.round(data.startup_elapsed_seconds) + " 秒" : "-";
        document.getElementById("idle-info").textContent =
          "逾時 " + Math.round((data.idle_timeout_seconds || 1200) / 60) + " 分鐘自動關機";

        const errBox = document.getElementById("error-box");
        if (data.last_error) {{
          errBox.textContent = "上次錯誤：" + data.last_error;
          errBox.className = "error-box show";
        }} else {{
          errBox.className = "error-box";
        }}

        if (data.state === "ready") {{
          if (window.location.pathname === "/admin") {{
            window.location.reload();
          }} else {{
            window.location.href = "/admin";
          }}
        }}
      }} catch (err) {{
        document.getElementById("stage-message").textContent = "查詢狀態失敗：" + err;
      }}
    }}

    let profileOptionsKey = "";
    function renderProfileOptions(profiles, selected) {{
      const select = document.getElementById("profile-select");
      const key = profiles.map((p) => p.profile).join("|") + "#" + selected;
      if (key === profileOptionsKey) return;
      profileOptionsKey = key;
      select.replaceChildren();
      for (const p of profiles) {{
        const option = document.createElement("option");
        option.value = p.profile;
        option.textContent = p.model_id + "（" + p.hf_repo + "）";
        option.selected = p.profile === selected;
        select.appendChild(option);
      }}
    }}

    async function triggerSwitch() {{
      const profile = document.getElementById("profile-select").value;
      if (!profile) return;
      const res = await fetch("/proxy/start", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ profile }}),
      }});
      if (!res.ok) {{
        let detail = "HTTP " + res.status;
        try {{ detail = (await res.json()).detail || detail; }} catch (e) {{}}
        const errBox = document.getElementById("error-box");
        errBox.textContent = "切換模型失敗：" + detail;
        errBox.className = "error-box show";
        return;
      }}
      await refreshStatus();
    }}

    async function triggerStart() {{
      await fetch("/proxy/start", {{ method: "POST" }});
      await refreshStatus();
    }}

    async function triggerStop() {{
      await fetch("/proxy/stop", {{ method: "POST" }});
      await refreshStatus();
    }}

    refreshStatus();
    setInterval(refreshStatus, 3000);
  </script>
</body>
</html>
"""

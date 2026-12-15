<#
.SYNOPSIS
    啟動本機 Scale-to-Zero 自動喚醒代理（colab_node.local_proxy）。
.DESCRIPTION
    固定監聽於 http://127.0.0.1:<Port>（預設 8000），供 OpenCode、Open WebUI 與 ComfyUI 永久接入。
    Colab 關機時 0.1 秒內回覆開機進度並於背景自動執行 colab new + Gateway 部署 + SSH Local Port Forwarding（18000 -> 8000），
    閒置達指定分鐘數自動執行 colab stop 省點數。
#>
[CmdletBinding()]
param(
    [string]$ListenHost = "127.0.0.1",

    [int]$Port = 8000,

    [int]$UpstreamPort = 18000,

    [string]$SessionName = "ai-node",

    [ValidateSet("default", "llm-only", "comfyui-only", "vllm-moe", "llama-dense27b")]
    [string]$Profile = "default",

    [string]$Gpu = "L4",

    [ValidateRange(1, 1440)]
    [int]$IdleMinutes = 20,

    [string]$IdentityFile = "",

    [string]$HfToken = "",

    [switch]$Background
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pidFile = Join-Path $env:TEMP "colab-local-proxy.pid"
$logFile = Join-Path $env:TEMP "colab-local-proxy.log"
$errLogFile = Join-Path $env:TEMP "colab-local-proxy.err.log"

$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $uvCmd -and -not $pythonCmd) {
    Write-Error "找不到 'uv' 或 'python' 指令，請先安裝 uv 或 Python 3.10+。"
    exit 1
}

if (-not (Get-Command colab -ErrorAction SilentlyContinue)) {
    Write-Warning "尚未在 PATH 偵測到 'colab'（google-colab-cli），啟動代理後需安裝並完成 colab login 才能自動喚醒 Colab。"
}
if (-not (Get-Command ssh -ErrorAction SilentlyContinue)) {
    Write-Warning "尚未在 PATH 偵測到 'ssh'（OpenSSH Client），無法建立 SSH Local Port Forwarding。"
}

if ($Port -eq $UpstreamPort) {
    Write-Error "本機監聽埠 (-Port $Port) 不可與 SSH 內部上游埠 (-UpstreamPort $UpstreamPort) 相同。"
    exit 1
}

if ($SessionName -notmatch '^[A-Za-z0-9._-]+$') {
    Write-Error "無效的 SessionName '$SessionName'，僅允許英數字與 . _ - 字元。"
    exit 1
}

$probeHost = if ($ListenHost -in @("0.0.0.0", "::", "*")) { "127.0.0.1" } else { $ListenHost }
$healthUrl = "http://${probeHost}:${Port}/health"

function Test-ProxyPidRunning {
    param([int]$TargetPid)
    $proc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
    if (-not $proc) {
        return $false
    }
    try {
        $cim = Get-CimInstance Win32_Process -Filter "ProcessId = $TargetPid" -ErrorAction SilentlyContinue
        if ($cim -and $cim.CommandLine) {
            return ($cim.CommandLine -match "colab_node\.local_proxy")
        }
    } catch {
        # WMI 受限時以程序存在為準
    }
    return $true
}

if ($Background) {
    if (Test-Path -Path $pidFile) {
        $existingPidText = (Get-Content -Path $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        $existingPid = 0
        if ($existingPidText -and [int]::TryParse($existingPidText.Trim(), [ref]$existingPid)) {
            if (Test-ProxyPidRunning -TargetPid $existingPid) {
                Write-Host "==> 本機代理已在背景執行中（PID: $existingPid）。如需重啟請先執行 .\scripts\proxy_down.ps1。" -ForegroundColor Yellow
                exit 0
            }
        }
        Remove-Item -Path $pidFile -Force -ErrorAction SilentlyContinue
    }

    # 避免目標埠已被其他代理佔用而產生假陽性健康檢查
    try {
        $existingHealth = Invoke-RestMethod -Uri $healthUrl -Method Get -TimeoutSec 2
        if ($existingHealth.status -eq "ok" -and $existingHealth.proxy -eq $true) {
            Write-Host "==> 偵測到 $healthUrl 已有本機代理在執行中，略過重複啟動。如需重啟請先執行 .\scripts\proxy_down.ps1。" -ForegroundColor Yellow
            exit 0
        }
    } catch {
        # 目標埠未回應，繼續啟動
    }
}

$effectiveHfToken = if (-not [string]::IsNullOrWhiteSpace($HfToken)) { $HfToken } else { $env:HF_TOKEN }

# 保存呼叫端既有環境變數，結束時於 finally 還原避免污染目前 Shell
$envKeys = @(
    "LOCAL_PROXY_HOST",
    "LOCAL_PROXY_PORT",
    "LOCAL_PROXY_UPSTREAM_PORT",
    "LOCAL_PROXY_SESSION_NAME",
    "LOCAL_PROXY_PROFILE",
    "LOCAL_PROXY_GPU",
    "LOCAL_PROXY_IDLE_TIMEOUT_SECONDS",
    "LOCAL_PROXY_SSH_PUBKEY",
    "LOCAL_PROXY_LOG_FILE",
    "HF_TOKEN"
)
$savedEnv = @{}
foreach ($key in $envKeys) {
    $savedEnv[$key] = [Environment]::GetEnvironmentVariable($key, "Process")
}

try {
    $env:LOCAL_PROXY_HOST = $ListenHost
    $env:LOCAL_PROXY_PORT = [string]$Port
    $env:LOCAL_PROXY_UPSTREAM_PORT = [string]$UpstreamPort
    $env:LOCAL_PROXY_SESSION_NAME = $SessionName
    $env:LOCAL_PROXY_PROFILE = $Profile
    $env:LOCAL_PROXY_GPU = $Gpu
    $env:LOCAL_PROXY_IDLE_TIMEOUT_SECONDS = [string]($IdleMinutes * 60)
    if (-not [string]::IsNullOrWhiteSpace($IdentityFile)) {
        $env:LOCAL_PROXY_SSH_PUBKEY = $IdentityFile
    } else {
        Remove-Item Env:LOCAL_PROXY_SSH_PUBKEY -ErrorAction SilentlyContinue
    }
    if (-not [string]::IsNullOrWhiteSpace($effectiveHfToken)) {
        $env:HF_TOKEN = $effectiveHfToken
    }
    if ($Background) {
        $env:LOCAL_PROXY_LOG_FILE = $logFile
    } else {
        Remove-Item Env:LOCAL_PROXY_LOG_FILE -ErrorAction SilentlyContinue
    }

    if ($Background) {
        if (-not (Test-Path -Path $logFile)) {
            New-Item -ItemType File -Path $logFile -Force | Out-Null
        }

        if ($uvCmd) {
            $exePath = $uvCmd.Source
            $argList = @("run", "python", "-m", "colab_node.local_proxy")
        } else {
            $exePath = $pythonCmd.Source
            $argList = @("-m", "colab_node.local_proxy")
        }

        $proc = Start-Process `
            -FilePath $exePath `
            -ArgumentList $argList `
            -WorkingDirectory $repoRoot `
            -WindowStyle Hidden `
            -RedirectStandardError $errLogFile `
            -PassThru

        Set-Content -Path $pidFile -Value $proc.Id -Encoding ascii

        $ready = $false
        for ($i = 0; $i -lt 30; $i++) {
            Start-Sleep -Milliseconds 500
            if ($proc.HasExited) {
                break
            }
            try {
                $resp = Invoke-RestMethod -Uri $healthUrl -Method Get -TimeoutSec 2
                if ($resp.status -eq "ok" -and $resp.proxy -eq $true) {
                    $ready = $true
                    break
                }
            } catch {
                # 等待服務啟動就緒
            }
        }

        if (-not $ready) {
            if (-not $proc.HasExited) {
                Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            }
            Remove-Item -Path $pidFile -Force -ErrorAction SilentlyContinue
            Write-Error "背景啟動本機代理逾時或程序提前結束，請檢查日誌：$logFile 與 $errLogFile"
            exit 1
        }

        Write-Host ""
        Write-Host "========================================================================" -ForegroundColor Green
        Write-Host "  Colab AI Node 本機自動喚醒代理已於背景啟動（Scale-to-Zero）" -ForegroundColor Green
        Write-Host "========================================================================" -ForegroundColor Green
        Write-Host "  本機監聽位址         : http://${ListenHost}:${Port}（探測：http://${probeHost}:${Port}）"
        Write-Host "  OpenAI Base URL      : http://${probeHost}:${Port}/v1"
        Write-Host "  狀態／控制面板       : http://${probeHost}:${Port}/admin"
        Write-Host "  SSH 內部上游埠       : 127.0.0.1:${UpstreamPort}"
        Write-Host "  Colab 設定           : Session=$SessionName / GPU=$Gpu / Profile=$Profile"
        Write-Host "  閒置自動關機         : $IdleMinutes 分鐘"
        Write-Host "  背景程序 PID         : $($proc.Id)"
        Write-Host "  執行日誌檔案         : $logFile"
        Write-Host "  停止代理指令         : .\scripts\proxy_down.ps1 -StopColab"
        Write-Host "========================================================================" -ForegroundColor Green
        exit 0
    }

    Write-Host "==> 正在前景啟動本機自動喚醒代理（http://${ListenHost}:${Port} -> 內部埠 ${UpstreamPort}）..." -ForegroundColor Cyan
    Write-Host "    Session=$SessionName / GPU=$Gpu / Profile=$Profile / 閒置自動關機=${IdleMinutes} 分鐘" -ForegroundColor Cyan
    Write-Host "    按 Ctrl+C 停止本機代理（如需一併關閉 Colab 請執行 .\scripts\proxy_down.ps1 -StopColab）。" -ForegroundColor Yellow

    Push-Location $repoRoot
    try {
        if ($uvCmd) {
            & uv run python -m colab_node.local_proxy
        } else {
            & python -m colab_node.local_proxy
        }
        exit $LASTEXITCODE
    } finally {
        Pop-Location
    }
} finally {
    foreach ($key in $envKeys) {
        [Environment]::SetEnvironmentVariable($key, $savedEnv[$key], "Process")
    }
}

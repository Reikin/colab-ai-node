<#
.SYNOPSIS
    透過原生 google-colab-cli（colab new + colab ssh）與 OpenSSH Local Port Forwarding 啟動 Colab L4 AI 節點。
.DESCRIPTION
    完全不暴露公網：在遠端 Colab VM 以 ENABLE_TUNNEL=0 啟動 FastAPI Gateway（127.0.0.1:8000），
    再透過 OpenSSH Local Port Forwarding 映射至本機 http://127.0.0.1:<LocalPort>。
#>
[CmdletBinding()]
param(
    [string]$SessionName = "ai-node",

    [ValidateSet("default", "llm-only", "comfyui-only", "vllm-moe", "llama-dense27b")]
    [string]$Profile = "default",

    [string]$Gpu = "L4",

    [int]$LocalPort = 8000,

    [string]$AuthUser = "admin",

    [string]$AuthPassword = "",

    [string]$IdentityFile = "",

    [string]$HfToken = "",

    [switch]$NoPortForward
)

$ErrorActionPreference = "Stop"

function New-UrlSafeToken {
    param([int]$NumBytes = 24)
    $bytes = New-Object byte[] $NumBytes
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $rng.GetBytes($bytes)
    } finally {
        $rng.Dispose()
    }
    return [Convert]::ToBase64String($bytes).TrimEnd("=").Replace("+", "-").Replace("/", "_")
}

function ConvertTo-BashSingleQuoted {
    param([string]$Value)
    $escaped = $Value.Replace("'", "'""'""'")
    return "'$escaped'"
}

function Resolve-SshPublicKey {
    param([string]$RequestedPath)
    if (-not [string]::IsNullOrWhiteSpace($RequestedPath)) {
        if (-not (Test-Path -Path $RequestedPath)) {
            throw "找不到指定的 SSH 公鑰檔案：$RequestedPath"
        }
        return (Resolve-Path -Path $RequestedPath).Path
    }

    $sshDir = Join-Path -Path $HOME -ChildPath ".ssh"
    $candidates = @("id_ed25519.pub", "id_ecdsa.pub")
    foreach ($name in $candidates) {
        $fullPath = Join-Path -Path $sshDir -ChildPath $name
        if (Test-Path -Path $fullPath) {
            return (Resolve-Path -Path $fullPath).Path
        }
    }

    throw @"
在 $sshDir 找不到相容的 SSH 公鑰（Google Colab SSH 僅接受 ed25519 或 ecdsa，不接受 ssh-rsa）。
請先執行以下指令建立一組 ed25519 金鑰，或透過 -IdentityFile 指定公鑰路徑：
  ssh-keygen -t ed25519
"@
}

# 1. 檢查必要 CLI 工具
if (-not (Get-Command colab -ErrorAction SilentlyContinue)) {
    Write-Error @"
找不到 'colab' 指令（google-colab-cli 尚未安裝）。
請先執行下列其中一種方式安裝並登入：
  1. uv tool install google-colab-cli
  2. pip install google-colab-cli
接著執行 colab login 完成 Google 帳號授權。
"@
    exit 1
}

if (-not (Get-Command ssh -ErrorAction SilentlyContinue)) {
    Write-Error "找不到 'ssh' 指令（OpenSSH Client 尚未安裝或未加入 PATH）。"
    exit 1
}

$resolvedPubKey = Resolve-SshPublicKey -RequestedPath $IdentityFile
$privateKeyPath = if ($resolvedPubKey.EndsWith(".pub")) {
    $resolvedPubKey.Substring(0, $resolvedPubKey.Length - 4)
} else {
    ""
}

# 2. 若未指定密碼，於本機產生 24-byte 加密安全隨機密碼確保前後端一致
$passwordGenerated = $false
if ([string]::IsNullOrWhiteSpace($AuthPassword)) {
    $AuthPassword = New-UrlSafeToken -NumBytes 24
    $passwordGenerated = $true
}

if ([string]::IsNullOrWhiteSpace($HfToken) -and -not [string]::IsNullOrWhiteSpace($env:HF_TOKEN)) {
    $HfToken = $env:HF_TOKEN
}

# 3. 檢查 colab sessions，若尚無指定 session 則以 colab new 建立（不使用 colab run 以免跑完即釋放 VM）
Write-Host "==> [1/3] 檢查 Colab Session '$SessionName'..." -ForegroundColor Cyan
$sessionsOutput = (& colab sessions 2>&1 | Out-String)
$sessionPattern = "(?m)(?:^|[\s\[])" + [regex]::Escape($SessionName) + "(?:[\s\]]|$)"
$sessionExists = ($LASTEXITCODE -eq 0) -and ($sessionsOutput -match $sessionPattern)

if (-not $sessionExists) {
    Write-Host "==> 尚未建立 '$SessionName'，正在執行 colab new -s $SessionName --gpu $Gpu ..." -ForegroundColor Cyan
    & colab new -s $SessionName --gpu $Gpu
    if ($LASTEXITCODE -ne 0) {
        Write-Error "colab new 建立失敗（exit code: $LASTEXITCODE）。請確認已完成 colab login 且額度足夠。"
        exit $LASTEXITCODE
    }
} else {
    Write-Host "    已偵測到執行中的 Session '$SessionName'，將直接連線並啟動／更新節點。" -ForegroundColor Green
}

# 4. 透過 colab ssh 在遠端 clone/pull 並以 ENABLE_TUNNEL=0 啟動 Gateway
Write-Host "==> [2/3] 透過 colab ssh 部署並啟動遠端 Gateway（Profile: $Profile / ENABLE_TUNNEL=0）..." -ForegroundColor Cyan

$hfExportLine = ""
if (-not [string]::IsNullOrWhiteSpace($HfToken)) {
    $hfExportLine = "export HF_TOKEN=$(ConvertTo-BashSingleQuoted $HfToken)"
}

$remoteLines = @(
    "set -euo pipefail",
    "REPO_URL='https://github.com/Reikin/colab-ai-node.git'",
    "REPO_DIR='/content/colab-ai-node'",
    "if [ ! -d `"`$REPO_DIR`" ]; then",
    "  git clone --depth 1 `"`$REPO_URL`" `"`$REPO_DIR`"",
    "else",
    "  git -C `"`$REPO_DIR`" pull --ff-only",
    "fi",
    "export ENABLE_TUNNEL=0",
    "export KEEP_ALIVE=0",
    "export NODE_PROFILE=$(ConvertTo-BashSingleQuoted $Profile)",
    "export NODE_AUTH_USER=$(ConvertTo-BashSingleQuoted $AuthUser)",
    "export NODE_API_KEY=$(ConvertTo-BashSingleQuoted $AuthPassword)"
)
if ($hfExportLine) {
    $remoteLines += $hfExportLine
}
$remoteLines += "bash `"`$REPO_DIR/scripts/bootstrap_colab.sh`""

$remoteScript = ($remoteLines -join "`n") + "`n"
$encodedScript = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($remoteScript))
$remoteLauncher = "echo $encodedScript | base64 -d | bash"

& colab ssh -s $SessionName -i $resolvedPubKey -- bash -lc $remoteLauncher
if ($LASTEXITCODE -ne 0) {
    Write-Error "遠端啟動 scripts/bootstrap_colab.sh 失敗（exit code: $LASTEXITCODE）。"
    exit $LASTEXITCODE
}

$passwordNote = if ($passwordGenerated) { "（本機自動產生）" } else { "（自訂密碼）" }

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  Colab AI Node 本機連線資訊（SSH Local Port Forwarding 模式）" -ForegroundColor Green
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  Session 名稱         : $SessionName (GPU: $Gpu / Profile: $Profile)"
Write-Host "  控制面板 (/admin)    : http://127.0.0.1:$LocalPort/admin"
Write-Host "  OpenAI Base URL      : http://127.0.0.1:$LocalPort/v1"
Write-Host "  Docker Open WebUI 用 : http://host.docker.internal:$LocalPort/v1"
Write-Host "  登入帳號             : $AuthUser"
Write-Host "  密碼 / API Key       : $AuthPassword $passwordNote"
Write-Host "------------------------------------------------------------------------" -ForegroundColor DarkGray
Write-Host "  一鍵煙霧測試指令：" -ForegroundColor Cyan
Write-Host "    uv run python scripts/smoke_test.py --url http://127.0.0.1:$LocalPort --password $AuthPassword"
Write-Host "========================================================================" -ForegroundColor Green
Write-Host ""

if ($NoPortForward) {
    Write-Host "==> 已指定 -NoPortForward，未啟動前景 SSH 轉發。可手動執行以下命令建立通道：" -ForegroundColor Yellow
    Write-Host "    ssh -N -o StrictHostKeyChecking=no -o UserKnownHostsFile=NUL -o ProxyCommand=`"colab ssh --proxy-mode -s $SessionName -i `"`"$resolvedPubKey`"`"`" -L ${LocalPort}:127.0.0.1:8000 root@colab"
    Write-Host "    使用完畢請執行：.\scripts\colab_down.ps1 -SessionName $SessionName" -ForegroundColor Yellow
    exit 0
}

# 5. 建立 OpenSSH Local Port Forwarding
Write-Host "==> [3/3] 正在啟動本機 SSH Port Forwarding（127.0.0.1:$LocalPort -> Colab 127.0.0.1:8000）..." -ForegroundColor Cyan
Write-Host "    按 Ctrl+C 只會斷開本機轉發，遠端 Colab VM 仍會持續計費。" -ForegroundColor Yellow
Write-Host "    使用完畢請務必執行：.\scripts\colab_down.ps1 -SessionName $SessionName" -ForegroundColor Yellow

$proxyIdentityArg = if ($resolvedPubKey -match '\s') {
    if ($PSVersionTable.PSVersion.Major -lt 7) { '\"' + $resolvedPubKey + '\"' } else { '"' + $resolvedPubKey + '"' }
} else {
    $resolvedPubKey
}
$proxyCommand = "colab ssh --proxy-mode -s $SessionName -i $proxyIdentityArg"

$sshArgs = @(
    "-N",
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=NUL",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3",
    "-o", "ProxyCommand=$proxyCommand",
    "-L", "${LocalPort}:127.0.0.1:8000"
)
if (-not [string]::IsNullOrWhiteSpace($privateKeyPath) -and (Test-Path -Path $privateKeyPath)) {
    $sshArgs += @("-i", $privateKeyPath)
}
$sshArgs += "root@colab"

& ssh @sshArgs

<#
.SYNOPSIS
    停止本機 Scale-to-Zero 自動喚醒代理（colab_node.local_proxy），並清理殘留 SSH 通道；可選一併關閉遠端 Colab 實例。
#>
[CmdletBinding()]
param(
    [string]$ListenHost = "127.0.0.1",

    [int]$Port = 8000,

    [string]$SessionName = "ai-node",

    [switch]$StopColab
)

$ErrorActionPreference = "Stop"

$pidFile = Join-Path $env:TEMP "colab-local-proxy.pid"
$probeHost = if ($ListenHost -in @("0.0.0.0", "::", "*")) { "127.0.0.1" } else { $ListenHost }
$stoppedColabViaProxy = $false

if ($StopColab) {
    $stopUrl = "http://${probeHost}:${Port}/proxy/stop"
    try {
        Write-Host "==> 正在透過本機代理要求關閉遠端 Colab Session '$SessionName'..." -ForegroundColor Yellow
        $stopResult = Invoke-RestMethod -Uri $stopUrl -Method Post -TimeoutSec 60
        if ($stopResult.stopped -eq $true) {
            $stoppedColabViaProxy = $true
            Write-Host "    已透過代理完成 Colab 關機。" -ForegroundColor Green
        } else {
            Write-Host "    代理回報 Colab 關機失敗（$($stopResult.last_error)），改以 colab CLI 直接停機。" -ForegroundColor Yellow
        }
    } catch {
        Write-Host "    無法連線至本機代理（可能未啟動），改以 colab CLI 直接停機。" -ForegroundColor Yellow
    }
}

$killedIds = New-Object System.Collections.Generic.HashSet[int]
$proxyParentIds = New-Object System.Collections.Generic.HashSet[int]

function Stop-TargetProcess {
    param([int]$TargetPid)
    if ($TargetPid -eq $PID -or $killedIds.Contains($TargetPid)) {
        return
    }
    $proc = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
    if ($proc) {
        Stop-Process -Id $TargetPid -Force -ErrorAction SilentlyContinue
        $null = $killedIds.Add($TargetPid)
    }
}

$pidFromFile = 0
if (Test-Path -Path $pidFile) {
    $pidText = (Get-Content -Path $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    $parsedPid = 0
    if ($pidText -and [int]::TryParse($pidText.Trim(), [ref]$parsedPid)) {
        $pidFromFile = $parsedPid
    }
    Remove-Item -Path $pidFile -Force -ErrorAction SilentlyContinue
}

# 掃描並清理代理程序、其子程序，以及殘留的 SSH Port Forwarding 通道（避免孤兒 ssh.exe 佔住 18000 埠，同時防止 PID 重用誤殺）
try {
    $allProcs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue
    foreach ($item in $allProcs) {
        $cmdLine = [string]$item.CommandLine
        $procId = [int]$item.ProcessId
        if ($cmdLine -match "colab_node\.local_proxy") {
            $null = $proxyParentIds.Add($procId)
        } elseif ($pidFromFile -gt 0 -and $procId -eq $pidFromFile -and [string]::IsNullOrWhiteSpace($cmdLine)) {
            # 若僅權限限制導致 CommandLine 不可讀時才保守比對程序名稱
            $procObj = Get-Process -Id $procId -ErrorAction SilentlyContinue
            if ($procObj -and ($procObj.ProcessName -in @("python", "python3", "uv"))) {
                $null = $proxyParentIds.Add($procId)
            }
        }
    }

    # 先清理隸屬於代理程序的子行程（例如 uv -> python -> ssh.exe -> colab ssh --proxy-mode）
    $expanded = $true
    while ($expanded) {
        $expanded = $false
        foreach ($item in $allProcs) {
            $procId = [int]$item.ProcessId
            $parentId = [int]$item.ParentProcessId
            if ($proxyParentIds.Contains($parentId) -and -not $proxyParentIds.Contains($procId)) {
                $null = $proxyParentIds.Add($procId)
                $expanded = $true
            }
        }
    }

    $escapedSession = [regex]::Escape($SessionName)
    foreach ($item in $allProcs) {
        $procId = [int]$item.ProcessId
        $cmdLine = [string]$item.CommandLine
        if ($proxyParentIds.Contains($procId)) {
            Stop-TargetProcess -TargetPid $procId
        } elseif ($cmdLine -match "colab\s+ssh\s+--proxy-mode" -and $cmdLine -match "(?:^|\s)-s\s+$escapedSession(?:\s|$)") {
            Stop-TargetProcess -TargetPid $procId
        }
    }
} catch {
    Write-Warning "無法查詢 Win32_Process（略過以 PID 檔案強制終止以避免 PID 重用誤殺），請手動確認本機代理已停止。"
}

if ($killedIds.Count -gt 0) {
    Write-Host "==> 已停止本機自動喚醒代理與相關子程序（PID: $($killedIds -join ', ')）。" -ForegroundColor Green
} else {
    Write-Host "==> 未偵測到執行中的本機自動喚醒代理程序。" -ForegroundColor Yellow
}

if ($StopColab -and -not $stoppedColabViaProxy) {
    $colabCmd = Get-Command colab -ErrorAction SilentlyContinue
    if (-not $colabCmd) {
        Write-Warning "找不到 'colab' 指令，無法直接關閉遠端 Colab Session '$SessionName'，請手動確認。"
    } else {
        Write-Host "==> 正在執行 colab stop -s $SessionName 關閉 Colab 執行階段..." -ForegroundColor Yellow
        & colab stop -s $SessionName
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "colab stop 回傳非零狀態（exit code: $LASTEXITCODE），可能該 Session 本來就已關機。"
        } else {
            Write-Host "==> 已送出 Colab 關機指令。" -ForegroundColor Green
        }
    }
}

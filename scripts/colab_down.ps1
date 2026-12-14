<#
.SYNOPSIS
    透過原生 google-colab-cli 關閉 Colab 執行階段，避免持續消耗運算單元。
#>
[CmdletBinding()]
param(
    [string]$SessionName = "ai-node",

    [switch]$All
)

$ErrorActionPreference = "Stop"

$colabCmd = Get-Command colab -ErrorAction SilentlyContinue
if (-not $colabCmd) {
    Write-Error "找不到 'colab' 指令（google-colab-cli 尚未安裝）。若您是在瀏覽器使用 Colab，請點選右上角「中斷連線並刪除執行階段」。"
    exit 1
}

if ($All) {
    Write-Host "==> 正在執行 colab stop --all 關閉所有 Colab 執行階段..." -ForegroundColor Yellow
    & colab stop --all
} else {
    Write-Host "==> 正在執行 colab stop -s $SessionName 關閉 Colab 執行階段..." -ForegroundColor Yellow
    & colab stop -s $SessionName
}

if ($LASTEXITCODE -ne 0) {
    Write-Error "colab stop 執行失敗（exit code: $LASTEXITCODE），請執行 colab sessions 或至瀏覽器確認執行階段已中斷連線。"
    exit $LASTEXITCODE
}

Write-Host "==> 已送出 Colab 關機指令，請確認點數已停止消耗。" -ForegroundColor Green

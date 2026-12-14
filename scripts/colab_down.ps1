<#
.SYNOPSIS
    透過 google-colab-cli（選配）關閉目前執行中的 Colab 執行階段，避免持續消耗點數。
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$colabCmd = Get-Command colab -ErrorAction SilentlyContinue
if (-not $colabCmd) {
    Write-Error "找不到 'colab' 指令（google-colab-cli 尚未安裝）。若您是在瀏覽器使用 Colab，請點選右上角「中斷連線並刪除執行階段」。"
    exit 1
}

Write-Host "==> 正在執行 colab stop 關閉遠端 Colab 執行階段..." -ForegroundColor Yellow
& colab stop
if ($LASTEXITCODE -ne 0) {
    Write-Error "colab stop 執行失敗（exit code: $LASTEXITCODE），請至瀏覽器確認 Colab 執行階段已中斷連線。"
    exit $LASTEXITCODE
}

Write-Host "==> 已送出 Colab 關機指令，請確認點數已停止消耗。" -ForegroundColor Green

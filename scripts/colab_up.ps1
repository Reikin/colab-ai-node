<#
.SYNOPSIS
    透過 google-colab-cli（選配）啟動 Colab L4 節點。
.DESCRIPTION
    需先在本機安裝並登入 google-colab-cli（colab 指令）。
    若未使用 google-colab-cli，直接點選 README.md 的 Open in Colab 徽章即可。
#>
[CmdletBinding()]
param(
    [ValidateSet("default", "llm-only", "comfyui-only")]
    [string]$Profile = "default",
    [string]$MachineType = "L4",
    [string]$NotebookPath = "notebooks/colab_ai_node.ipynb"
)

$ErrorActionPreference = "Stop"

$colabCmd = Get-Command colab -ErrorAction SilentlyContinue
if (-not $colabCmd) {
    Write-Error @"
找不到 'colab' 指令（google-colab-cli 尚未安裝）。
請先執行下列其中一種方式安裝並登入：
  1. uv tool install google-colab-cli
  2. pip install google-colab-cli
或直接點擊 README.md 最上方的 Open in Colab 徽章在瀏覽器啟動。
"@
    exit 1
}

if (-not (Test-Path -Path $NotebookPath)) {
    Write-Error "找不到 Notebook 檔案：$NotebookPath（請在專案根目錄執行此腳本）"
    exit 1
}

Write-Host "==> 正在透過 google-colab-cli 啟動 Colab 執行階段（GPU: $MachineType / Profile: $Profile）..." -ForegroundColor Cyan
Write-Host "    提醒：使用完畢後請務必執行 .\scripts\colab_down.ps1 關閉機器以免消耗運算單元。" -ForegroundColor Yellow

$env:NODE_PROFILE = $Profile
& colab run $NotebookPath --gpu $MachineType
if ($LASTEXITCODE -ne 0) {
    Write-Warning "若您安裝的 google-colab-cli 版本不支援 --gpu 參數，請改用互動模式：colab open $NotebookPath"
    exit $LASTEXITCODE
}

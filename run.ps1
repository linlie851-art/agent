# 一键启动（Windows PowerShell）
# 用法：在本文件夹里打开 PowerShell，执行  .\run.ps1
# 首次只装运行界面/API 的最小依赖；要跑真实问答再执行  .\run.ps1 -Full

param(
    [switch]$Full
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

# ---------- 0. 检查 Python ----------
$py = $null
foreach ($cand in @("python", "py")) {
    try {
        $ver = & $cand --version 2>$null
        if ($ver -match "Python 3\.(1[1-3])") { $py = $cand; break }
    } catch { }
}
if (-not $py) {
    Write-Host "没找到 Python 3.11 - 3.13。" -ForegroundColor Yellow
    Write-Host "去 python.org 装 3.12，安装时勾选 Add python.exe to PATH，然后重开这个窗口。"
    exit 1
}
Write-Host ("Python: " + (& $py --version))

# ---------- 1. 虚拟环境 ----------
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "→ 创建虚拟环境 .venv（第一次会慢一点）"
    & $py -m venv .venv
}
$vpy = ".\.venv\Scripts\python.exe"

# ---------- 2. 依赖 ----------
& $vpy -m pip install -q --upgrade pip
if ($Full) {
    Write-Host "→ 安装完整依赖（含 docling / torch，体积较大）"
    & $vpy -m pip install -q -e ".[dev,embedding]"
} else {
    Write-Host "→ 安装最小依赖（界面 + API 骨架）"
    & $vpy -m pip install -q "fastapi>=0.115,<1.0" "uvicorn>=0.30,<1.0" "pydantic>=2.10.6,<3" httpx numpy pypdf
}

# ---------- 3. 密钥模板 ----------
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "！ 已生成 .env，填好 DEEPSEEK_API_KEY 才能真实问答" -ForegroundColor Yellow
}

# ---------- 4. 起服务 ----------
$env:PYTHONPATH = "src"
Write-Host ""
Write-Host "→ 服务地址：http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "→ 关掉这个窗口或按 Ctrl+C 即停止" -ForegroundColor DarkGray
Write-Host ""
& $vpy -m uvicorn paper_evidence_qa.api.app:app --host 127.0.0.1 --port 8000

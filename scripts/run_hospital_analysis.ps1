# 病历书写节奏考古器 - 全院分析示例脚本
# 用法: .\run_hospital_analysis.ps1 [-DoctorId <医生ID>]
#
# 示例:
#   .\run_hospital_analysis.ps1              # 全院分析
#   .\run_hospital_analysis.ps1 -DoctorId D001  # 单医生分析
#
# Windows PowerShell 执行策略:
#   若遇到执行错误，请先运行: Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned

param(
    [string]$DoctorId = ""
)

$ErrorActionPreference = "Stop"

# 获取脚本所在目录
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir
$DataDir = Join-Path $ProjectDir "data"
$OutputDir = Join-Path $ProjectDir "output"

# 示例数据文件
$SampleData = Join-Path $DataDir "sample_data.csv"

Write-Host "=============================================="
Write-Host "病历书写节奏考古器 - 全院分析"
Write-Host "=============================================="
Write-Host ""

# 检查数据文件是否存在
if (-not (Test-Path $SampleData)) {
    Write-Host "[错误] 示例数据文件不存在: $SampleData" -ForegroundColor Red
    Write-Host "请先运行: python -m scripts.generate_sample_data"
    exit 1
}

# 确定分析模式
if ($DoctorId -ne "") {
    Write-Host "[信息] 指定医生ID: $DoctorId"
    $Mode = "single"
    $DoctorCmd = "-d $DoctorId"
} else {
    Write-Host "[信息] 全院分析模式"
    $Mode = "hospital"
    $DoctorCmd = ""
}

# 创建输出目录
if (-not (Test-Path $OutputDir)) {
    New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
}

Write-Host ""
Write-Host "[执行] 开始分析..."
Write-Host "----------------------------------------------"

# 切换到项目目录
Set-Location $ProjectDir

# 运行分析
if ($Mode -eq "hospital") {
    python -m src.main `
        --input $SampleData `
        --output $OutputDir `
        --mode hospital `
        --save-charts `
        --verbose
} else {
    python -m src.main `
        --input $SampleData `
        --output $OutputDir `
        --mode single `
        $DoctorCmd `
        --save-charts `
        --verbose
}

Write-Host ""
Write-Host "=============================================="
Write-Host "分析完成"
Write-Host "=============================================="
Write-Host ""
Write-Host "输出目录: $OutputDir"
Write-Host "  - 图表: $OutputDir\charts\"
Write-Host "  - 报告: $OutputDir\reports\"
Write-Host ""
Write-Host "查看报告:"
Write-Host "  Get-Content $OutputDir\reports\*.md"
Write-Host ""

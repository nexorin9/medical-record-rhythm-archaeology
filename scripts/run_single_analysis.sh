#!/bin/bash
# 病历书写节奏考古器 - 单医生分析示例脚本
# 用法: ./run_single_analysis.sh [医生ID]
#
# 示例:
#   ./run_single_analysis.sh           # 分析第一个医生
#   ./run_single_analysis.sh D001      # 分析指定医生 D001

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$PROJECT_DIR/data"
OUTPUT_DIR="$PROJECT_DIR/output"

# 示例数据文件
SAMPLE_DATA="$DATA_DIR/sample_data.csv"

echo "=============================================="
echo "病历书写节奏考古器 - 单医生分析"
echo "=============================================="
echo ""

# 检查数据文件是否存在
if [ ! -f "$SAMPLE_DATA" ]; then
    echo "[错误] 示例数据文件不存在: $SAMPLE_DATA"
    echo "请先运行: python -m scripts.generate_sample_data"
    exit 1
fi

# 确定要分析的医生ID
DOCTOR_ID="${1:-}"

if [ -z "$DOCTOR_ID" ]; then
    echo "[信息] 未指定医生ID，将分析数据中的第一个医生"
    DOCTOR_CMD=""
else
    echo "[信息] 指定医生ID: $DOCTOR_ID"
    DOCTOR_CMD="-d $DOCTOR_ID"
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

echo ""
echo "[执行] 开始单医生分析..."
echo "----------------------------------------------"

# 进入项目目录执行
cd "$PROJECT_DIR"

# 运行分析
python -m src.main \
    --input "$SAMPLE_DATA" \
    --output "$OUTPUT_DIR" \
    --mode single \
    $DOCTOR_CMD \
    --save-charts \
    --verbose

echo ""
echo "=============================================="
echo "单医生分析完成"
echo "=============================================="
echo ""
echo "输出目录: $OUTPUT_DIR"
echo "  - 图表: $OUTPUT_DIR/charts/"
echo "  - 报告: $OUTPUT_DIR/reports/"
echo ""
echo "查看报告:"
echo "  cat $OUTPUT_DIR/reports/*.md"
echo ""

# 病历书写节奏考古器

从病历书写时间戳序列中提取医生个人书写节奏，检测突击补写、代写、倒填等异常行为，输出书写节奏考古报告。

## 项目简介

本工具通过分析病历书写时间戳序列，深入挖掘医生的个人书写习惯和节奏特征，及时发现异常书写行为，为病历质量管理提供数据支撑。

### 核心功能

- **节奏特征提取**：分析书写速度、间隔分布、书写窗口等
- **基线构建**：为每位医生建立个人书写节奏基线
- **变点检测**：识别书写节奏中的突变点（加速/减速/中断）
- **异常行为识别**：检测突击补写、代写、倒填等可疑行为
- **可视化报告**：生成雷达图、时间线、热力图等多种可视化图表
- **全院汇总**：支持多医生、多科室的全院异常分析
- **增量分析**：支持只分析新增数据，避免全量重分析
- **多院区支持**：支持多院区/多HIS系统数据合并分析

## 技术栈

- Python 3.8+
- pandas / numpy - 数据处理
- matplotlib / seaborn - 可视化
- ruptures - 变点检测
- scipy - 统计分析
- click - CLI 框架
- pytest - 单元测试

## Requirements

```
pip install -r requirements.txt
```

依赖包说明：
- `pandas` - 数据处理和分析
- `numpy` - 数值计算
- `matplotlib` - 基础可视化
- `seaborn` - 统计图表（可选，缺失时自动降级）
- `ruptures` - 变点检测算法
- `scipy` - 科学计算和统计分析
- `pytest` - 单元测试框架
- `click` - CLI 命令行框架
- `pyyaml` - YAML 配置文件解析

## 安装

### 方式一：直接安装

```bash
# 克隆项目
git clone <repository-url>
cd medical-record-rhythm-archaeology

# 安装依赖
pip install -r requirements.txt
```

### 方式二：开发模式安装

```bash
# 克隆项目后
pip install -e .
```

### 创建虚拟环境（推荐）

```bash
# Linux/Mac
python -m venv venv
source venv/bin/activate

# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate
```

## 使用方法

### 生成示例数据

首次使用需要先生成示例数据：

```bash
python scripts/generate_sample_data.py
```

这将在 `data/sample_data.csv` 生成包含5位医生的测试数据（D001/D002正常，D003突击补写，D004代写嫌疑，D005倒填嫌疑）。

### 基本用法

```bash
# 单医生分析
python -m src.main analyze --input data/sample_data.csv --doctor-id D001

# 多医生批量分析
python -m src.main analyze --input data/sample_data.csv --mode batch

# 全院分析（生成所有可视化图表和报告）
python -m src.main analyze --input data/sample_data.csv --mode hospital --save-charts
```

### CLI 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input`, `-i` | 输入CSV文件路径（必需） | - |
| `--output`, `-o` | 输出目录路径 | ./output |
| `--doctor-id`, `-d` | 指定医生ID | 全部医生 |
| `--mode`, `-m` | 分析模式：`single`（单医生）、`batch`（多医生）、`hospital`（全院） | single |
| `--baseline-path`, `-b` | 基线文件目录路径 | ./baselines |
| `--save-charts` | 保存可视化图表到文件 | False |
| `--report-only` | 只生成报告，不保存图表 | False |
| `--incremental` | 增量分析模式（只分析新增数据） | False |
| `--fast` | 快速模式（跳过可视化，使用更高惩罚参数） | False |
| `--verbose`, `-v` | 显示详细日志 | False |

### 基线管理

```bash
# 列出所有已保存的医生基线
python -m src.main baseline list

# 查看基线版本信息
python -m src.main baseline versions

# 删除指定医生的基线
python -m src.main baseline delete D001

# 用新数据更新已有基线
python -m src.main baseline update D001 --input data/new_records.csv
```

### 增量分析

```bash
# 增量分析（只分析比基线更新的记录）
python -m src.main analyze --input data/new_records.csv -d D001 --incremental -v
```

### 使用配置文件

项目支持通过 `config.yaml` 配置文件管理参数：

```bash
# 确保 config.yaml 在项目根目录
# 配置会自动加载

# 如需指定配置文件路径，可通过环境变量
export CONFIG_PATH=./config.yaml
python -m src.main analyze --input data/sample_data.csv
```

配置文件 `config.yaml` 包含以下参数：

```yaml
# 书写窗口检测参数
session_gap_minutes: 30  # 间隔超过30分钟视为新窗口
char_estimate: 100       # 每事件平均字符数估算

# 夜间时段定义
night_start_hour: 22      # 夜间开始时间
night_end_hour: 6         # 夜间结束时间

# 异常检测阈值
z_score_threshold: 3.0    # Z-score阈值
rush_night_ratio: 0.3     # 突击补写夜间比例阈值
speed_accel_threshold: 1.5 # 加速检测阈值
long_pause_seconds: 1800   # 长时间停顿阈值（秒）
anomaly_score_threshold: 50 # 异常总分阈值

# 变点检测参数
change_point_penalty: 10   # PELT惩罚参数
change_point_min_size: 5  # 最小变点窗口

# 输出目录
output_dir: ./output
reports_dir: ./reports
charts_dir: ./output/charts
baselines_dir: ./baselines
```

## 输入数据格式

输入CSV文件需包含以下字段：

| 字段 | 类型 | 说明 | 必需 |
|------|------|------|------|
| patient_id | string | 患者ID | 是 |
| doctor_id | string | 医生ID | 是 |
| timestamp | datetime | 书写时间戳 | 是 |
| event_type | string | 事件类型（如：新建、修改、查阅） | 是 |

### 示例数据

`data/sample_data.csv` 包含5位医生的模拟数据：

| 医生ID | 特征 | 样本量 |
|--------|------|--------|
| D001 | 正常书写节奏 | 24条 |
| D002 | 正常书写节奏 | 24条 |
| D003 | 突击补写（夜间+加速） | 24条 |
| D004 | 代写嫌疑（机械均匀间隔） | 24条 |
| D005 | 倒填嫌疑（时间逻辑矛盾） | 23条 |

### 生成新的示例数据

```bash
python scripts/generate_sample_data.py
```

## 输出内容

运行后在输出目录生成：

```
output/
├── charts/
│   ├── rhythm_radar_D001.png              # 个人节奏雷达图
│   ├── change_point_timeline_D001.png     # 变点时间线
│   ├── writing_heatmap.png                # 全院书写时段热力图
│   └── change_type_distribution.png       # 变点类型分布
├── reports/
│   ├── D001_report.md                      # 个人Markdown报告
│   ├── D001_report.html                    # 个人HTML报告（含图表）
│   └── hospital_summary_report.md          # 全院汇总报告
└── hospital_summary.json                   # 全院汇总数据（JSON）
```

### 报告说明

**个人分析报告** 包含：
- 执行摘要：医生书写节奏概况和异常评分
- 异常概览：各类异常事件数量和严重程度
- 异常明细：每条异常的时间、类型、严重程度、证据
- 节奏画像：书写速度、间隔分布、夜间书写比例等统计指标
- 考古解读：用叙事化语言描述发现的异常
- 整改建议：针对各类异常的建议关注事项

**全院汇总报告** 包含：
- 全院书写健康度评分
- 异常医生排行榜
- 异常类型分布统计
- 科室健康度对比（如配置了科室映射）

### 可视化图表说明

| 图表 | 说明 |
|------|------|
| 节奏雷达图 | 6维节奏特征对比（速度、停顿、间隔、夜间比例、变点、中断） |
| 变点时间线 | 书写速度时序图，标注变点位置和类型 |
| 书写热力图 | 按小时×日期聚合，识别异常书写时段 |
| 变点类型分布 | 各类变点（加速/减速/中断）数量占比 |

## 项目结构

```
medical-record-rhythm-archaeology/
├── src/
│   ├── __init__.py
│   ├── main.py              # CLI入口（含analyze、baseline子命令）
│   ├── config.py            # 配置加载模块
│   ├── data_loader.py       # 数据加载（含多院区支持）
│   ├── rhythm_features.py   # 节奏特征提取
│   ├── baseline.py          # 基线构建（含版本管理）
│   ├── change_point.py      # 变点检测
│   ├── anomaly_detector.py  # 异常行为识别
│   ├── visualization.py     # 可视化模块
│   ├── report_generator.py  # 报告生成（Markdown/HTML）
│   └── hospital_summary.py  # 全院汇总
├── data/
│   └── sample_data.csv      # 示例数据
├── tests/
│   ├── test_data_loader.py
│   ├── test_rhythm_features.py
│   ├── test_change_point.py
│   └── test_anomaly_detector.py
├── examples/
│   └── demo.ipynb           # Jupyter演示notebook
├── scripts/
│   ├── generate_sample_data.py  # 示例数据生成
│   ├── run_single_analysis.sh   # Linux/Mac单医生分析脚本
│   └── run_hospital_analysis.ps1 # Windows全院分析脚本
├── baselines/               # 基线存储目录（运行时生成）
├── output/                  # 输出目录（运行时生成）
├── .env.example             # 环境变量示例
├── config.yaml              # 配置文件示例
├── .gitignore
├── requirements.txt
└── README.md
```

## 示例数据说明

项目附带示例数据生成脚本，可生成包含正常和异常样本的测试数据：

```bash
python scripts/generate_sample_data.py
```

生成的示例数据包含：
- 正常书写节奏样本（D001、D002）
- 突击补写样本（D003）：夜间22:00开始，间隔递减加速模式
- 代写样本（D004）：机械均匀间隔45-55秒，完全偏离正常人节奏
- 倒填样本（D005）：时间戳逻辑矛盾

可用以下命令测试各项功能：

```bash
# 测试单医生分析
python -m src.main analyze -i data/sample_data.csv -d D001 -v

# 测试突击补写检测（应检测到D003异常）
python -m src.main analyze -i data/sample_data.csv -d D003 -v

# 测试全院分析
python -m src.main analyze -i data/sample_data.csv -m hospital --save-charts
```

## FAQ 与 Troubleshooting

### 常见问题

**Q: 运行报错 "File not found: data/sample_data.csv"**
```
A: 需要先运行示例数据生成脚本：
   python scripts/generate_sample_data.py
```

**Q: 图表中文显示为方块**
```
A: 这是matplotlib中文字体配置问题，不影响功能。可通过以下方式解决：
   1. 安装中文字体（如：pip install matplotlib-fontmanager）
   2. 或在代码中设置：plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
   3. 或忽略警告，报告和JSON数据输出不受影响
```

**Q: 基线文件存放在哪里？**
```
A: 默认存放在 ./baselines/ 目录，按医生ID组织：
   baselines/D001/v1.json  # D001的v1版本基线
   baselines/D001/v2.json  # D001的v2版本基线
```

**Q: 如何判断检测结果是否异常？**
```
A: 异常总分 >= 50 分通常表示需要关注，>= 75 分表示较高风险。具体异常类型包括：
   - 突击补写：夜间书写 + 加速变点
   - 代写：节奏特征显著偏离个人基线
   - 倒填：时间戳逻辑矛盾
   - 连续性中断：长时间停顿后突然加速
```

**Q: 增量分析如何使用？**
```
A: 增量分析只处理比基线更新时间更新的记录：
   python -m src.main analyze --input data/new_records.csv -d D001 --incremental
   如果没有已有基线，会自动用全量数据构建初始基线。
```

**Q: 支持多院区数据吗？**
```
A: 支持。可以通过 add_hospital_mapping() 配置不同HIS的字段映射，
   使用 merge_multi_hospital_data() 合并多院区数据。
   详细用法请参考 src/data_loader.py 中的 HospitalMapping 类。
```

**Q: 如何跳过耗时的可视化？**
```
A: 使用 --fast 参数：
   python -m src.main analyze --input large_data.csv -d D001 --fast
   这将跳过图表生成并使用更高惩罚参数提升检测速度。
```

**Q: 测试用例如何运行？**
```
A: 在项目根目录运行：
   pytest tests/ -v
   或运行特定测试文件：
   pytest tests/test_data_loader.py -v
```

### 性能说明

- 小数据量（<1000条）：秒级完成
- 中数据量（1000-10000条）：十秒级完成
- 大数据量（>10000条）：建议使用 `--fast` 参数，或考虑增量分析

### 依赖说明

- `seaborn` 为可选依赖，缺失时会自动降级到 matplotlib 基础图表
- `pyyaml` 用于配置文件解析，已包含在 requirements.txt 中

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |

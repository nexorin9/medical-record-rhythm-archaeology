# Medical Record Rhythm Archaeology Tool

Extract individual writing rhythms from medical record timestamp sequences, detect abnormal behaviors such as rushed completion, ghostwriting, and backdating, and generate a rhythm archaeology report.

## Project Overview

This tool analyzes medical record timestamp sequences to deeply explore doctors' personal writing habits and rhythm characteristics, timely identifying abnormal writing behaviors, and providing data support for medical record quality management.

### Core Features

- **Rhythm Feature Extraction**: Analyze writing speed, interval distribution, writing windows, etc.
- **Baseline Construction**: Build personal writing rhythm baselines for each doctor
- **Change Point Detection**: Identify mutation points in writing rhythm (acceleration/deceleration/interruption)
- **Abnormal Behavior Detection**: Detect suspicious behaviors such as rushed completion, ghostwriting, backdating
- **Visual Reports**: Generate radar charts, timelines, heatmaps, and other visualization charts
- **Hospital-wide Summary**: Support multi-doctor, multi-department hospital-wide anomaly analysis
- **Incremental Analysis**: Support analyzing only new data to avoid full re-analysis
- **Multi-campus Support**: Support merging data from multiple campuses/HIS systems

## Tech Stack

- Python 3.8+
- pandas / numpy - Data processing
- matplotlib / seaborn - Visualization
- ruptures - Change point detection
- scipy - Statistical analysis
- click - CLI framework
- pytest - Unit testing

## Requirements

```
pip install -r requirements.txt
```

Package descriptions:
- `pandas` - Data processing and analysis
- `numpy` - Numerical computing
- `matplotlib` - Basic visualization
- `seaborn` - Statistical charts (optional, auto-degrades when missing)
- `ruptures` - Change point detection algorithms
- `scipy` - Scientific computing and statistical analysis
- `pytest` - Unit testing framework
- `click` - CLI command framework
- `pyyaml` - YAML configuration file parsing

## Installation

### Method 1: Direct Installation

```bash
# Clone the project
git clone <repository-url>
cd medical-record-rhythm-archaeology

# Install dependencies
pip install -r requirements.txt
```

### Method 2: Development Mode Installation

```bash
# After cloning the project
pip install -e .
```

### Creating a Virtual Environment (Recommended)

```bash
# Linux/Mac
python -m venv venv
source venv/bin/activate

# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate
```

## Usage

### Generate Sample Data

Sample data must be generated before first use:

```bash
python scripts/generate_sample_data.py
```

This will generate test data for 5 doctors in `data/sample_data.csv` (D001/D002 normal, D003 rushed completion, D004 ghostwriting suspicion, D005 backdating suspicion).

### Basic Usage

```bash
# Single doctor analysis
python -m src.main analyze --input data/sample_data.csv --doctor-id D001

# Multi-doctor batch analysis
python -m src.main analyze --input data/sample_data.csv --mode batch

# Hospital-wide analysis (generate all visualization charts and reports)
python -m src.main analyze --input data/sample_data.csv --mode hospital --save-charts
```

### CLI Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--input`, `-i` | Input CSV file path (required) | - |
| `--output`, `-o` | Output directory path | ./output |
| `--doctor-id`, `-d` | Specify doctor ID | All doctors |
| `--mode`, `-m` | Analysis mode: `single` (single doctor), `batch` (multi-doctor), `hospital` (hospital-wide) | single |
| `--baseline-path`, `-b` | Baseline file directory path | ./baselines |
| `--save-charts` | Save visualization charts to files | False |
| `--report-only` | Generate report only, do not save charts | False |
| `--incremental` | Incremental analysis mode (only analyze new data) | False |
| `--fast` | Fast mode (skip visualization, use higher penalty parameters) | False |
| `--verbose`, `-v` | Show detailed logs | False |

### Baseline Management

```bash
# List all saved doctor baselines
python -m src.main baseline list

# View baseline version information
python -m src.main baseline versions

# Delete baseline for specified doctor
python -m src.main baseline delete D001

# Update existing baseline with new data
python -m src.main baseline update D001 --input data/new_records.csv
```

### Incremental Analysis

```bash
# Incremental analysis (only analyze records newer than baseline)
python -m src.main analyze --input data/new_records.csv -d D001 --incremental -v
```

### Using Configuration Files

The project supports managing parameters via `config.yaml`:

```bash
# Ensure config.yaml is in the project root directory
# Configuration loads automatically

# To specify a custom config file path, use environment variable
export CONFIG_PATH=./config.yaml
python -m src.main analyze --input data/sample_data.csv
```

The `config.yaml` contains the following parameters:

```yaml
# Writing window detection parameters
session_gap_minutes: 30  # Intervals exceeding 30 minutes are treated as new windows
char_estimate: 100       # Average character count estimate per event

# Nighttime period definition
night_start_hour: 22      # Nighttime start time
night_end_hour: 6         # Nighttime end time

# Anomaly detection thresholds
z_score_threshold: 3.0    # Z-score threshold
rush_night_ratio: 0.3     # Rushed completion nighttime ratio threshold
speed_accel_threshold: 1.5 # Speed acceleration detection threshold
long_pause_seconds: 1800   # Long pause threshold (seconds)
anomaly_score_threshold: 50 # Total anomaly score threshold

# Change point detection parameters
change_point_penalty: 10   # PELT penalty parameter
change_point_min_size: 5  # Minimum change point window

# Output directories
output_dir: ./output
reports_dir: ./reports
charts_dir: ./output/charts
baselines_dir: ./baselines
```

## Input Data Format

The input CSV file must contain the following fields:

| Field | Type | Description | Required |
|-------|------|-------------|----------|
| patient_id | string | Patient ID | Yes |
| doctor_id | string | Doctor ID | Yes |
| timestamp | datetime | Writing timestamp | Yes |
| event_type | string | Event type (e.g., create, modify, view) | Yes |

### Sample Data

`data/sample_data.csv` contains simulated data for 5 doctors:

| Doctor ID | Characteristics | Sample Size |
|-----------|-----------------|-------------|
| D001 | Normal writing rhythm | 24 records |
| D002 | Normal writing rhythm | 24 records |
| D003 | Rushed completion (nighttime + acceleration) | 24 records |
| D004 | Ghostwriting suspicion (mechanical uniform intervals) | 24 records |
| D005 | Backdating suspicion (time logic contradictions) | 23 records |

### Generate New Sample Data

```bash
python scripts/generate_sample_data.py
```

## Output Contents

After running, the following are generated in the output directory:

```
output/
├── charts/
│   ├── rhythm_radar_D001.png              # Personal rhythm radar chart
│   ├── change_point_timeline_D001.png     # Change point timeline
│   ├── writing_heatmap.png                # Hospital-wide writing time heatmap
│   └── change_type_distribution.png       # Change point type distribution
├── reports/
│   ├── D001_report.md                      # Personal Markdown report
│   ├── D001_report.html                    # Personal HTML report (with charts)
│   └── hospital_summary_report.md          # Hospital-wide summary report
└── hospital_summary.json                   # Hospital-wide summary data (JSON)
```

### Report Descriptions

**Personal Analysis Report** contains:
- Executive Summary: Doctor's writing rhythm overview and anomaly score
- Anomaly Overview: Count and severity of various anomaly events
- Anomaly Details: Time, type, severity, and evidence for each anomaly
- Rhythm Profile: Statistical indicators such as writing speed, interval distribution, nighttime writing ratio
- Archaeological Interpretation: Narrative description of detected anomalies
- Remediation Suggestions: Recommended attention items for various anomalies

**Hospital-wide Summary Report** contains:
- Hospital-wide writing health score
- Anomaly doctor ranking
- Anomaly type distribution statistics
- Department health comparison (if department mapping is configured)

### Visualization Chart Descriptions

| Chart | Description |
|-------|-------------|
| Rhythm Radar Chart | 6-dimensional rhythm feature comparison (speed, pause, interval, nighttime ratio, change points, interruptions) |
| Change Point Timeline | Writing speed time series chart with change point positions and types marked |
| Writing Heatmap | Aggregated by hour × date to identify abnormal writing time periods |
| Change Point Type Distribution | Proportion of various change point types (acceleration/deceleration/interruption) |

## Project Structure

```
medical-record-rhythm-archaeology/
├── src/
│   ├── __init__.py
│   ├── main.py              # CLI entry (with analyze, baseline subcommands)
│   ├── config.py            # Configuration loading module
│   ├── data_loader.py       # Data loading (with multi-campus support)
│   ├── rhythm_features.py   # Rhythm feature extraction
│   ├── baseline.py          # Baseline construction (with version management)
│   ├── change_point.py      # Change point detection
│   ├── anomaly_detector.py  # Anomaly behavior detection
│   ├── visualization.py     # Visualization module
│   ├── report_generator.py  # Report generation (Markdown/HTML)
│   └── hospital_summary.py  # Hospital-wide summary
├── data/
│   └── sample_data.csv      # Sample data
├── tests/
│   ├── test_data_loader.py
│   ├── test_rhythm_features.py
│   ├── test_change_point.py
│   └── test_anomaly_detector.py
├── examples/
│   └── demo.ipynb           # Jupyter demo notebook
├── scripts/
│   ├── generate_sample_data.py  # Sample data generation
│   ├── run_single_analysis.sh   # Linux/Mac single doctor analysis script
│   └── run_hospital_analysis.ps1 # Windows hospital-wide analysis script
├── baselines/               # Baseline storage directory (runtime generated)
├── output/                  # Output directory (runtime generated)
├── .env.example             # Environment variable example
├── config.yaml              # Configuration file example
├── .gitignore
├── requirements.txt
└── README.md
```

## Sample Data Description

The project includes a sample data generation script that generates test data containing normal and abnormal samples:

```bash
python scripts/generate_sample_data.py
```

The generated sample data includes:
- Normal writing rhythm samples (D001, D002)
- Rushed completion sample (D003): Starting at 22:00 nighttime with decreasing interval acceleration pattern
- Ghostwriting sample (D004): Mechanical uniform intervals of 45-55 seconds, completely deviating from normal human rhythm
- Backdating sample (D005): Timestamp logic contradictions

Use the following commands to test various features:

```bash
# Test single doctor analysis
python -m src.main analyze -i data/sample_data.csv -d D001 -v

# Test rushed completion detection (should detect D003 anomaly)
python -m src.main analyze -i data/sample_data.csv -d D003 -v

# Test hospital-wide analysis
python -m src.main analyze -i data/sample_data.csv -m hospital --save-charts
```

## FAQ and Troubleshooting

### Common Issues

**Q: Error "File not found: data/sample_data.csv"**
```
A: You need to run the sample data generation script first:
   python scripts/generate_sample_data.py
```

**Q: Chinese characters in charts display as squares**
```
A: This is a matplotlib Chinese font configuration issue and does not affect functionality. Solutions:
   1. Install Chinese fonts (e.g.: pip install matplotlib-fontmanager)
   2. Or set in code: plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
   3. Or ignore the warning, report and JSON data output are not affected
```

**Q: Where are baseline files stored?**
```
A: Stored in ./baselines/ directory by default, organized by doctor ID:
   baselines/D001/v1.json  # D001 v1 baseline
   baselines/D001/v2.json  # D001 v2 baseline
```

**Q: How to determine if detection results are anomalous?**
```
A: Total anomaly score >= 50 usually indicates attention needed, >= 75 indicates higher risk. Specific anomaly types include:
   - Rushed completion: Nighttime writing + acceleration change points
   - Ghostwriting: Rhythm features significantly deviating from personal baseline
   - Backdating: Timestamp logic contradictions
   - Continuity interruption: Sudden acceleration after long pause
```

**Q: How to use incremental analysis?**
```
A: Incremental analysis only processes records newer than the baseline:
   python -m src.main analyze --input data/new_records.csv -d D001 --incremental
   If no existing baseline exists, it will automatically construct an initial baseline using full data.
```

**Q: Does it support multi-campus data?**
```
A: Yes. You can configure different HIS field mappings via add_hospital_mapping(),
   and use merge_multi_hospital_data() to merge multi-campus data.
   For detailed usage, refer to the HospitalMapping class in src/data_loader.py.
```

**Q: How to skip time-consuming visualization?**
```
A: Use the --fast parameter:
   python -m src.main analyze --input large_data.csv -d D001 --fast
   This will skip chart generation and use higher penalty parameters to improve detection speed.
```

**Q: How to run test cases?**
```
A: Run in the project root directory:
   pytest tests/ -v
   Or run a specific test file:
   pytest tests/test_data_loader.py -v
```

### Performance Notes

- Small data volume (<1000 records): Completed in seconds
- Medium data volume (1000-10000 records): Completed in tens of seconds
- Large data volume (>10000 records): Recommended to use `--fast` parameter or consider incremental analysis

### Dependency Notes

- `seaborn` is an optional dependency, automatically degrades to matplotlib basic charts when missing
- `pyyaml` is used for configuration file parsing, included in requirements.txt

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |

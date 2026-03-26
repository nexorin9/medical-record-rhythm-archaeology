"""配置加载模块 - 支持从 config.yaml 和 .env 加载配置"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass


# 默认配置值
DEFAULT_CONFIG = {
    # 书写窗口检测参数
    "session_gap_minutes": 30,
    "char_estimate": 100,

    # 夜间时段定义
    "night_start_hour": 22,
    "night_end_hour": 6,

    # 异常检测阈值
    "z_score_threshold": 3.0,
    "rush_night_ratio": 0.3,
    "speed_accel_threshold": 1.5,
    "long_pause_seconds": 1800,
    "anomaly_score_threshold": 50,

    # 变点检测参数
    "change_point_penalty": 10,
    "change_point_min_size": 5,

    # 基线参数
    "baseline_dir": "./baselines",
    "baseline_min_samples": 10,

    # 可视化参数
    "charts_dir": "./output/charts",
    "unusual_hour_threshold": 2.0,

    # 报告参数
    "reports_dir": "./output/reports",
    "chinese_report": True,

    # 日志参数
    "log_level": "INFO",
    "log_file": "",

    # 异常检测阈值（与anomaly_score_threshold相同，用于兼容性）
    "anomaly_threshold": 50,
}


@dataclass
class Config:
    """配置数据类"""
    # 书写窗口检测参数
    session_gap_minutes: int = 30
    char_estimate: int = 100

    # 夜间时段定义
    night_start_hour: int = 22
    night_end_hour: int = 6

    # 异常检测阈值
    z_score_threshold: float = 3.0
    rush_night_ratio: float = 0.3
    speed_accel_threshold: float = 1.5
    long_pause_seconds: int = 1800
    anomaly_score_threshold: float = 50

    # 变点检测参数
    change_point_penalty: int = 10
    change_point_min_size: int = 5

    # 基线参数
    baseline_dir: str = "./baselines"
    baseline_min_samples: int = 10

    # 可视化参数
    charts_dir: str = "./output/charts"
    unusual_hour_threshold: float = 2.0

    # 报告参数
    reports_dir: str = "./output/reports"
    chinese_report: bool = True

    # 日志参数
    log_level: str = "INFO"
    log_file: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Config':
        """从字典创建Config对象，只保留已定义的字段"""
        fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in fields}
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "session_gap_minutes": self.session_gap_minutes,
            "char_estimate": self.char_estimate,
            "night_start_hour": self.night_start_hour,
            "night_end_hour": self.night_end_hour,
            "z_score_threshold": self.z_score_threshold,
            "rush_night_ratio": self.rush_night_ratio,
            "speed_accel_threshold": self.speed_accel_threshold,
            "long_pause_seconds": self.long_pause_seconds,
            "anomaly_score_threshold": self.anomaly_score_threshold,
            "change_point_penalty": self.change_point_penalty,
            "change_point_min_size": self.change_point_min_size,
            "baseline_dir": self.baseline_dir,
            "baseline_min_samples": self.baseline_min_samples,
            "charts_dir": self.charts_dir,
            "unusual_hour_threshold": self.unusual_hour_threshold,
            "reports_dir": self.reports_dir,
            "chinese_report": self.chinese_report,
            "log_level": self.log_level,
            "log_file": self.log_file,
        }


def _load_yaml_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """从YAML文件加载配置"""
    if config_path is None:
        # 尝试从默认路径加载
        possible_paths = [
            Path("config.yaml"),
            Path(__file__).parent.parent / "config.yaml",
            Path.cwd() / "config.yaml",
        ]
        for p in possible_paths:
            if p.exists():
                config_path = str(p)
                break

    if config_path and Path(config_path).exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}

    return {}


def _load_env_config() -> Dict[str, Any]:
    """从环境变量加载配置"""
    config = {}

    # 从 .env 文件加载（如果存在）
    env_path = Path(".env")
    if env_path.exists():
        with open(env_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip()

    # 从环境变量映射
    env_mappings = {
        "ANOMALY_THRESHOLD": "anomaly_score_threshold",  # 也叫 anomaly_threshold
        "BASELINE_DIR": "baseline_dir",
        "OUTPUT_DIR": "baseline_dir",  # 兼容
        "LOG_LEVEL": "log_level",
    }

    for env_key, config_key in env_mappings.items():
        if env_key in os.environ:
            value = os.environ[env_key]
            # 类型转换
            if config_key in ("anomaly_score_threshold", "anomaly_threshold", "z_score_threshold",
                              "rush_night_ratio", "speed_accel_threshold", "unusual_hour_threshold"):
                try:
                    value = float(value)
                except ValueError:
                    pass
            elif config_key in ("session_gap_minutes", "night_start_hour", "night_end_hour",
                                "long_pause_seconds", "change_point_penalty", "change_point_min_size",
                                "baseline_min_samples", "char_estimate"):
                try:
                    value = int(value)
                except ValueError:
                    pass
            config[config_key] = value

    return config


def load_config(config_path: Optional[str] = None) -> Config:
    """加载配置（优先级：环境变量 > config.yaml > 默认值）"""
    # 1. 从YAML加载默认配置
    yaml_config = _load_yaml_config(config_path)

    # 2. 从环境变量覆盖
    env_config = _load_env_config()

    # 3. 合并配置（环境变量优先）
    merged = {**DEFAULT_CONFIG, **yaml_config, **env_config}

    return Config.from_dict(merged)


def save_config(config: Config, config_path: str = "config.yaml") -> None:
    """保存配置到YAML文件"""
    config_dict = config.to_dict()
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True, sort_keys=False)


# 全局配置实例（延迟加载）
_global_config: Optional[Config] = None


def get_config() -> Config:
    """获取全局配置实例（单例模式）"""
    global _global_config
    if _global_config is None:
        _global_config = load_config()
    return _global_config


def reload_config(config_path: Optional[str] = None) -> Config:
    """重新加载配置"""
    global _global_config
    _global_config = load_config(config_path)
    return _global_config

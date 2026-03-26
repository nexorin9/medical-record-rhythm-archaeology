"""医生基线构建模块 - 为每个医生构建个人书写节奏基线"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

from .rhythm_features import RhythmFeatures, extract_features_per_session, features_to_dict


# 特征字段列表（用于基线计算）
BASELINE_FEATURE_FIELDS = [
    'mean_inter_event_time',
    'std_inter_event_time',
    'median_inter_event_time',
    'writing_speed',
    'pause_frequency',
    'night_writing_ratio',
    'day_writing_ratio',
]


@dataclass
class BaselineStats:
    """医生基线统计"""
    doctor_id: str
    feature_means: Dict[str, float]      # 各特征均值
    feature_stds: Dict[str, float]       # 各特征标准差
    feature_cvs: Dict[str, float]       # 变异系数 (CV = std/mean)
    feature_distributions: Dict[str, str]  # 分布类型 ('normal' or 'lognormal')
    sample_count: int                   # 用于构建基线的样本数
    overall_writing_speed: float         # 整体书写速度
    overall_night_ratio: float          # 整体夜间比例
    last_update_time: Optional[str] = None  # 最后更新时间（ISO格式字符串）


@dataclass
class BaselineComparison:
    """基线比对结果"""
    doctor_id: str
    feature_z_scores: Dict[str, float]   # 各特征z-score
    anomaly_dimensions: List[str]         # 异常维度列表
    max_z_score: float                    # 最大z-score（最异常维度）
    overall_anomaly_score: float          # 综合异常评分 (0-100)


class BaselineLoadError(Exception):
    """基线加载异常"""
    pass


class BaselineSaveError(Exception):
    """基线保存异常"""
    pass


def fit_baseline(
    features_list: List[RhythmFeatures],
    doctor_id: str,
    last_update_time: Optional[str] = None
) -> BaselineStats:
    """用scipy.stats拟合每个特征的正态/对数正态分布

    Args:
        features_list: RhythmFeatures列表（多个书写窗口）
        doctor_id: 医生ID
        last_update_time: 最后更新时间（ISO格式字符串）

    Returns:
        BaselineStats对象
    """
    if len(features_list) == 0:
        raise ValueError("特征列表为空，无法构建基线")

    # 提取各特征值
    feature_values: Dict[str, List[float]] = {field: [] for field in BASELINE_FEATURE_FIELDS}

    for features in features_list:
        for field in BASELINE_FEATURE_FIELDS:
            value = getattr(features, field, None)
            if value is not None:
                feature_values[field].append(value)

    feature_means: Dict[str, float] = {}
    feature_stds: Dict[str, float] = {}
    feature_cvs: Dict[str, float] = {}
    feature_distributions: Dict[str, str] = {}

    for field in BASELINE_FEATURE_FIELDS:
        values = np.array(feature_values[field])

        if len(values) == 0:
            # 无数据，设为默认值
            feature_means[field] = 0.0
            feature_stds[field] = 0.0
            feature_cvs[field] = 0.0
            feature_distributions[field] = 'normal'
            continue

        # 计算均值和标准差
        mean_val = float(np.mean(values))
        std_val = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

        # 计算变异系数
        cv = abs(std_val / mean_val) if mean_val != 0 else 0.0

        # 判断分布类型（用偏度判断：正偏/右偏 → lognormal）
        # lognormal适合处理正值且偏度较大的数据（如时间间隔、速度等）
        if len(values) >= 3:
            skewness = stats.skew(values)
            # 偏度 > 0.5 认为适合lognormal（但仅对正值数据）
            if skewness > 0.5 and mean_val > 0:
                feature_distributions[field] = 'lognormal'
            else:
                feature_distributions[field] = 'normal'
        else:
            feature_distributions[field] = 'normal'

        feature_means[field] = mean_val
        feature_stds[field] = std_val
        feature_cvs[field] = cv

    # 计算整体统计
    overall_speed = feature_means.get('writing_speed', 0.0)
    overall_night_ratio = feature_means.get('night_writing_ratio', 0.0)

    return BaselineStats(
        doctor_id=doctor_id,
        feature_means=feature_means,
        feature_stds=feature_stds,
        feature_cvs=feature_cvs,
        feature_distributions=feature_distributions,
        sample_count=len(features_list),
        overall_writing_speed=overall_speed,
        overall_night_ratio=overall_night_ratio,
        last_update_time=last_update_time
    )


def compute_baseline_stats(
    df: pd.DataFrame,
    doctor_id: str,
    timestamp_col: str = "timestamp",
    char_col: Optional[str] = None,
    gap_threshold_minutes: int = 30
) -> Tuple[BaselineStats, List[RhythmFeatures]]:
    """计算单个医生的基线统计

    Args:
        df: 医生的时间戳数据
        doctor_id: 医生ID
        timestamp_col: 时间戳列名
        char_col: 字符数列名
        gap_threshold_minutes: 窗口间隔阈值

    Returns:
        (BaselineStats对象, 特征列表)
    """
    # 按时间排序
    df = df.sort_values(timestamp_col).reset_index(drop=True)

    # 提取特征
    features_list, _ = extract_features_per_session(
        df, doctor_id, timestamp_col, char_col, gap_threshold_minutes
    )

    # 构建基线
    baseline = fit_baseline(features_list, doctor_id)

    return baseline, features_list


def baseline_to_dict(baseline: BaselineStats) -> Dict:
    """将BaselineStats转换为字典（用于JSON序列化）"""
    result = {
        'doctor_id': baseline.doctor_id,
        'feature_means': baseline.feature_means,
        'feature_stds': baseline.feature_stds,
        'feature_cvs': baseline.feature_cvs,
        'feature_distributions': baseline.feature_distributions,
        'sample_count': baseline.sample_count,
        'overall_writing_speed': baseline.overall_writing_speed,
        'overall_night_ratio': baseline.overall_night_ratio
    }
    if baseline.last_update_time:
        result['last_update_time'] = baseline.last_update_time
    return result


def dict_to_baseline(d: Dict) -> BaselineStats:
    """从字典恢复BaselineStats对象"""
    return BaselineStats(
        doctor_id=d['doctor_id'],
        feature_means=d['feature_means'],
        feature_stds=d['feature_stds'],
        feature_cvs=d['feature_cvs'],
        feature_distributions=d['feature_distributions'],
        sample_count=d['sample_count'],
        overall_writing_speed=d['overall_writing_speed'],
        overall_night_ratio=d['overall_night_ratio'],
        last_update_time=d.get('last_update_time')
    )


def save_baseline(
    baseline: BaselineStats,
    output_dir: str = "./baselines"
) -> str:
    """将基线保存为JSON文件

    Args:
        baseline: BaselineStats对象
        output_dir: 输出目录

    Returns:
        保存的文件路径
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    file_path = output_path / f"{baseline.doctor_id}_baseline.json"

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(baseline_to_dict(baseline), f, indent=2, ensure_ascii=False)
    except Exception as e:
        raise BaselineSaveError(f"保存基线失败: {e}")

    return str(file_path)


def load_baseline(
    doctor_id: str,
    baseline_dir: str = "./baselines"
) -> BaselineStats:
    """从JSON文件加载基线

    Args:
        doctor_id: 医生ID
        baseline_dir: 基线文件目录

    Returns:
        BaselineStats对象

    Raises:
        BaselineLoadError: 加载失败或文件不存在
    """
    file_path = Path(baseline_dir) / f"{doctor_id}_baseline.json"

    if not file_path.exists():
        raise BaselineLoadError(f"未找到医生 {doctor_id} 的基线文件: {file_path}")

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return dict_to_baseline(data)
    except Exception as e:
        raise BaselineLoadError(f"加载基线失败: {e}")


def compare_to_baseline(
    features: RhythmFeatures,
    baseline: BaselineStats,
    z_threshold: float = 3.0
) -> BaselineComparison:
    """将新数据与基线比对，计算z-score

    Args:
        features: 当前RhythmFeatures对象
        baseline: BaselineStats基线对象
        z_threshold: z-score阈值，超过此值视为异常（默认3.0）

    Returns:
        BaselineComparison对象
    """
    feature_z_scores: Dict[str, float] = {}
    anomaly_dimensions: List[str] = []

    for field in BASELINE_FEATURE_FIELDS:
        current_value = getattr(features, field, None)
        if current_value is None:
            feature_z_scores[field] = 0.0
            continue

        mean_val = baseline.feature_means.get(field, 0.0)
        std_val = baseline.feature_stds.get(field, 0.0)

        # 计算z-score
        if std_val > 0:
            z_score = abs((current_value - mean_val) / std_val)
        else:
            # 标准差为0时，根据是否相等来判断
            z_score = 0.0 if current_value == mean_val else 10.0  # 差异大

        feature_z_scores[field] = round(z_score, 3)

        # 判断是否异常
        if z_score > z_threshold:
            anomaly_dimensions.append(field)

    # 计算综合异常评分（0-100）
    if feature_z_scores:
        max_z = max(feature_z_scores.values())
        # 将z-score映射到0-100分数
        # z=0 → 0分, z=3 → 50分, z=6+ → 100分
        if max_z <= z_threshold:
            overall_score = (max_z / z_threshold) * 50
        else:
            # 超过阈值后增速放缓
            overall_score = 50 + min(50, ((max_z - z_threshold) / z_threshold) * 50)
    else:
        overall_score = 0.0

    max_z_score = max(feature_z_scores.values()) if feature_z_scores else 0.0

    return BaselineComparison(
        doctor_id=baseline.doctor_id,
        feature_z_scores=feature_z_scores,
        anomaly_dimensions=anomaly_dimensions,
        max_z_score=max_z_score,
        overall_anomaly_score=round(overall_score, 1)
    )


def compare_session_to_baseline(
    features_list: List[RhythmFeatures],
    baseline: BaselineStats,
    z_threshold: float = 3.0
) -> List[BaselineComparison]:
    """将多个书写窗口与基线比对

    Args:
        features_list: RhythmFeatures列表
        baseline: BaselineStats对象
        z_threshold: z-score阈值

    Returns:
        各窗口的BaselineComparison列表
    """
    comparisons = []
    for features in features_list:
        comparison = compare_to_baseline(features, baseline, z_threshold)
        comparisons.append(comparison)
    return comparisons


def load_or_build_baseline(
    df: pd.DataFrame,
    doctor_id: str,
    baseline_path: Optional[str] = None,
    timestamp_col: str = "timestamp",
    char_col: Optional[str] = None,
    gap_threshold_minutes: int = 30
) -> Tuple[BaselineStats, List[RhythmFeatures], bool]:
    """加载已有基线或构建新基线

    Args:
        df: 时间戳数据
        doctor_id: 医生ID
        baseline_path: 基线文件路径（目录或具体文件）
        timestamp_col: 时间戳列名
        char_col: 字符数列名
        gap_threshold_minutes: 窗口间隔阈值

    Returns:
        (baseline, features_list, is_loaded): 基线、特征列表、是否从文件加载
    """
    # 提取特征
    df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)
    features_list, _ = extract_features_per_session(
        df_sorted, doctor_id, timestamp_col, char_col, gap_threshold_minutes
    )

    is_loaded = False

    # 尝试加载已有基线
    if baseline_path:
        baseline_dir = Path(baseline_path)
        if baseline_dir.is_dir():
            try:
                baseline = load_baseline(doctor_id, str(baseline_dir))
                is_loaded = True
                return baseline, features_list, is_loaded
            except BaselineLoadError:
                pass  # 文件不存在，构建新基线

    # 构建新基线
    baseline = fit_baseline(features_list, doctor_id)
    return baseline, features_list, is_loaded


def list_baselines(
    baseline_dir: str = "./baselines"
) -> List[Dict[str, any]]:
    """列出baselines/目录下所有基线

    Args:
        baseline_dir: 基线文件目录

    Returns:
        基线信息列表，每个元素包含 doctor_id, version, file_path, sample_count, created_time
    """
    baselines_path = Path(baseline_dir)

    if not baselines_path.exists():
        return []

    baselines = []

    # 支持两种格式：
    # 1. 新版：baselines/{doctor_id}/v{n}.json（带版本子目录）
    # 2. 旧版：baselines/{doctor_id}_baseline.json

    # 扫描新版格式（doctor_id子目录）
    for doctor_dir in baselines_path.iterdir():
        if doctor_dir.is_dir():
            doctor_id = doctor_dir.name
            # 查找所有版本文件
            version_files = sorted(
                doctor_dir.glob("v*.json"),
                key=lambda p: int(p.stem[1:]) if p.stem[1:].isdigit() else 0
            )
            for vf in version_files:
                try:
                    with open(vf, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    baselines.append({
                        'doctor_id': doctor_id,
                        'version': int(vf.stem[1:]) if vf.stem[1:].isdigit() else vf.stem,
                        'file_path': str(vf),
                        'sample_count': data.get('sample_count', 0),
                        'created_time': data.get('created_time', ''),
                        'overall_writing_speed': data.get('overall_writing_speed', 0.0),
                        'overall_night_ratio': data.get('overall_night_ratio', 0.0)
                    })
                except Exception:
                    continue

    # 扫描旧版格式（根目录下的 {doctor_id}_baseline.json）
    for file_path in baselines_path.glob("*_baseline.json"):
        # 跳过新版已处理的（通过检查是否在doctor子目录中）
        if file_path.parent != baselines_path:
            continue
        doctor_id = file_path.stem.replace('_baseline', '')
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            baselines.append({
                'doctor_id': doctor_id,
                'version': 'legacy',
                'file_path': str(file_path),
                'sample_count': data.get('sample_count', 0),
                'created_time': data.get('created_time', ''),
                'overall_writing_speed': data.get('overall_writing_speed', 0.0),
                'overall_night_ratio': data.get('overall_night_ratio', 0.0)
            })
        except Exception:
            continue

    # 按医生ID和版本排序
    baselines.sort(key=lambda x: (x['doctor_id'], x['version']))

    return baselines


def delete_baseline(
    doctor_id: str,
    baseline_dir: str = "./baselines",
    version: Optional[int] = None
) -> List[str]:
    """删除指定医生的基线

    Args:
        doctor_id: 医生ID
        baseline_dir: 基线文件目录
        version: 指定版本号（不指定则删除所有版本）

    Returns:
        被删除的文件路径列表
    """
    baselines_path = Path(baseline_dir)
    deleted_files = []

    if not baselines_path.exists():
        return deleted_files

    # 新版格式：baselines/{doctor_id}/v{n}.json
    doctor_dir = baselines_path / doctor_id
    if doctor_dir.exists() and doctor_dir.is_dir():
        if version is not None:
            # 删除指定版本
            version_file = doctor_dir / f"v{version}.json"
            if version_file.exists():
                version_file.unlink()
                deleted_files.append(str(version_file))
            # 如果目录空了，删除目录
            if not any(doctor_dir.iterdir()):
                doctor_dir.rmdir()
        else:
            # 删除所有版本
            for vf in doctor_dir.glob("v*.json"):
                vf.unlink()
                deleted_files.append(str(vf))
            if any(doctor_dir.iterdir()):
                pass  # 还有其他文件
            else:
                doctor_dir.rmdir()

    # 旧版格式：baselines/{doctor_id}_baseline.json
    legacy_file = baselines_path / f"{doctor_id}_baseline.json"
    if legacy_file.exists():
        legacy_file.unlink()
        deleted_files.append(str(legacy_file))

    return deleted_files


def get_latest_version(
    doctor_id: str,
    baseline_dir: str = "./baselines"
) -> int:
    """获取指定医生的最新基线版本号

    Args:
        doctor_id: 医生ID
        baseline_dir: 基线文件目录

    Returns:
        最新版本号（如果没有则返回0）
    """
    baselines_path = Path(baseline_dir)
    doctor_dir = baselines_path / doctor_id

    if not doctor_dir.exists():
        return 0

    max_version = 0
    for vf in doctor_dir.glob("v*.json"):
        try:
            v = int(vf.stem[1:])
            if v > max_version:
                max_version = v
        except ValueError:
            continue

    return max_version


def save_baseline_with_version(
    baseline: BaselineStats,
    output_dir: str = "./baselines",
    doctor_id: Optional[str] = None
) -> str:
    """保存带版本号的基线（支持历史版本管理）

    Args:
        baseline: BaselineStats对象
        output_dir: 输出目录
        doctor_id: 医生ID（可选，默认从baseline对象获取）

    Returns:
        保存的文件路径
    """
    doc_id = doctor_id or baseline.doctor_id
    output_path = Path(output_dir)
    doctor_dir = output_path / doc_id
    doctor_dir.mkdir(parents=True, exist_ok=True)

    # 获取最新版本号
    latest_version = get_latest_version(doc_id, output_dir)
    new_version = latest_version + 1

    file_path = doctor_dir / f"v{new_version}.json"

    # 添加创建时间和版本元数据
    baseline_dict = baseline_to_dict(baseline)
    baseline_dict['version'] = new_version
    baseline_dict['created_time'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(baseline_dict, f, indent=2, ensure_ascii=False)
    except Exception as e:
        raise BaselineSaveError(f"保存基线失败: {e}")

    return str(file_path)


def update_baseline(
    df: pd.DataFrame,
    doctor_id: str,
    baseline_dir: str = "./baselines",
    timestamp_col: str = "timestamp",
    char_col: Optional[str] = None,
    gap_threshold_minutes: int = 30,
    sliding_window_size: int = 100
) -> Tuple[BaselineStats, bool]:
    """用新数据更新已有基线（滑动窗口方式）

    Args:
        df: 新时间戳数据
        doctor_id: 医生ID
        baseline_dir: 基线文件目录
        timestamp_col: 时间戳列名
        char_col: 字符数列名
        gap_threshold_minutes: 窗口间隔阈值
        sliding_window_size: 滑动窗口保留的历史样本数

    Returns:
        (更新后的基线, 是否成功更新)
    """
    # 提取新数据的特征
    df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)
    new_features_list, _ = extract_features_per_session(
        df_sorted, doctor_id, timestamp_col, char_col, gap_threshold_minutes
    )

    if len(new_features_list) == 0:
        return None, False

    # 计算最后更新时间（数据中最大时间戳）
    last_ts = df_sorted[timestamp_col].max()
    last_update_time = last_ts.strftime('%Y-%m-%d %H:%M:%S') if pd.notna(last_ts) else None

    # 尝试加载历史基线
    latest_version = get_latest_version(doctor_id, baseline_dir)

    if latest_version > 0:
        # 加载最新版本的特征历史
        doctor_dir = Path(baseline_dir) / doctor_id
        latest_file = doctor_dir / f"v{latest_version}.json"

        try:
            with open(latest_file, 'r', encoding='utf-8') as f:
                old_data = json.load(f)

            # 使用滑动窗口合并历史特征和新特征
            # 这里简化处理：只用新数据更新基线，但保留版本历史
            # 真实场景中可以从历史版本重建特征序列
            old_sample_count = old_data.get('sample_count', 0)

            # 简单滑动窗口：混合新旧样本
            # 新基线 = (旧基线 * min(旧样本数, 滑动窗口) + 新样本) / (min(旧样本数, 滑动窗口) + 新样本数)
            # 这种方式让新数据逐渐替代旧数据，但保留一定的历史上下文

            new_baseline = fit_baseline(new_features_list, doctor_id, last_update_time)

            # 如果有旧数据，进行加权混合
            if old_sample_count > 0:
                blended_baseline = _blend_baselines(
                    old_data, new_baseline, min(old_sample_count, sliding_window_size), len(new_features_list)
                )
                blended_baseline.last_update_time = last_update_time
                return blended_baseline, True
            else:
                return new_baseline, True

        except Exception:
            # 加载失败，构建新基线
            new_baseline = fit_baseline(new_features_list, doctor_id, last_update_time)
            return new_baseline, True
    else:
        # 没有历史基线，构建新基线
        new_baseline = fit_baseline(new_features_list, doctor_id, last_update_time)
        return new_baseline, True


def _blend_baselines(
    old_data: Dict,
    new_baseline: BaselineStats,
    old_weight: int,
    new_weight: int
) -> BaselineStats:
    """混合新旧基线（滑动窗口思想）

    Args:
        old_data: 旧基线数据字典
        new_baseline: 新基线对象
        old_weight: 旧样本权重
        new_weight: 新样本权重

    Returns:
        混合后的BaselineStats对象
    """
    total_weight = old_weight + new_weight
    if total_weight == 0:
        return new_baseline

    blended_means = {}
    blended_stds = {}

    for field in BASELINE_FEATURE_FIELDS:
        old_mean = old_data.get('feature_means', {}).get(field, 0.0)
        new_mean = new_baseline.feature_means.get(field, 0.0)
        blended_means[field] = (old_mean * old_weight + new_mean * new_weight) / total_weight

        old_std = old_data.get('feature_stds', {}).get(field, 0.0)
        new_std = new_baseline.feature_stds.get(field, 0.0)
        # 标准差混合（简化处理）
        blended_stds[field] = (old_std * old_weight + new_std * new_weight) / total_weight

    # 计算变异系数
    blended_cvs = {}
    for field in BASELINE_FEATURE_FIELDS:
        mean_val = blended_means.get(field, 0.0)
        std_val = blended_stds.get(field, 0.0)
        blended_cvs[field] = abs(std_val / mean_val) if mean_val != 0 else 0.0

    # 分布类型取新的
    blended_distributions = new_baseline.feature_distributions

    return BaselineStats(
        doctor_id=new_baseline.doctor_id,
        feature_means=blended_means,
        feature_stds=blended_stds,
        feature_cvs=blended_cvs,
        feature_distributions=blended_distributions,
        sample_count=old_weight + new_weight,
        overall_writing_speed=blended_means.get('writing_speed', 0.0),
        overall_night_ratio=blended_means.get('night_writing_ratio', 0.0)
    )


def baseline_versioning(
    baseline_dir: str = "./baselines"
) -> Dict[str, List[int]]:
    """获取所有医生的基线版本信息

    Args:
        baseline_dir: 基线文件目录

    Returns:
        医生ID到版本列表的映射
    """
    baselines_path = Path(baseline_dir)

    if not baselines_path.exists():
        return {}

    versions = {}

    # 扫描新版格式
    for doctor_dir in baselines_path.iterdir():
        if doctor_dir.is_dir():
            doctor_id = doctor_dir.name
            doctor_versions = []
            for vf in doctor_dir.glob("v*.json"):
                try:
                    v = int(vf.stem[1:])
                    doctor_versions.append(v)
                except ValueError:
                    continue
            if doctor_versions:
                versions[doctor_id] = sorted(doctor_versions)

    # 扫描旧版格式
    for file_path in baselines_path.glob("*_baseline.json"):
        if file_path.parent != baselines_path:
            continue
        doctor_id = file_path.stem.replace('_baseline', '')
        if doctor_id not in versions:
            versions[doctor_id] = ['legacy']

    return versions

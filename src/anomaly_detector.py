"""异常行为识别模块 - 基于变点和基线偏离综合判断异常行为"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from .rhythm_features import RhythmFeatures, extract_features_per_session
from .change_point import ChangePoint, ChangePointResult, ChangeType
from .baseline import BaselineStats, BaselineComparison, compare_to_baseline


class AnomalyType(Enum):
    """异常类型枚举"""
    RUSH_WRITING = "rush_writing"         # 突击补写
    GHOST_WRITING = "ghost_writing"     # 代写
    BACKDATING = "backdating"           # 倒填
    CONTINUITY_BREAK = "continuity_break"  # 连续性中断
    NONE = "none"


class Severity(Enum):
    """异常严重程度"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class AnomalyEvent:
    """单个异常事件"""
    anomaly_type: AnomalyType
    severity: Severity
    timestamp: pd.Timestamp
    description: str
    evidence: Dict
    score_contribution: float  # 对总分的贡献


@dataclass
class AnomalyDetectionResult:
    """异常检测结果"""
    doctor_id: str
    anomalies: List[AnomalyEvent]
    total_score: float
    has_rush_writing: bool
    has_ghost_writing: bool
    has_backdating: bool
    has_continuity_break: bool
    rush_writing_count: int
    ghost_writing_count: int
    backdating_count: int
    continuity_break_count: int


# 阈值参数
DEFAULT_Z_THRESHOLD = 3.0           # z-score阈值，超过此值视为异常
DEFAULT_RUSH_NIGHT_RATIO = 0.3      # 夜间书写比例阈值（超过此值视为夜间书写）
DEFAULT_SPEED_ACCEL_THRESHOLD = 1.5  # 加速比阈值（超过此值视为加速）
DEFAULT_LONG_PAUSE_SECONDS = 1800   # 长时间停顿阈值（30分钟）
DEFAULT_ANOMALY_SCORE_THRESHOLD = 50  # 异常总分阈值


def is_night_timestamp(ts: pd.Timestamp) -> bool:
    """判断时间戳是否在夜间时段（22:00-06:00）"""
    hour = ts.hour
    return hour >= 22 or hour < 6


def detect_rush_writing(
    features_list: List[RhythmFeatures],
    change_point_result: ChangePointResult,
    night_ratio_threshold: float = DEFAULT_RUSH_NIGHT_RATIO,
    speed_accel_threshold: float = DEFAULT_SPEED_ACCEL_THRESHOLD
) -> List[AnomalyEvent]:
    """检测突击补写行为

    突击补写特征：
    - 夜间书写比例较高
    - 存在变点（尤其是加速变点）
    - 书写速度异常加快

    Args:
        features_list: 节奏特征列表
        change_point_result: 变点检测结果
        night_ratio_threshold: 夜间比例阈值
        speed_accel_threshold: 加速比阈值

    Returns:
        AnomalyEvent列表
    """
    anomalies = []

    # 检查夜间书写比例
    high_night_windows = [
        f for f in features_list
        if f.night_writing_ratio >= night_ratio_threshold
    ]

    if not high_night_windows:
        return anomalies

    # 检查加速变点
    acceleration_points = [
        cp for cp in change_point_result.change_points
        if cp.change_type == ChangeType.ACCELERATION and cp.is_significant
    ]

    # 如果夜间书写 + 加速变点 → 疑似突击补写
    for window in high_night_windows:
        # 计算该窗口前后的速度变化
        window_start = window.start_time
        window_end = window.end_time

        # 找与该窗口相关的加速变点
        related_accels = [
            cp for cp in acceleration_points
            if cp.timestamp and window_start <= cp.timestamp <= window_end
        ]

        if related_accels:
            for cp in related_accels:
                severity = Severity.HIGH if cp.confidence > 0.7 else Severity.MEDIUM

                anomaly = AnomalyEvent(
                    anomaly_type=AnomalyType.RUSH_WRITING,
                    severity=severity,
                    timestamp=cp.timestamp,
                    description=f"在{cp.timestamp.strftime('%Y-%m-%d %H:%M')}发现突击补写迹象："
                                f"夜间书写比例{window.night_writing_ratio:.1%}，"
                                f"书写速度突然加快（加速比{cp.speed_ratio:.2f}）",
                    evidence={
                        'window_id': window.window_id,
                        'night_writing_ratio': window.night_writing_ratio,
                        'speed_ratio': cp.speed_ratio,
                        'confidence': cp.confidence
                    },
                    score_contribution=30.0 if severity == Severity.HIGH else 20.0
                )
                anomalies.append(anomaly)
        else:
            # 仅有夜间书写但无明显加速，仍作为轻度异常
            anomaly = AnomalyEvent(
                anomaly_type=AnomalyType.RUSH_WRITING,
                severity=Severity.LOW,
                timestamp=window.start_time,
                description=f"在{window.start_time.strftime('%Y-%m-%d %H:%M')}发现较高夜间书写比例："
                            f"{window.night_writing_ratio:.1%}",
                evidence={
                    'window_id': window.window_id,
                    'night_writing_ratio': window.night_writing_ratio,
                },
                score_contribution=10.0
            )
            anomalies.append(anomaly)

    return anomalies


def detect_ghost_writing(
    features_list: List[RhythmFeatures],
    baseline: Optional[BaselineStats],
    z_threshold: float = DEFAULT_Z_THRESHOLD
) -> List[AnomalyEvent]:
    """检测代写行为

    代写特征：
    - 节奏特征完全偏离个人基线
    - z-score超过阈值
    - 多个维度同时异常

    Args:
        features_list: 节奏特征列表
        baseline: 基线对象（如果为None则无法检测代写）
        z_threshold: z-score阈值

    Returns:
        AnomalyEvent列表
    """
    anomalies = []

    if baseline is None:
        return anomalies

    # 对每个窗口与基线比对
    for features in features_list:
        comparison = compare_to_baseline(features, baseline, z_threshold)

        # 计算异常维度数量
        anomaly_dim_count = len(comparison.anomaly_dimensions)
        max_z = comparison.max_z_score

        if anomaly_dim_count >= 3 and max_z > z_threshold:
            # 多维度异常 → 疑似代写
            severity = Severity.CRITICAL if anomaly_dim_count >= 5 else Severity.HIGH

            anomaly = AnomalyEvent(
                anomaly_type=AnomalyType.GHOST_WRITING,
                severity=severity,
                timestamp=features.start_time,
                description=f"在{features.start_time.strftime('%Y-%m-%d %H:%M')}的书写窗口发现"
                            f"多维度节奏异常（{anomaly_dim_count}个维度z-score超标），"
                            f"最大z-score={max_z:.2f}，可能存在代写行为",
                evidence={
                    'window_id': features.window_id,
                    'anomaly_dimensions': comparison.anomaly_dimensions,
                    'feature_z_scores': comparison.feature_z_scores,
                    'max_z_score': max_z,
                    'anomaly_dim_count': anomaly_dim_count
                },
                score_contribution=35.0 if severity == Severity.CRITICAL else 25.0
            )
            anomalies.append(anomaly)

    return anomalies


def detect_backdating(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    patient_id_col: str = "patient_id"
) -> List[AnomalyEvent]:
    """检测倒填行为 - 向量化版本

    倒填特征：
    - 时间戳逻辑矛盾（同一次会话中后一个事件早于前一个）
    - 事件时间顺序与实际顺序不符

    注意：检查原始记录顺序中的时间戳矛盾，而非排序后的顺序。
    倒填是指记录创建时的时间戳顺序与实际事件发生顺序不符。

    Args:
        df: 时间戳数据（按记录创建顺序）
        timestamp_col: 时间戳列名
        patient_id_col: 患者ID列名

    Returns:
        AnomalyEvent列表
    """
    anomalies = []

    if len(df) < 2:
        return anomalies

    # 使用原始顺序检查，不排序
    timestamps = df[timestamp_col]
    patient_ids = df[patient_id_col] if patient_id_col in df.columns else None

    # 向量化检测时间戳倒退
    timestamps_values = timestamps.values
    n = len(timestamps_values)

    # 比较相邻时间戳：curr < prev 表示时间倒退
    # timestamps[1:] < timestamps[:-1] gives us boolean array
    if n > 1:
        is_backdated = timestamps_values[1:] < timestamps_values[:-1]

        # 获取倒退的索引
        backdated_indices = np.where(is_backdated)[0] + 1  # +1因为我们比较的是i和i-1

        for i in backdated_indices:
            prev_ts = timestamps.iloc[i - 1]
            curr_ts = timestamps.iloc[i]
            patient_info = f"，患者ID={patient_ids.iloc[i]}" if patient_ids is not None else ""

            anomaly = AnomalyEvent(
                anomaly_type=AnomalyType.BACKDATING,
                severity=Severity.HIGH,
                timestamp=curr_ts,
                description=f"发现时间戳逻辑矛盾："
                            f"第{i+1}条记录时间{curr_ts.strftime('%Y-%m-%d %H:%M:%S')}"
                            f"早于前一条记录时间{prev_ts.strftime('%Y-%m-%d %H:%M:%S')}"
                            f"{patient_info}，疑似倒填",
                evidence={
                    'current_timestamp': curr_ts.isoformat(),
                    'previous_timestamp': prev_ts.isoformat(),
                    'time_gap_seconds': (curr_ts - prev_ts).total_seconds(),
                    'row_index': i
                },
                score_contribution=40.0
            )
            anomalies.append(anomaly)

    # 按患者分组检测时间矛盾（原始顺序）
    if patient_id_col in df.columns and patient_ids is not None:
        # 对每个患者分组使用向量化检测
        for patient_id, group in df.groupby(patient_id_col, sort=False):  # 不排序，保持原始顺序
            if len(group) < 2:
                continue

            patient_timestamps = group[timestamp_col].values
            group_size = len(patient_timestamps)

            if group_size > 1:
                # 向量化检测患者组内的时间倒退
                patient_backdated = patient_timestamps[1:] < patient_timestamps[:-1]
                patient_backdated_indices = np.where(patient_backdated)[0] + 1

                for idx in patient_backdated_indices:
                    prev_ts = pd.Timestamp(patient_timestamps[idx - 1])
                    curr_ts = pd.Timestamp(patient_timestamps[idx])

                    anomaly = AnomalyEvent(
                        anomaly_type=AnomalyType.BACKDATING,
                        severity=Severity.MEDIUM,
                        timestamp=curr_ts,
                        description=f"患者{patient_id}的记录存在时间矛盾："
                                    f"后一条记录时间早于前一条，疑似倒填",
                        evidence={
                            'patient_id': patient_id,
                            'current_timestamp': curr_ts.isoformat(),
                            'previous_timestamp': prev_ts.isoformat(),
                            'time_gap_seconds': abs((curr_ts - prev_ts).total_seconds())
                        },
                        score_contribution=25.0
                    )
                    anomalies.append(anomaly)

    return anomalies


def detect_continuity_break(
    features_list: List[RhythmFeatures],
    change_point_result: ChangePointResult,
    long_pause_seconds: float = DEFAULT_LONG_PAUSE_SECONDS
) -> List[AnomalyEvent]:
    """检测书写连续性中断

    连续性中断特征：
    - 长时间停顿后突然加速
    - 变点类型为INTERRUPTION后紧跟ACCELERATION

    Args:
        features_list: 节奏特征列表
        change_point_result: 变点检测结果
        long_pause_seconds: 长时间停顿阈值（秒）

    Returns:
        AnomalyEvent列表
    """
    anomalies = []

    if not features_list:
        return anomalies

    # 检查每个书写窗口内的连续性
    for features in features_list:
        # 检测长时间停顿
        if features.max_inter_event_time > long_pause_seconds:
            # 计算停顿后是否加速
            window_max_pause = features.max_inter_event_time
            window_speed = features.writing_speed

            # 找与该窗口相关的变点
            window_start = features.start_time
            window_end = features.end_time

            related_points = [
                cp for cp in change_point_result.change_points
                if cp.timestamp and window_start <= cp.timestamp <= window_end
            ]

            has_accel_after_pause = any(
                cp.change_type == ChangeType.ACCELERATION
                for cp in related_points
            )

            if has_accel_after_pause:
                severity = Severity.MEDIUM

                anomaly = AnomalyEvent(
                    anomaly_type=AnomalyType.CONTINUITY_BREAK,
                    severity=severity,
                    timestamp=features.start_time,
                    description=f"在{features.start_time.strftime('%Y-%m-%d %H:%M')}发现连续性中断："
                                f"最长停顿{window_max_pause/60:.1f}分钟后书写突然加速",
                    evidence={
                        'window_id': features.window_id,
                        'max_pause_seconds': window_max_pause,
                        'writing_speed': window_speed,
                        'change_points_count': len(related_points)
                    },
                    score_contribution=20.0
                )
                anomalies.append(anomaly)

    # 检查变点序列中的"中断-加速"模式
    significant_points = change_point_result.significant_points
    for i in range(len(significant_points) - 1):
        curr_cp = significant_points[i]
        next_cp = significant_points[i + 1]

        # 检查是否中断后紧跟加速（时间上接近）
        if (curr_cp.change_type == ChangeType.INTERRUPTION and
            next_cp.change_type == ChangeType.ACCELERATION):

            time_gap = (next_cp.timestamp - curr_cp.timestamp).total_seconds() if curr_cp.timestamp and next_cp.timestamp else float('inf')

            # 如果间隔在合理范围内（<2小时），认为是连续性中断
            if time_gap < 7200:  # 2小时
                severity = Severity.HIGH if curr_cp.confidence > 0.6 else Severity.MEDIUM

                anomaly = AnomalyEvent(
                    anomaly_type=AnomalyType.CONTINUITY_BREAK,
                    severity=severity,
                    timestamp=curr_cp.timestamp,
                    description=f"在{curr_cp.timestamp.strftime('%Y-%m-%d %H:%M')}发现连续性中断："
                                f"长时间停顿后{int(time_gap/60)}分钟内出现加速书写",
                    evidence={
                        'interruption_timestamp': curr_cp.timestamp.isoformat(),
                        'acceleration_timestamp': next_cp.timestamp.isoformat(),
                        'time_gap_minutes': time_gap / 60,
                        'interruption_confidence': curr_cp.confidence,
                        'acceleration_confidence': next_cp.confidence
                    },
                    score_contribution=25.0 if severity == Severity.HIGH else 15.0
                )
                anomalies.append(anomaly)

    return anomalies


def compute_anomaly_score(
    anomalies: List[AnomalyEvent],
    baseline_comparison: Optional[BaselineComparison] = None,
    max_score: float = 100.0
) -> Tuple[float, Dict[str, float]]:
    """综合以上检测，计算0-100的异常总分

    Args:
        anomalies: AnomalyEvent列表
        baseline_comparison: 基线比对结果（可选）
        max_score: 分数上限

    Returns:
        (总分, 各类型得分明细)
    """
    if not anomalies:
        return 0.0, {}

    # 按类型分组累加分数
    type_scores: Dict[str, float] = {
        AnomalyType.RUSH_WRITING.value: 0.0,
        AnomalyType.GHOST_WRITING.value: 0.0,
        AnomalyType.BACKDATING.value: 0.0,
        AnomalyType.CONTINUITY_BREAK.value: 0.0
    }

    for anomaly in anomalies:
        type_scores[anomaly.anomaly_type.value] += anomaly.score_contribution

    # 基础总分（累加所有异常贡献）
    base_score = sum(anomaly.score_contribution for anomaly in anomalies)

    # 如果有基线比对结果，加入基线偏离分数
    if baseline_comparison:
        base_score += baseline_comparison.overall_anomaly_score * 0.3  # 基线权重30%

    # 严重程度加权
    severity_multiplier = 1.0
    critical_count = sum(1 for a in anomalies if a.severity == Severity.CRITICAL)
    high_count = sum(1 for a in anomalies if a.severity == Severity.HIGH)

    if critical_count > 0:
        severity_multiplier = 1.5
    elif high_count >= 3:
        severity_multiplier = 1.3
    elif high_count >= 2:
        severity_multiplier = 1.2

    total_score = base_score * severity_multiplier

    # 限制在0-100
    total_score = min(max_score, total_score)

    # 四舍五入
    total_score = round(total_score, 1)

    return total_score, type_scores


def detect_all_anomalies(
    df: pd.DataFrame,
    doctor_id: str,
    baseline: Optional[BaselineStats] = None,
    features_list: Optional[List[RhythmFeatures]] = None,
    change_point_result: Optional[ChangePointResult] = None,
    timestamp_col: str = "timestamp",
    patient_id_col: str = "patient_id",
    char_col: Optional[str] = None,
    gap_threshold_minutes: int = 30,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    night_ratio_threshold: float = DEFAULT_RUSH_NIGHT_RATIO,
    long_pause_seconds: float = DEFAULT_LONG_PAUSE_SECONDS
) -> AnomalyDetectionResult:
    """完整的异常检测流程

    Args:
        df: 时间戳数据
        doctor_id: 医生ID
        baseline: 基线对象
        features_list: 节奏特征列表（如果为None则自动提取）
        change_point_result: 变点检测结果（如果为None则自动检测）
        timestamp_col: 时间戳列名
        patient_id_col: 患者ID列名
        char_col: 字符数列名
        gap_threshold_minutes: 窗口间隔阈值
        z_threshold: z-score阈值
        night_ratio_threshold: 夜间比例阈值
        long_pause_seconds: 长时间停顿阈值

    Returns:
        AnomalyDetectionResult对象
    """
    all_anomalies: List[AnomalyEvent] = []

    # 1. 提取节奏特征（如果未提供）
    if features_list is None:
        df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)
        features_list, _ = extract_features_per_session(
            df_sorted, doctor_id, timestamp_col, char_col, gap_threshold_minutes
        )

    # 2. 变点检测（如果未提供）
    if change_point_result is None and len(df) > 0:
        from .change_point import detect_and_analyze_change_points
        df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)
        change_point_result = detect_and_analyze_change_points(
            df_sorted, timestamp_col, signal_col="writing_speed"
        )

    # 3. 突击补写检测
    if features_list and change_point_result:
        rush_anomalies = detect_rush_writing(
            features_list, change_point_result, night_ratio_threshold
        )
        all_anomalies.extend(rush_anomalies)

    # 4. 代写检测
    if features_list and baseline:
        ghost_anomalies = detect_ghost_writing(features_list, baseline, z_threshold)
        all_anomalies.extend(ghost_anomalies)

    # 5. 倒填检测
    backdate_anomalies = detect_backdating(df, timestamp_col, patient_id_col)
    all_anomalies.extend(backdate_anomalies)

    # 6. 连续性中断检测
    if features_list and change_point_result:
        continuity_anomalies = detect_continuity_break(
            features_list, change_point_result, long_pause_seconds
        )
        all_anomalies.extend(continuity_anomalies)

    # 7. 计算总分
    # 获取基线比对结果（如有）
    baseline_comparison = None
    if features_list and baseline and len(features_list) > 0:
        baseline_comparison = compare_to_baseline(features_list[0], baseline, z_threshold)

    total_score, type_scores = compute_anomaly_score(all_anomalies, baseline_comparison)

    # 8. 统计各类型异常数量
    rush_count = sum(1 for a in all_anomalies if a.anomaly_type == AnomalyType.RUSH_WRITING)
    ghost_count = sum(1 for a in all_anomalies if a.anomaly_type == AnomalyType.GHOST_WRITING)
    backdate_count = sum(1 for a in all_anomalies if a.anomaly_type == AnomalyType.BACKDATING)
    continuity_count = sum(1 for a in all_anomalies if a.anomaly_type == AnomalyType.CONTINUITY_BREAK)

    return AnomalyDetectionResult(
        doctor_id=doctor_id,
        anomalies=all_anomalies,
        total_score=total_score,
        has_rush_writing=rush_count > 0,
        has_ghost_writing=ghost_count > 0,
        has_backdating=backdate_count > 0,
        has_continuity_break=continuity_count > 0,
        rush_writing_count=rush_count,
        ghost_writing_count=ghost_count,
        backdating_count=backdate_count,
        continuity_break_count=continuity_count
    )


def anomaly_detection_result_to_dict(result: AnomalyDetectionResult) -> Dict:
    """将AnomalyDetectionResult转换为字典（用于JSON序列化）"""
    return {
        'doctor_id': result.doctor_id,
        'total_score': result.total_score,
        'has_rush_writing': result.has_rush_writing,
        'has_ghost_writing': result.has_ghost_writing,
        'has_backdating': result.has_backdating,
        'has_continuity_break': result.has_continuity_break,
        'anomaly_counts': {
            'rush_writing': result.rush_writing_count,
            'ghost_writing': result.ghost_writing_count,
            'backdating': result.backdating_count,
            'continuity_break': result.continuity_break_count
        },
        'anomalies': [
            {
                'type': a.anomaly_type.value,
                'severity': a.severity.value,
                'timestamp': a.timestamp.isoformat() if a.timestamp else None,
                'description': a.description,
                'evidence': a.evidence,
                'score_contribution': a.score_contribution
            }
            for a in result.anomalies
        ]
    }

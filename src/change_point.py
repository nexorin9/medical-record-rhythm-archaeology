"""变点检测模块 - 用ruptures库检测书写节奏变点"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

import ruptures as rpt
from sklearn.cluster import DBSCAN


class ChangeType(Enum):
    """变点类型枚举"""
    ACCELERATION = "acceleration"   # 加速：突然变快
    DECELERATION = "deceleration"   # 减速：突然变慢
    INTERRUPTION = "interruption"   # 中断：长时间停顿后继续
    UNKNOWN = "unknown"


@dataclass
class ChangePoint:
    """变点信息"""
    index: int                      # 变点在时间序列中的索引
    timestamp: pd.Timestamp         # 变点对应的时间戳
    change_type: ChangeType          # 变点类型
    confidence: float                # 变点置信度 (0-1)
    before_mean_interval: float      # 变点前平均间隔（秒）
    after_mean_interval: float       # 变点后平均间隔（秒）
    interval_ratio: float            # 前后间隔比值（after/before）
    speed_ratio: float              # 速度比值（after/before）
    is_significant: bool            # 是否为显著变点（过滤后）
    cluster_id: int                 # 所属变点簇ID（-1表示无聚类）


@dataclass
class ChangePointResult:
    """变点检测结果"""
    change_points: List[ChangePoint]  # 检测到的所有变点
    significant_points: List[ChangePoint]  # 显著变点（过滤后）
    cluster_info: Dict[int, List[int]]  # 聚类信息：cluster_id -> [point_indices]
    total_points: int
    change_type_counts: Dict[str, int]  # 各类型变点数量统计


# 默认参数
DEFAULT_PELT_PEN = 3.0  # PELT惩罚参数
DEFAULT_MIN_WINDOW = 5   # 最小窗口大小
DEFAULT_CLUSTER_EPS = 3  # DBSCAN聚类邻域半径（变点索引单位）


def detect_change_points(
    signals: np.ndarray,
    timestamps: pd.Series,
    pen: float = DEFAULT_PELT_PEN,
    min_window: int = DEFAULT_MIN_WINDOW,
    model: str = "rbf"
) -> List[int]:
    """用ruptures.Pelt做变点检测

    Args:
        signals: 一维信号数组（如书写速度序列）
        timestamps: 对应的时间戳Series
        pen: 惩罚参数（值越大，变点越少）
        min_window: 最小窗口大小
        model: 代价函数模型 ('rbf', 'linear', 'normal')

    Returns:
        变点索引列表
    """
    if len(signals) < min_window * 2:
        return []

    try:
        # 使用PELT算法
        algo = rpt.Pelt(model=model, min_size=min_window).fit(signals)
        # penalty值越大，变点越少（更保守）
        change_indices = algo.predict(pen=pen)
    except Exception:
        return []

    # 移除最后一个索引（ruptures返回的最后一个通常是序列末尾）
    if change_indices and change_indices[-1] >= len(signals):
        change_indices = [idx for idx in change_indices if idx < len(signals)]

    return change_indices


def filter_significant_changes(
    change_indices: List[int],
    signals: np.ndarray,
    timestamps: pd.Series,
    window_size: int = 3
) -> List[int]:
    """过滤窗口内密集变点，只保留显著变点

    Args:
        change_indices: 所有变点索引
        signals: 信号数组
        timestamps: 时间戳
        window_size: 窗口大小，在此范围内的密集变点只保留最显著的

    Returns:
        显著变点索引列表
    """
    if not change_indices:
        return []

    if len(change_indices) == 1:
        return change_indices

    significant_indices = []
    change_indices_sorted = sorted(change_indices)

    i = 0
    while i < len(change_indices_sorted):
        current_idx = change_indices_sorted[i]

        # 找出window_size范围内的所有相邻变点
        cluster_start = i
        cluster_end = i
        for j in range(i + 1, len(change_indices_sorted)):
            if change_indices_sorted[j] - change_indices_sorted[j - 1] <= window_size:
                cluster_end = j
            else:
                break

        # 如果只有一个变点，直接保留
        if cluster_start == cluster_end:
            significant_indices.append(current_idx)
            i = cluster_end + 1
            continue

        # 多个密集变点：计算每个变点的"显著度"（信号变化幅度）
        cluster_indices = change_indices_sorted[cluster_start:cluster_end + 1]
        significance_scores = []

        for idx in cluster_indices:
            if idx == 0 or idx >= len(signals) - 1:
                score = 0.0
            else:
                # 计算信号变化幅度作为显著度
                before_val = np.mean(signals[max(0, idx - 2):idx])
                after_val = np.mean(signals[idx:min(len(signals), idx + 3)])
                score = abs(after_val - before_val) / (abs(before_val) + 1e-6)
            significance_scores.append((idx, score))

        # 选择最显著的变点
        best_idx, _ = max(significance_scores, key=lambda x: x[1])
        significant_indices.append(best_idx)

        i = cluster_end + 1

    return sorted(list(set(significant_indices)))


def classify_change_type(
    change_idx: int,
    signals: np.ndarray,
    timestamps: pd.Series,
    window_size: int = 3
) -> Tuple[ChangeType, float, float]:
    """判断变点类型（加速/减速/中断）

    Args:
        change_idx: 变点索引
        signals: 信号数组（可以是writing_speed或inter-event-time）
        timestamps: 时间戳Series
        window_size: 用于计算均值的前后窗口大小

    Returns:
        (change_type, confidence, ratio)
        - 若信号为writing_speed（越大越快）：ratio > 1.2为加速，< 0.8为减速，接近0为中断
        - 若信号为inter-event-time（越大越慢）：ratio < 0.8为加速，> 1.2为减速，> 3为中断
    """
    if change_idx < window_size or change_idx >= len(signals) - window_size:
        return ChangeType.UNKNOWN, 0.0, 1.0

    # 计算变点前后的信号均值
    before_window = signals[max(0, change_idx - window_size):change_idx]
    after_window = signals[change_idx:min(len(signals), change_idx + window_size)]

    if len(before_window) == 0 or len(after_window) == 0:
        return ChangeType.UNKNOWN, 0.0, 1.0

    before_mean = np.mean(before_window)
    after_mean = np.mean(after_window)

    if before_mean == 0 and after_mean == 0:
        return ChangeType.UNKNOWN, 0.0, 1.0

    # 计算比值（after/before）
    ratio = after_mean / before_mean if before_mean != 0 else 1.0

    # 计算置信度（基于变化的幅度）
    change_magnitude = abs(after_mean - before_mean)
    max_val = max(abs(before_mean), abs(after_mean), 1e-6)
    confidence = min(1.0, change_magnitude / max_val)

    # 判断类型（基于writing_speed语义：值越大越快）
    # 加速：速度突然变快 → ratio > 1.2（变快超过20%）
    # 减速：速度突然变慢 → ratio < 0.8（变慢超过20%）
    # 中断：速度接近零（长时间停顿）
    if before_mean > 0 and after_mean < before_mean * 0.1:
        # 速度突然降到接近零 → 中断
        return ChangeType.INTERRUPTION, confidence, ratio
    elif ratio > 1.2:
        return ChangeType.ACCELERATION, confidence, ratio
    elif ratio < 0.8:
        return ChangeType.DECELERATION, confidence, ratio
    else:
        return ChangeType.UNKNOWN, confidence, ratio


def extract_change_point_features(
    change_idx: int,
    signals: np.ndarray,
    timestamps: pd.Series,
    window_size: int = 3
) -> Dict[str, float]:
    """提取每个变点的前后节奏特征对比

    Args:
        change_idx: 变点索引
        signals: 信号数组
        timestamps: 时间戳Series
        window_size: 用于计算的前后窗口大小

    Returns:
        包含变点特征的字典
    """
    features = {
        'change_index': change_idx,
        'timestamp': timestamps.iloc[change_idx] if change_idx < len(timestamps) else None,
        'before_mean': 0.0,
        'after_mean': 0.0,
        'before_std': 0.0,
        'after_std': 0.0,
        'interval_ratio': 1.0,
        'change_magnitude': 0.0,
    }

    if change_idx < window_size or change_idx >= len(signals) - window_size:
        return features

    before_window = signals[max(0, change_idx - window_size):change_idx]
    after_window = signals[change_idx:min(len(signals), change_idx + window_size)]

    if len(before_window) > 0:
        features['before_mean'] = float(np.mean(before_window))
        if len(before_window) > 1:
            features['before_std'] = float(np.std(before_window))

    if len(after_window) > 0:
        features['after_mean'] = float(np.mean(after_window))
        if len(after_window) > 1:
            features['after_std'] = float(np.std(after_window))

    if features['before_mean'] != 0:
        features['interval_ratio'] = features['after_mean'] / features['before_mean']

    features['change_magnitude'] = abs(features['after_mean'] - features['before_mean'])

    return features


def find_change_clusters(
    change_indices: List[int],
    eps: int = DEFAULT_CLUSTER_EPS,
    min_samples: int = 1
) -> Tuple[np.ndarray, Dict[int, List[int]]]:
    """用DBSCAN聚类相邻变点，处理变点密度

    Args:
        change_indices: 变点索引列表
        eps: DBSCAN邻域半径（索引单位）
        min_samples: 最小样本数

    Returns:
        (cluster_labels, cluster_info): 聚类标签和每个簇的变点索引列表
    """
    if not change_indices:
        return np.array([]), {}

    if len(change_indices) == 1:
        return np.array([0]), {0: change_indices}

    # 转换为2D数组用于DBSCAN
    X = np.array(change_indices).reshape(-1, 1)

    # DBSCAN聚类
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    labels = clustering.labels_

    # 构建聚类信息
    cluster_info: Dict[int, List[int]] = {}
    for i, label in enumerate(labels):
        if label not in cluster_info:
            cluster_info[label] = []
        cluster_info[label].append(change_indices[i])

    return labels, cluster_info


def detect_and_analyze_change_points(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    signal_col: str = "writing_speed",
    pen: float = DEFAULT_PELT_PEN,
    min_window: int = DEFAULT_MIN_WINDOW,
    cluster_eps: int = DEFAULT_CLUSTER_EPS
) -> ChangePointResult:
    """完整的变点检测和分析流程

    Args:
        df: DataFrame（需包含时间戳和信号列）
        timestamp_col: 时间戳列名
        signal_col: 信号列名（如writing_speed）
        pen: PELT惩罚参数
        min_window: 最小窗口大小
        cluster_eps: DBSCAN聚类邻域半径

    Returns:
        ChangePointResult对象
    """
    if len(df) < min_window * 2:
        return ChangePointResult(
            change_points=[],
            significant_points=[],
            cluster_info={},
            total_points=0,
            change_type_counts={'acceleration': 0, 'deceleration': 0, 'interruption': 0, 'unknown': 0}
        )

    # 提取信号序列
    signals = df[signal_col].values.astype(float)
    timestamps = df[timestamp_col]

    # 处理NaN
    valid_mask = ~np.isnan(signals)
    if valid_mask.sum() < min_window * 2:
        return ChangePointResult(
            change_points=[],
            significant_points=[],
            cluster_info={},
            total_points=0,
            change_type_counts={'acceleration': 0, 'deceleration': 0, 'interruption': 0, 'unknown': 0}
        )

    # 检测变点
    all_change_indices = detect_change_points(signals, timestamps, pen, min_window)

    if not all_change_indices:
        return ChangePointResult(
            change_points=[],
            significant_points=[],
            cluster_info={},
            total_points=0,
            change_type_counts={'acceleration': 0, 'deceleration': 0, 'interruption': 0, 'unknown': 0}
        )

    # 过滤显著变点
    significant_indices = filter_significant_changes(
        all_change_indices, signals, timestamps
    )

    # 构建变点对象
    change_points: List[ChangePoint] = []
    for idx in all_change_indices:
        change_type, confidence, interval_ratio = classify_change_type(
            idx, signals, timestamps
        )

        before_mean = 0.0
        after_mean = 0.0
        if idx >= min_window and idx < len(signals) - min_window:
            before_mean = float(np.mean(signals[idx - min_window:idx]))
            after_mean = float(np.mean(signals[idx:idx + min_window]))

        speed_ratio = after_mean / before_mean if before_mean > 0 else 1.0

        cp = ChangePoint(
            index=idx,
            timestamp=timestamps.iloc[idx] if idx < len(timestamps) else None,
            change_type=change_type,
            confidence=confidence,
            before_mean_interval=before_mean,
            after_mean_interval=after_mean,
            interval_ratio=interval_ratio,
            speed_ratio=speed_ratio,
            is_significant=(idx in significant_indices),
            cluster_id=-1
        )
        change_points.append(cp)

    # 聚类
    cluster_labels, cluster_info = find_change_clusters(significant_indices, cluster_eps)

    # 更新变点的聚类ID
    for i, cp in enumerate(change_points):
        if cp.is_significant and i < len(cluster_labels):
            cp.cluster_id = int(cluster_labels[i])

    # 构建显著变点列表
    significant_points = [cp for cp in change_points if cp.is_significant]

    # 统计各类型变点数量
    type_counts = {'acceleration': 0, 'deceleration': 0, 'interruption': 0, 'unknown': 0}
    for cp in change_points:
        type_key = cp.change_type.value
        if type_key in type_counts:
            type_counts[type_key] += 1

    return ChangePointResult(
        change_points=change_points,
        significant_points=significant_points,
        cluster_info=cluster_info,
        total_points=len(change_points),
        change_type_counts=type_counts
    )


def change_point_to_dict(cp: ChangePoint) -> Dict:
    """将ChangePoint转换为字典"""
    return {
        'index': cp.index,
        'timestamp': cp.timestamp.isoformat() if cp.timestamp else None,
        'change_type': cp.change_type.value,
        'confidence': round(cp.confidence, 3),
        'before_mean_interval': round(cp.before_mean_interval, 3),
        'after_mean_interval': round(cp.after_mean_interval, 3),
        'interval_ratio': round(cp.interval_ratio, 3),
        'speed_ratio': round(cp.speed_ratio, 3),
        'is_significant': cp.is_significant,
        'cluster_id': cp.cluster_id
    }


def change_point_result_to_dict(result: ChangePointResult) -> Dict:
    """将ChangePointResult转换为字典（用于JSON序列化）"""
    return {
        'total_change_points': result.total_points,
        'significant_points_count': len(result.significant_points),
        'change_points': [change_point_to_dict(cp) for cp in result.change_points],
        'significant_points': [change_point_to_dict(cp) for cp in result.significant_points],
        'cluster_info': {str(k): v for k, v in result.cluster_info.items()},
        'change_type_counts': result.change_type_counts
    }

"""节奏特征提取模块 - 从病历书写时间戳序列中提取节奏特征"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


# 默认参数
DEFAULT_SESSION_GAP_MINUTES = 30  # 间隔超过30分钟视为新书写窗口
DEFAULT_CHAR_ESTIMATE = 100  # 默认每个事件的平均字符数（用于速度计算）


@dataclass
class RhythmFeatures:
    """单个书写窗口的节奏特征"""
    window_id: int
    start_time: pd.Timestamp
    end_time: pd.Timestamp
    duration_seconds: float
    event_count: int
    mean_inter_event_time: float  # 平均事件间隔（秒）
    std_inter_event_time: float   # 事件间隔标准差
    median_inter_event_time: float  # 事件间隔中位数
    min_inter_event_time: float   # 最小间隔
    max_inter_event_time: float   # 最大间隔
    writing_speed: float           # 书写速度（字符/秒）
    pause_frequency: float         # 停顿频率（停顿次数/总事件数）
    night_writing_ratio: float     # 夜间书写比例（22:00-06:00）
    day_writing_ratio: float       # 白天书写比例（06:00-22:00）
    inter_event_times: List[float]  # 所有间隔列表


def compute_inter_event_times(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    gap_threshold_minutes: int = DEFAULT_SESSION_GAP_MINUTES
) -> Tuple[pd.Series, List[int]]:
    """计算相邻事件的间隔时间（秒）- 向量化版本

    Args:
        df: 已按时间排序的DataFrame
        timestamp_col: 时间戳列名
        gap_threshold_minutes: 间隔阈值（分钟），超过此值标记为新窗口

    Returns:
        (inter_event_times: 相邻间隔秒数Series, window_ids: 每个事件所属窗口ID)
    """
    if len(df) < 2:
        return pd.Series([], dtype=float), []

    timestamps = df[timestamp_col].values
    inter_times = np.diff(timestamps).astype('timedelta64[s]').astype(float)

    # 计算窗口ID（间隔超过阈值则为新窗口开始）- 向量化版本
    gap_threshold_seconds = gap_threshold_minutes * 60

    # 使用向量化操作替代for循环
    # 找出间隔超过阈值的索引位置
    window_boundaries = np.where(inter_times > gap_threshold_seconds)[0]
    if len(window_boundaries) == 0:
        # 没有边界，所有事件在同一个窗口
        window_ids = [0] * len(inter_times + 1)
        return pd.Series(inter_times, name='inter_event_time'), window_ids

    # 构建窗口ID - 使用累积和向量化
    # 每个边界位置之后+1
    window_ids = np.zeros(len(inter_times) + 1, dtype=np.int32)
    for boundary_idx in window_boundaries:
        # boundary_idx 之后的每个位置窗口ID+1
        window_ids[boundary_idx + 1:] += 1

    return pd.Series(inter_times, name='inter_event_time'), window_ids.tolist()


def compute_writing_speed(
    df: pd.DataFrame,
    inter_event_times: pd.Series,
    char_col: Optional[str] = None,
    default_chars_per_event: int = DEFAULT_CHAR_ESTIMATE
) -> pd.Series:
    """计算书写速度（字符数/秒）

    Args:
        df: DataFrame（需包含event_type或其他含字符信息的列）
        inter_event_times: 事件间隔Series
        char_col: 字符数列名（如有则使用真实字符数）
        default_chars_per_event: 默认每个事件的估计字符数

    Returns:
        每个事件对应的书写速度Series
    """
    if len(df) == 0 or len(inter_event_times) == 0:
        return pd.Series(dtype=float)

    # 如果有字符数列，使用真实值；否则使用默认值
    if char_col and char_col in df.columns:
        char_counts = df[char_col].values[1:]  # 第一个事件前无间隔，无法计算速度
    else:
        char_counts = np.full(len(inter_event_times), default_chars_per_event)

    # 避免除以零
    speeds = np.divide(
        char_counts,
        inter_event_times.values,
        where=inter_event_times.values > 0,
        out=np.zeros(len(inter_event_times))
    )

    return pd.Series(speeds, name='writing_speed', index=inter_event_times.index)


def detect_writing_windows(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    gap_threshold_minutes: int = DEFAULT_SESSION_GAP_MINUTES
) -> List[Dict]:
    """将连续事件分段为书写窗口

    间隔超过阈值（默认30分钟）视为新窗口开始。

    Args:
        df: 按时间排序的DataFrame
        timestamp_col: 时间戳列名
        gap_threshold_minutes: 间隔阈值（分钟）

    Returns:
        每个窗口的字典列表，包含窗口ID、起始时间、结束时间、事件索引
    """
    if len(df) == 0:
        return []

    timestamps = df[timestamp_col]
    gap_threshold = pd.Timedelta(minutes=gap_threshold_minutes)

    windows = []
    current_window = {
        'window_id': 0,
        'start_time': timestamps.iloc[0],
        'end_time': timestamps.iloc[0],
        'start_idx': 0,
        'end_idx': 0,
        'event_indices': [0]
    }

    for i in range(1, len(timestamps)):
        current_time = timestamps.iloc[i]
        time_diff = current_time - current_window['end_time']

        if time_diff > gap_threshold:
            # 保存当前窗口，开始新窗口
            windows.append(current_window)
            current_window = {
                'window_id': len(windows),
                'start_time': current_time,
                'end_time': current_time,
                'start_idx': i,
                'end_idx': i,
                'event_indices': [i]
            }
        else:
            # 继续当前窗口
            current_window['end_time'] = current_time
            current_window['end_idx'] = i
            current_window['event_indices'].append(i)

    # 添加最后一个窗口
    windows.append(current_window)

    return windows


def compute_pause_distribution(
    inter_event_times: pd.Series,
    threshold_seconds: float = 300
) -> Dict[str, float]:
    """计算停顿位置分布（基于分位数）

    Args:
        inter_event_times: 事件间隔Series（秒）
        threshold_seconds: 停顿阈值（默认5分钟=300秒）

    Returns:
        包含各分位数和停顿统计的字典
    """
    if len(inter_event_times) == 0:
        return {
            'q25': 0.0,
            'q50': 0.0,
            'q75': 0.0,
            'q90': 0.0,
            'q95': 0.0,
            'pause_count': 0,
            'pause_ratio': 0.0,
            'mean': 0.0,
            'std': 0.0
        }

    values = inter_event_times.values
    pause_count = np.sum(values > threshold_seconds)
    pause_ratio = pause_count / len(values) if len(values) > 0 else 0

    return {
        'q25': float(np.percentile(values, 25)),
        'q50': float(np.percentile(values, 50)),
        'q75': float(np.percentile(values, 75)),
        'q90': float(np.percentile(values, 90)),
        'q95': float(np.percentile(values, 95)),
        'pause_count': int(pause_count),
        'pause_ratio': float(pause_ratio),
        'mean': float(np.mean(values)),
        'std': float(np.std(values)) if len(values) > 1 else 0.0
    }


def is_night_hour(hour: int) -> bool:
    """判断是否夜间时段（22:00-06:00）"""
    return hour >= 22 or hour < 6


def compute_night_writing_ratio(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp"
) -> float:
    """计算夜间书写比例 - 向量化版本

    Args:
        df: DataFrame
        timestamp_col: 时间戳列名

    Returns:
        夜间书写事件占比
    """
    if len(df) == 0:
        return 0.0

    # 向量化操作：直接用numpy数组判断
    hours = df[timestamp_col].dt.hour.values
    night_count = np.sum((hours >= 22) | (hours < 6))
    return night_count / len(df)


def extract_features_per_window(
    df: pd.DataFrame,
    window: Dict,
    inter_event_times: pd.Series,
    char_col: Optional[str] = None
) -> RhythmFeatures:
    """对单个书写窗口提取完整节奏特征向量

    Args:
        df: 完整DataFrame
        window: detect_writing_windows返回的窗口信息
        inter_event_times: 全局事件间隔Series
        char_col: 字符数列名

    Returns:
        RhythmFeatures对象
    """
    start_idx = window['start_idx']
    end_idx = window['end_idx']

    # 提取窗口内数据
    window_df = df.iloc[start_idx:end_idx + 1]
    window_events = window['event_indices']

    # 窗口内间隔
    if len(window_events) > 1:
        # 计算窗口内的事件间隔
        window_inter_times = []
        for i in range(len(window_events) - 1):
            idx1, idx2 = window_events[i], window_events[i + 1]
            if idx1 < len(inter_event_times) and idx2 <= len(df):
                # 从原始间隔中找到对应位置
                pass

        # 直接从inter_event_times中提取窗口对应的间隔
        # 窗口内事件数为n，则间隔数为n-1
        n_events = len(window_events)
        if n_events > 1 and len(inter_event_times) >= window_events[-1]:
            window_iet = inter_event_times.iloc[start_idx:end_idx].values
        else:
            window_iet = np.array([])
    else:
        window_iet = np.array([])

    # 基本统计
    duration = (window['end_time'] - window['start_time']).total_seconds()
    event_count = len(window_df)

    # 书写速度
    writing_speed = 0.0
    if len(window_iet) > 0 and np.sum(window_iet) > 0:
        total_chars = event_count * 100  # 估计值
        writing_speed = total_chars / np.sum(window_iet)

    # 停顿分布
    pause_dist = compute_pause_distribution(pd.Series(window_iet) if len(window_iet) > 0 else pd.Series(dtype=float))

    # 夜间比例
    night_ratio = compute_night_writing_ratio(window_df)
    day_ratio = 1.0 - night_ratio

    return RhythmFeatures(
        window_id=window['window_id'],
        start_time=window['start_time'],
        end_time=window['end_time'],
        duration_seconds=duration,
        event_count=event_count,
        mean_inter_event_time=pause_dist['mean'],
        std_inter_event_time=pause_dist['std'],
        median_inter_event_time=pause_dist['q50'],
        min_inter_event_time=float(np.min(window_iet)) if len(window_iet) > 0 else 0.0,
        max_inter_event_time=float(np.max(window_iet)) if len(window_iet) > 0 else 0.0,
        writing_speed=writing_speed,
        pause_frequency=pause_dist['pause_ratio'],
        night_writing_ratio=night_ratio,
        day_writing_ratio=day_ratio,
        inter_event_times=window_iet.tolist() if len(window_iet) > 0 else []
    )


def extract_features_per_session(
    df: pd.DataFrame,
    doctor_id: str,
    timestamp_col: str = "timestamp",
    char_col: Optional[str] = None,
    gap_threshold_minutes: int = DEFAULT_SESSION_GAP_MINUTES
) -> Tuple[List[RhythmFeatures], Dict]:
    """对医生的整个会话提取所有书写窗口的特征

    Args:
        df: 按时间排序的DataFrame
        doctor_id: 医生ID
        timestamp_col: 时间戳列名
        char_col: 字符数列名
        gap_threshold_minutes: 窗口间隔阈值

    Returns:
        (features_list: RhythmFeatures列表, summary: 汇总统计字典)
    """
    if len(df) == 0:
        return [], {}

    # 计算全局事件间隔
    inter_event_times, window_ids = compute_inter_event_times(
        df, timestamp_col, gap_threshold_minutes
    )

    # 检测书写窗口
    windows = detect_writing_windows(df, timestamp_col, gap_threshold_minutes)

    # 提取每个窗口的特征
    features_list = []
    for window in windows:
        features = extract_features_per_window(df, window, inter_event_times, char_col)
        features_list.append(features)

    # 计算汇总统计
    if len(features_list) == 0:
        summary = {}
    else:
        total_events = sum(f.event_count for f in features_list)
        total_duration = sum(f.duration_seconds for f in features_list)
        total_night_events = sum(f.event_count * f.night_writing_ratio for f in features_list)

        summary = {
            'doctor_id': doctor_id,
            'total_sessions': len(features_list),
            'total_events': total_events,
            'total_duration_seconds': total_duration,
            'avg_events_per_session': total_events / len(features_list) if features_list else 0,
            'avg_session_duration_seconds': total_duration / len(features_list) if features_list else 0,
            'overall_night_writing_ratio': total_night_events / total_events if total_events > 0 else 0,
            'overall_writing_speed': (total_events * 100) / total_duration if total_duration > 0 else 0,
            'session_ids': [f.window_id for f in features_list],
            'night_session_count': sum(1 for f in features_list if f.night_writing_ratio > 0.5)
        }

    return features_list, summary


def features_to_dict(features: RhythmFeatures) -> Dict:
    """将RhythmFeatures转换为字典（用于JSON序列化）"""
    return {
        'window_id': features.window_id,
        'start_time': features.start_time.isoformat() if features.start_time else None,
        'end_time': features.end_time.isoformat() if features.end_time else None,
        'duration_seconds': features.duration_seconds,
        'event_count': features.event_count,
        'mean_inter_event_time': features.mean_inter_event_time,
        'std_inter_event_time': features.std_inter_event_time,
        'median_inter_event_time': features.median_inter_event_time,
        'min_inter_event_time': features.min_inter_event_time,
        'max_inter_event_time': features.max_inter_event_time,
        'writing_speed': features.writing_speed,
        'pause_frequency': features.pause_frequency,
        'night_writing_ratio': features.night_writing_ratio,
        'day_writing_ratio': features.day_writing_ratio
    }

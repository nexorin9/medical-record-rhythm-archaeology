"""可视化模块 - 生成节奏雷达图、变点时间线、书写热力图等"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Patch
from typing import Dict, List, Optional, Tuple
import pandas as pd

from .rhythm_features import RhythmFeatures
from .baseline import BaselineStats, BaselineComparison
from .change_point import ChangePointResult, ChangeType
from .anomaly_detector import AnomalyDetectionResult, AnomalyType, Severity


# 雷达图维度定义
RADAR_DIMENSIONS = [
    ('writing_speed', '书写速度'),
    ('pause_frequency', '停顿频率'),
    ('mean_inter_event_time', '平均间隔'),
    ('night_writing_ratio', '夜间书写比例'),
    ('change_point_count', '变点数量'),
    ('continuity_break_count', '连续性中断'),
]

# 异常阈值
ANOMALY_Z_THRESHOLD = 3.0  # z-score阈值


def _get_feature_value(features: RhythmFeatures, dim_name: str) -> float:
    """从RhythmFeatures获取指定维度的值"""
    return getattr(features, dim_name, 0.0)


def _normalize_feature_value(value: float, dim_name: str, baseline: Optional[BaselineStats] = None) -> float:
    """将特征值归一化到0-1范围

    对于有基线的维度，使用基线的均值和标准差进行z-score归一化，再映射到0-1。
    对于无基线的维度，使用经验值进行简单缩放。
    """
    if baseline is not None:
        mean_val = baseline.feature_means.get(dim_name, 0.0)
        std_val = baseline.feature_stds.get(dim_name, 1.0)

        if std_val > 0:
            z_score = abs((value - mean_val) / std_val)
            # z=0 → 0.5, z=3 → 1.0, z>3 → 1.0
            normalized = min(1.0, 0.5 + (z_score / 6.0))
            return normalized

    # 无基线时的简单缩放（基于经验值范围）
    if dim_name == 'writing_speed':
        # 书写速度：0-10 字符/秒
        return min(1.0, value / 10.0)
    elif dim_name == 'pause_frequency':
        # 停顿频率：0-1
        return min(1.0, value)
    elif dim_name == 'mean_inter_event_time':
        # 平均间隔：0-600秒（10分钟）
        return min(1.0, value / 600.0)
    elif dim_name == 'night_writing_ratio':
        # 夜间比例：0-1
        return min(1.0, value)
    elif dim_name == 'change_point_count':
        # 变点数量：0-10
        return min(1.0, value / 10.0)
    elif dim_name == 'continuity_break_count':
        # 中断次数：0-5
        return min(1.0, value / 5.0)

    return 0.5


def plot_rhythm_radar(
    features: RhythmFeatures,
    baseline: Optional[BaselineStats] = None,
    baseline_comparison: Optional[BaselineComparison] = None,
    title: str = "个人书写节奏雷达图",
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """用matplotlib极坐标图画6维节奏雷达图

    Args:
        features: 当前RhythmFeatures对象
        baseline: 基线对象（可选，用于叠加基线对比）
        baseline_comparison: 基线比对结果（可选，用于标记异常维度）
        title: 图表标题
        figsize: 图形大小

    Returns:
        matplotlib Figure对象
    """
    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(projection='polar'))

    # 角度（均匀分布在圆周上）
    num_dims = len(RADAR_DIMENSIONS)
    angles = np.linspace(0, 2 * np.pi, num_dims, endpoint=False).tolist()

    # 闭合图形
    angles += angles[:1]

    # 获取各维度值并归一化
    current_values = []
    baseline_values = []

    for dim_name, dim_label in RADAR_DIMENSIONS:
        current_val = _get_feature_value(features, dim_name)
        current_norm = _normalize_feature_value(current_val, dim_name, baseline)
        current_values.append(current_norm)

        if baseline is not None:
            baseline_val = baseline.feature_means.get(dim_name, 0.0)
            baseline_norm = _normalize_feature_value(baseline_val, dim_name, baseline)
            baseline_values.append(baseline_norm)

    # 闭合图形
    current_values += current_values[:1]
    if baseline_values:
        baseline_values += baseline_values[:1]

    # 绘制当前会话（实线）
    ax.plot(angles, current_values, 'b-', linewidth=2, label='当前会话')
    ax.fill(angles, current_values, alpha=0.25, color='blue')

    # 绘制基线（虚线）
    if baseline_values:
        ax.plot(angles, baseline_values, 'r--', linewidth=2, alpha=0.7, label='个人基线')

    # 设置角度标签
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([label for _, label in RADAR_DIMENSIONS], size=10)

    # 设置径向刻度
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['25%', '50%', '75%', '100%'], size=8)

    # 标题
    ax.set_title(title, size=14, fontweight='bold', pad=20)

    # 图例
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

    # 标记异常维度（红色）
    if baseline_comparison is not None:
        anomaly_dims = baseline_comparison.anomaly_dimensions
        for i, (dim_name, dim_label) in enumerate(RADAR_DIMENSIONS):
            if dim_name in anomaly_dims:
                ax.annotate('!',
                           xy=(angles[i], current_values[i]),
                           xytext=(angles[i], current_values[i] + 0.1),
                           fontsize=14,
                           color='red',
                           fontweight='bold',
                           ha='center')

    plt.tight_layout()
    return fig


def add_baseline_comparison(
    fig: plt.Figure,
    ax: plt.Axes,
    features: RhythmFeatures,
    baseline: BaselineStats
) -> plt.Axes:
    """在同一雷达图叠加基线（虚线）和当前（实线）

    注意：此功能已在plot_rhythm_radar中实现，此处保留为API兼容性

    Args:
        fig: matplotlib Figure对象
        ax: matplotlib Axes对象
        features: 当前RhythmFeatures对象
        baseline: 基线对象

    Returns:
        更新后的Axes对象
    """
    # 已在plot_rhythm_radar中实现，此处直接返回
    return ax


def highlight_anomaly_dimensions(
    features: RhythmFeatures,
    baseline_comparison: BaselineComparison,
    ax: Optional[plt.Axes] = None
) -> List[str]:
    """用红色标注超过阈值的维度

    Args:
        features: RhythmFeatures对象
        baseline_comparison: 基线比对结果
        ax: matplotlib Axes对象（可选）

    Returns:
        异常维度名称列表
    """
    anomaly_dims = baseline_comparison.anomaly_dimensions

    if ax is not None:
        # 在雷达图上标记异常维度
        num_dims = len(RADAR_DIMENSIONS)
        angles = np.linspace(0, 2 * np.pi, num_dims, endpoint=False).tolist()

        current_values = []
        for dim_name, _ in RADAR_DIMENSIONS:
            current_val = _get_feature_value(features, dim_name)
            current_norm = _normalize_feature_value(current_val, dim_name, None)
            current_values.append(current_norm)

        current_values += current_values[:1]

        for i, (dim_name, dim_label) in enumerate(RADAR_DIMENSIONS):
            if dim_name in anomaly_dims:
                ax.plot(angles[i], current_values[i], 'ro', markersize=10)
                ax.annotate('!',
                           xy=(angles[i], current_values[i]),
                           xytext=(angles[i], min(1.0, current_values[i] + 0.15)),
                           fontsize=14,
                           color='red',
                           fontweight='bold',
                           ha='center')

    return anomaly_dims


def save_radar_chart(
    fig: plt.Figure,
    output_path: str,
    dpi: int = 150
) -> str:
    """保存雷达图为PNG

    Args:
        fig: matplotlib Figure对象
        output_path: 输出文件路径
        dpi: 图片分辨率

    Returns:
        保存的文件路径
    """
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    return output_path


def plot_change_point_timeline(
    features_list: List[RhythmFeatures],
    change_point_result: ChangePointResult,
    anomaly_result: Optional[AnomalyDetectionResult] = None,
    title: str = "书写节奏变点时间线",
    figsize: Tuple[int, int] = (14, 6)
) -> plt.Figure:
    """变点时间线可视化

    用matplotlib时序图画出书写速度时间序列，标注变点位置和类型，
    区分正常区域（蓝色）和异常区域（红色）。

    Args:
        features_list: RhythmFeatures列表
        change_point_result: 变点检测结果
        anomaly_result: 异常检测结果（可选）
        title: 图表标题
        figsize: 图形大小

    Returns:
        matplotlib Figure对象
    """
    fig, ax = plt.subplots(figsize=figsize)

    if not features_list:
        ax.text(0.5, 0.5, '无数据', ha='center', va='center', transform=ax.transAxes)
        return fig

    # 准备时间序列数据
    times = []
    speeds = []
    window_ids = []

    for features in features_list:
        times.append(features.start_time)
        speeds.append(features.writing_speed)
        window_ids.append(features.window_id)

    # 绘制书写速度曲线
    ax.plot(times, speeds, 'b-', linewidth=1.5, marker='o', markersize=4, label='书写速度')

    # 标注变点
    for cp in change_point_result.change_points:
        if cp.timestamp is None:
            continue

        # 根据变点类型选择颜色和标记
        if cp.change_type == ChangeType.ACCELERATION:
            color, marker = 'red', '^'
            label = '加速'
        elif cp.change_type == ChangeType.DECELERATION:
            color, marker = 'green', 'v'
            label = '减速'
        elif cp.change_type == ChangeType.INTERRUPTION:
            color, marker = 'orange', 'o'
            label = '中断'
        else:
            color, marker = 'gray', 's'
            label = '未知'

        ax.axvline(x=cp.timestamp, color=color, linestyle='--', alpha=0.7)
        # 使用speed_ratio来估算变点后的速度
        speed_val = speeds[-1] * cp.speed_ratio if cp.speed_ratio else speeds[-1]
        ax.plot(cp.timestamp, speed_val,
               marker, color=color, markersize=10, label=f'{label}变点')

    # 标注异常区域（如果有）
    if anomaly_result is not None:
        for anomaly in anomaly_result.anomalies:
            if anomaly.anomaly_type in [AnomalyType.RUSH_WRITING, AnomalyType.CONTINUITY_BREAK]:
                ax.axvspan(anomaly.timestamp, anomaly.timestamp + pd.Timedelta(hours=1),
                          alpha=0.2, color='red')

    # 设置图表属性
    ax.set_xlabel('时间', fontsize=11)
    ax.set_ylabel('书写速度 (字符/秒)', fontsize=11)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # 图例（去重）
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper right')

    plt.tight_layout()
    return fig


def annotate_change_types(
    ax: plt.Axes,
    change_point_result: ChangePointResult
) -> plt.Axes:
    """用不同颜色/符号标注变点类型

    - 红三角 = 加速
    - 绿三角 = 减速
    - 黄圆 = 中断

    Args:
        ax: matplotlib Axes对象
        change_point_result: 变点检测结果

    Returns:
        更新后的Axes对象
    """
    for cp in change_point_result.change_points:
        if cp.timestamp is None:
            continue

        if cp.change_type == ChangeType.ACCELERATION:
            color, marker = 'red', '^'
        elif cp.change_type == ChangeType.DECELERATION:
            color, marker = 'green', 'v'
        elif cp.change_type == ChangeType.INTERRUPTION:
            color, marker = 'orange', 'o'
        else:
            color, marker = 'gray', 's'

        ax.plot(cp.timestamp, cp.after_mean_interval if cp.after_mean_interval else 0,
               marker, color=color, markersize=10)

    return ax


def shade_anomaly_regions(
    ax: plt.Axes,
    anomaly_result: AnomalyDetectionResult,
    features_list: List[RhythmFeatures]
) -> plt.Axes:
    """将异常区间用半透明红色背景标注

    Args:
        ax: matplotlib Axes对象
        anomaly_result: 异常检测结果
        features_list: RhythmFeatures列表

    Returns:
        更新后的Axes对象
    """
    if not features_list:
        return ax

    # 获取时间范围
    start_time = features_list[0].start_time
    end_time = features_list[-1].end_time

    for anomaly in anomaly_result.anomalies:
        if anomaly.severity in [Severity.HIGH, Severity.CRITICAL]:
            # 轻度异常区域
            ax.axvspan(anomaly.timestamp,
                      anomaly.timestamp + pd.Timedelta(minutes=30),
                      alpha=0.15, color='red')
        elif anomaly.severity == Severity.MEDIUM:
            ax.axvspan(anomaly.timestamp,
                      anomaly.timestamp + pd.Timedelta(minutes=30),
                      alpha=0.1, color='orange')

    return ax


def add_session_boundaries(
    ax: plt.Axes,
    features_list: List[RhythmFeatures]
) -> plt.Axes:
    """标注书写窗口边界

    Args:
        ax: matplotlib Axes对象
        features_list: RhythmFeatures列表

    Returns:
        更新后的Axes对象
    """
    for features in features_list:
        ax.axvline(x=features.start_time, color='gray', linestyle=':', alpha=0.5)

    return ax


def save_timeline_chart(
    fig: plt.Figure,
    output_path: str,
    dpi: int = 150
) -> str:
    """保存变点时间线图为PNG

    Args:
        fig: matplotlib Figure对象
        output_path: 输出文件路径
        dpi: 图片分辨率

    Returns:
        保存的文件路径
    """
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    return output_path


def plot_writing_heatmap(
    df: pd.DataFrame,
    doctor_id: str,
    timestamp_col: str = "timestamp",
    title: str = "书写时段热力图",
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """书写时段热力图

    按医生×小时聚合书写事件数量，用seaborn画热力图，
    识别个人书写时段偏好和异常时段（如凌晨开立医嘱）。

    Args:
        df: DataFrame（需包含timestamp列）
        doctor_id: 医生ID
        timestamp_col: 时间戳列名
        title: 图表标题
        figsize: 图形大小

    Returns:
        matplotlib Figure对象
    """
    try:
        import seaborn as sns
    except ImportError:
        # 如果没有seaborn，使用matplotlib实现
        return _plot_writing_heatmap_matplotlib(df, doctor_id, timestamp_col, title, figsize)

    if len(df) == 0:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, '无数据', ha='center', va='center', transform=ax.transAxes)
        return fig

    # 按小时聚合
    df = df.copy()
    df['hour'] = df[timestamp_col].dt.hour
    df['date'] = df[timestamp_col].dt.date

    # 创建小时×日期的透视表
    heatmap_data = df.groupby(['date', 'hour']).size().unstack(fill_value=0)

    # 确保所有小时（0-23）都存在
    all_hours = pd.DataFrame(index=heatmap_data.index, columns=range(24), data=0)
    for col in heatmap_data.columns:
        all_hours[col] = heatmap_data[col]
    heatmap_data = all_hours

    # 绘制热力图
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(heatmap_data, cmap='YlOrRd', annot=True, fmt='d',
                cbar_kws={'label': '书写事件数'}, ax=ax)

    ax.set_xlabel('小时', fontsize=11)
    ax.set_ylabel('日期', fontsize=11)
    ax.set_title(f'{title} - 医生 {doctor_id}', fontsize=14, fontweight='bold')

    # 标注夜间时段（22:00-06:00）
    ax.axvspan(0, 6, alpha=0.1, color='blue')
    ax.axvspan(22, 24, alpha=0.1, color='blue')

    plt.tight_layout()
    return fig


def _plot_writing_heatmap_matplotlib(
    df: pd.DataFrame,
    doctor_id: str,
    timestamp_col: str,
    title: str,
    figsize: Tuple[int, int]
) -> plt.Figure:
    """使用matplotlib实现热力图（当seaborn不可用时）"""
    if len(df) == 0:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, '无数据', ha='center', va='center', transform=ax.transAxes)
        return fig

    df = df.copy()
    df['hour'] = df[timestamp_col].dt.hour
    df['date'] = df[timestamp_col].dt.date

    # 创建小时×日期的透视表
    heatmap_data = df.groupby(['date', 'hour']).size().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto')

    ax.set_xticks(range(len(heatmap_data.columns)))
    ax.set_xticklabels(heatmap_data.columns)
    ax.set_yticks(range(len(heatmap_data.index)))
    ax.set_yticklabels([str(d) for d in heatmap_data.index])

    ax.set_xlabel('小时', fontsize=11)
    ax.set_ylabel('日期', fontsize=11)
    ax.set_title(f'{title} - 医生 {doctor_id}', fontsize=14, fontweight='bold')

    plt.colorbar(im, ax=ax, label='书写事件数')
    plt.tight_layout()
    return fig


def compute_hourly_distribution(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp"
) -> Dict[int, int]:
    """计算每小时书写事件数量

    Args:
        df: DataFrame
        timestamp_col: 时间戳列名

    Returns:
        小时(0-23) -> 事件数量的字典
    """
    if len(df) == 0:
        return {h: 0 for h in range(24)}

    hours = df[timestamp_col].dt.hour.value_counts().sort_index()
    return {h: int(hours.get(h, 0)) for h in range(24)}


def detect_unusual_hours(
    hourly_dist: Dict[int, int],
    baseline: Optional[BaselineStats] = None,
    threshold_multiplier: float = 2.0
) -> List[int]:
    """识别显著偏离个人正常时段的事件

    Args:
        hourly_dist: 每小时事件数量
        baseline: 基线对象（可选）
        threshold_multiplier: 异常阈值倍数

    Returns:
        异常小时列表
    """
    unusual_hours = []

    if baseline is not None:
        # 使用基线判断
        mean_night = baseline.overall_night_ratio
        for hour in range(24):
            if hour >= 22 or hour < 6:
                # 夜间时段
                if hourly_dist[hour] > mean_night * threshold_multiplier * 10:
                    unusual_hours.append(hour)
    else:
        # 使用经验值判断（无基线）
        total = sum(hourly_dist.values())
        avg_per_hour = total / 24 if total > 0 else 0

        for hour in range(24):
            # 夜间异常：凌晨2-4点有大量书写
            if hour in [2, 3, 4] and hourly_dist[hour] > avg_per_hour * threshold_multiplier:
                unusual_hours.append(hour)

    return unusual_hours


def add_annotations(
    ax: plt.Axes,
    unusual_hours: List[int]
) -> plt.Axes:
    """在热力图上标注异常时段

    Args:
        ax: matplotlib Axes对象
        unusual_hours: 异常小时列表

    Returns:
        更新后的Axes对象
    """
    for hour in unusual_hours:
        ax.axvline(x=hour, color='red', linestyle='--', alpha=0.7)
        ax.text(hour, -0.5, '!', color='red', fontsize=12, ha='center')

    return ax


def save_heatmap(
    fig: plt.Figure,
    output_path: str,
    dpi: int = 150
) -> str:
    """保存热力图为PNG

    Args:
        fig: matplotlib Figure对象
        output_path: 输出文件路径
        dpi: 图片分辨率

    Returns:
        保存的文件路径
    """
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    return output_path


def plot_change_type_distribution(
    change_point_result: ChangePointResult,
    hospital_baseline: Optional[Dict[str, float]] = None,
    title: str = "变点类型分布统计",
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """变点类型分布统计图

    柱状图展示各类变点（加速/减速/中断/倒填）的数量占比，
    与全院基线对比。

    Args:
        change_point_result: 变点检测结果
        hospital_baseline: 全院基线（可选，格式：{type: ratio}）
        title: 图表标题
        figsize: 图形大小

    Returns:
        matplotlib Figure对象
    """
    fig, ax = plt.subplots(figsize=figsize)

    # 统计各类型变点数量
    type_counts = {
        '加速': 0,
        '减速': 0,
        '中断': 0,
        '未知': 0
    }

    for cp in change_point_result.change_points:
        if cp.change_type == ChangeType.ACCELERATION:
            type_counts['加速'] += 1
        elif cp.change_type == ChangeType.DECELERATION:
            type_counts['减速'] += 1
        elif cp.change_type == ChangeType.INTERRUPTION:
            type_counts['中断'] += 1
        else:
            type_counts['未知'] += 1

    # 绘制柱状图
    types = list(type_counts.keys())
    counts = list(type_counts.values())
    colors = ['#ff6b6b', '#4ecdc4', '#ffd93d', '#95a5a6']

    bars = ax.bar(types, counts, color=colors, edgecolor='black', linewidth=1.2)

    # 在柱子上标注数量
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.annotate(f'{count}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom',
                   fontsize=12, fontweight='bold')

    # 叠加全院基线参考线（如果有）
    if hospital_baseline:
        total = sum(counts) if sum(counts) > 0 else 1
        for i, cp_type in enumerate(['ACCELERATION', 'DECELERATION', 'INTERRUPTION', 'UNKNOWN']):
            if cp_type in hospital_baseline:
                ratio = hospital_baseline[cp_type]
                ax.axhline(y=ratio * total, color=colors[i],
                          linestyle='--', alpha=0.7, linewidth=2)

    ax.set_xlabel('变点类型', fontsize=11)
    ax.set_ylabel('数量', fontsize=11)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # 自定义图例
    legend_patches = [
        Patch(facecolor='#ff6b6b', edgecolor='black', label='加速'),
        Patch(facecolor='#4ecdc4', edgecolor='black', label='减速'),
        Patch(facecolor='#ffd93d', edgecolor='black', label='中断'),
        Patch(facecolor='#95a5a6', edgecolor='black', label='未知')
    ]
    ax.legend(handles=legend_patches, loc='upper right')

    plt.tight_layout()
    return fig


def add_hospital_baseline(
    ax: plt.Axes,
    hospital_baseline: Dict[str, float],
    current_counts: Dict[str, int]
) -> plt.Axes:
    """叠加全院平均基线作为参考线

    Args:
        ax: matplotlib Axes对象
        hospital_baseline: 全院基线比例
        current_counts: 当前各类型数量

    Returns:
        更新后的Axes对象
    """
    total = sum(current_counts.values()) if sum(current_counts.values()) > 0 else 1

    baseline_colors = {
        'ACCELERATION': '#ff6b6b',
        'DECELERATION': '#4ecdc4',
        'INTERRUPTION': '#ffd93d',
        'UNKNOWN': '#95a5a6'
    }

    for cp_type, ratio in hospital_baseline.items():
        baseline_count = ratio * total
        color = baseline_colors.get(cp_type, 'gray')
        ax.axhline(y=baseline_count, color=color, linestyle='--', alpha=0.7, linewidth=2)

    return ax


def save_distribution_chart(
    fig: plt.Figure,
    output_path: str,
    dpi: int = 150
) -> str:
    """保存分布图为PNG

    Args:
        fig: matplotlib Figure对象
        output_path: 输出文件路径
        dpi: 图片分辨率

    Returns:
        保存的文件路径
    """
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    return output_path

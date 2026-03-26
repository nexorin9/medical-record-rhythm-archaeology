"""全院异常汇总模块 - 汇总全院异常分布，生成异常科室排行榜，输出全院书写健康度仪表盘"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import json

from .anomaly_detector import (
    AnomalyDetectionResult, AnomalyType, Severity,
    anomaly_detection_result_to_dict
)
from .rhythm_features import RhythmFeatures


@dataclass
class DoctorAnomalySummary:
    """医生异常汇总"""
    doctor_id: str
    total_score: float
    rush_writing_count: int
    ghost_writing_count: int
    backdating_count: int
    continuity_break_count: int
    has_anomaly: bool
    main_anomaly_type: str  # 主要异常类型
    severity_level: str  # 严重程度等级
    hospital_id: str = "default"  # 院区ID


@dataclass
class DepartmentAnomalySummary:
    """科室异常汇总"""
    department_id: str
    department_name: str
    doctor_count: int
    total_anomaly_count: int
    avg_score: float
    rush_count: int
    ghost_count: int
    backdate_count: int
    continuity_count: int
    health_score: float  # 科室书写健康度


@dataclass
class HospitalAnomalySummary:
    """全院异常汇总"""
    hospital_name: str
    total_doctors: int
    doctors_with_anomaly: int
    total_anomalies: int
    overall_health_score: float
    doctor_summaries: List[DoctorAnomalySummary]
    department_summaries: List[DepartmentAnomalySummary]
    anomaly_type_distribution: Dict[str, int]
    anomaly_severity_distribution: Dict[str, int]
    # 新增：院区维度
    hospital_summaries: List['HospitalDimensionSummary'] = field(default_factory=list)


@dataclass
class HospitalDimensionSummary:
    """院区维度汇总"""
    hospital_id: str
    hospital_name: str
    doctor_count: int
    total_anomaly_count: int
    avg_score: float
    health_score: float
    anomaly_type_distribution: Dict[str, int]


def aggregate_anomalies_by_doctor(
    results: List[AnomalyDetectionResult],
    doctor_hospital_map: Optional[Dict[str, str]] = None
) -> List[DoctorAnomalySummary]:
    """按医生聚合异常事件

    Args:
        results: 各医生的异常检测结果列表
        doctor_hospital_map: 医生ID到院区ID的映射

    Returns:
        医生异常汇总列表
    """
    summaries = []

    for result in results:
        # 判断主要异常类型
        counts = {
            'rush_writing': result.rush_writing_count,
            'ghost_writing': result.ghost_writing_count,
            'backdating': result.backdating_count,
            'continuity_break': result.continuity_break_count
        }
        max_type = max(counts, key=counts.get)
        max_count = counts[max_type]

        if max_count == 0:
            main_type = "无异常"
        else:
            type_names = {
                'rush_writing': '突击补写',
                'ghost_writing': '代写',
                'backdating': '倒填',
                'continuity_break': '连续性中断'
            }
            main_type = type_names.get(max_type, max_type)

        # 判断严重程度等级
        if result.total_score >= 80:
            severity = "严重"
        elif result.total_score >= 50:
            severity = "较高"
        elif result.total_score >= 20:
            severity = "中等"
        elif result.total_score >= 10:
            severity = "轻微"
        else:
            severity = "正常"

        # 获取医生所属院区
        hospital_id = "default"
        if doctor_hospital_map and result.doctor_id in doctor_hospital_map:
            hospital_id = doctor_hospital_map[result.doctor_id]

        summary = DoctorAnomalySummary(
            doctor_id=result.doctor_id,
            total_score=result.total_score,
            rush_writing_count=result.rush_writing_count,
            ghost_writing_count=result.ghost_writing_count,
            backdating_count=result.backdating_count,
            continuity_break_count=result.continuity_break_count,
            has_anomaly=result.total_score >= 20,
            main_anomaly_type=main_type,
            severity_level=severity,
            hospital_id=hospital_id
        )
        summaries.append(summary)

    return summaries


def rank_doctors_by_anomaly(
    summaries: List[DoctorAnomalySummary],
    top_n: int = 10
) -> List[DoctorAnomalySummary]:
    """生成异常严重程度排行榜

    Args:
        summaries: 医生异常汇总列表
        top_n: 返回前N名

    Returns:
        按异常分数降序排列的医生列表
    """
    # 按总分降序排序
    sorted_summaries = sorted(
        summaries,
        key=lambda x: x.total_score,
        reverse=True
    )

    return sorted_summaries[:top_n]


def compute_hospital_health_score(
    doctor_summaries: List[DoctorAnomalySummary]
) -> float:
    """计算全院书写健康度综合评分

    计算方式：
    - 基础分100分
    - 每检测到一个异常医生扣分（根据异常分数和类型）
    - 最终分数范围 0-100

    Args:
        doctor_summaries: 医生异常汇总列表

    Returns:
        全院健康度评分 (0-100)
    """
    if not doctor_summaries:
        return 100.0

    total_doctors = len(doctor_summaries)

    # 计算平均异常分数
    avg_score = sum(s.total_score for s in doctor_summaries) / total_doctors

    # 计算异常医生比例
    anomaly_doctors = [s for s in doctor_summaries if s.has_anomaly]
    anomaly_ratio = len(anomaly_doctors) / total_doctors

    # 综合评分：基础分减去异常扣分
    # 异常分数贡献50%权重，异常比例贡献50%权重
    score_deduction = avg_score * 0.5 + anomaly_ratio * 50

    health_score = max(0.0, min(100.0, 100.0 - score_deduction))

    return round(health_score, 1)


def generate_department_summary(
    doctor_summaries: List[DoctorAnomalySummary],
    doctor_department_map: Optional[Dict[str, Tuple[str, str]]] = None
) -> List[DepartmentAnomalySummary]:
    """生成科室级汇总（多医生平均）

    Args:
        doctor_summaries: 医生异常汇总列表
        doctor_department_map: 医生ID到(科室ID, 科室名)的映射

    Returns:
        科室异常汇总列表
    """
    if doctor_department_map is None:
        # 如果没有科室映射，按"未分类"处理
        department_summaries = _aggregate_by_department(
            doctor_summaries,
            {"default": ("default", "未分类")}
        )
    else:
        department_summaries = _aggregate_by_department(
            doctor_summaries,
            doctor_department_map
        )

    return department_summaries


def _aggregate_by_department(
    doctor_summaries: List[DoctorAnomalySummary],
    doctor_department_map: Dict[str, Tuple[str, str]]
) -> List[DepartmentAnomalySummary]:
    """按科室聚合医生汇总"""
    # 按科室分组
    dept_doctors: Dict[str, List[DoctorAnomalySummary]] = {}

    for summary in doctor_summaries:
        dept_id, dept_name = doctor_department_map.get(
            summary.doctor_id,
            ("default", "未分类")
        )
        if dept_id not in dept_doctors:
            dept_doctors[dept_id] = []
        dept_doctors[dept_id].append(summary)

    # 生成科室汇总
    department_summaries = []

    for dept_id, doctors in dept_doctors.items():
        if not doctors:
            continue

        dept_name = doctor_department_map.get(dept_id, ("", "未分类"))[1] if doctor_department_map else "未分类"

        total_anomaly_count = (
            sum(d.rush_writing_count for d in doctors) +
            sum(d.ghost_writing_count for d in doctors) +
            sum(d.backdating_count for d in doctors) +
            sum(d.continuity_break_count for d in doctors)
        )

        avg_score = sum(d.total_score for d in doctors) / len(doctors)

        # 计算科室健康度
        dept_health = compute_hospital_health_score(doctors)

        dept_summary = DepartmentAnomalySummary(
            department_id=dept_id,
            department_name=dept_name,
            doctor_count=len(doctors),
            total_anomaly_count=total_anomaly_count,
            avg_score=round(avg_score, 1),
            rush_count=sum(d.rush_writing_count for d in doctors),
            ghost_count=sum(d.ghost_writing_count for d in doctors),
            backdate_count=sum(d.backdating_count for d in doctors),
            continuity_count=sum(d.continuity_break_count for d in doctors),
            health_score=dept_health
        )
        department_summaries.append(dept_summary)

    # 按健康度升序排序（最需关注的科室排前面）
    department_summaries.sort(key=lambda x: x.health_score)

    return department_summaries


def save_hospital_summary(
    summary: HospitalAnomalySummary,
    output_dir: str,
    include_charts: bool = True
) -> Dict[str, str]:
    """输出全院汇总JSON+可视化

    Args:
        summary: 全院异常汇总
        output_dir: 输出目录
        include_charts: 是否生成可视化

    Returns:
        输出文件路径字典
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    output_files = {}

    # 1. 保存JSON汇总
    json_data = hospital_summary_to_dict(summary)
    json_file = output_path / "hospital_summary.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
    output_files['json'] = str(json_file)

    # 2. 保存医生排行榜CSV
    doctors_csv = output_path / "doctor_anomaly_ranking.csv"
    df_doctors = pd.DataFrame([
        {
            'doctor_id': s.doctor_id,
            'hospital_id': getattr(s, 'hospital_id', 'default'),
            'total_score': s.total_score,
            'main_anomaly_type': s.main_anomaly_type,
            'severity_level': s.severity_level,
            'rush_writing_count': s.rush_writing_count,
            'ghost_writing_count': s.ghost_writing_count,
            'backdating_count': s.backdating_count,
            'continuity_break_count': s.continuity_break_count
        }
        for s in summary.doctor_summaries
    ])
    df_doctors.to_csv(doctors_csv, index=False, encoding='utf-8')
    output_files['doctors_csv'] = str(doctors_csv)

    # 3. 保存院区维度CSV
    if summary.hospital_summaries:
        hospitals_csv = output_path / "hospital_dimension_ranking.csv"
        df_hospitals = pd.DataFrame([
            {
                'hospital_id': s.hospital_id,
                'hospital_name': s.hospital_name,
                'doctor_count': s.doctor_count,
                'total_anomaly_count': s.total_anomaly_count,
                'avg_score': s.avg_score,
                'health_score': s.health_score
            }
            for s in summary.hospital_summaries
        ])
        df_hospitals.to_csv(hospitals_csv, index=False, encoding='utf-8')
        output_files['hospitals_csv'] = str(hospitals_csv)

    # 4. 保存科室排行榜CSV
    if summary.department_summaries:
        depts_csv = output_path / "department_anomaly_ranking.csv"
        df_depts = pd.DataFrame([
            {
                'department_id': s.department_id,
                'department_name': s.department_name,
                'doctor_count': s.doctor_count,
                'total_anomaly_count': s.total_anomaly_count,
                'avg_score': s.avg_score,
                'health_score': s.health_score,
                'rush_count': s.rush_count,
                'ghost_count': s.ghost_count,
                'backdate_count': s.backdate_count,
                'continuity_count': s.continuity_count
            }
            for s in summary.department_summaries
        ])
        df_depts.to_csv(depts_csv, index=False, encoding='utf-8')
        output_files['departments_csv'] = str(depts_csv)

    # 5. 生成可视化（可选）
    if include_charts:
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')  # 非交互式后端

            # 生成医生异常分布图
            fig = _plot_doctor_anomaly_distribution(summary.doctor_summaries)
            fig.savefig(output_path / "doctor_anomaly_distribution.png",
                       dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            output_files['doctor_chart'] = str(output_path / "doctor_anomaly_distribution.png")

            # 生成院区健康度对比图
            if summary.hospital_summaries:
                fig = _plot_hospital_health_comparison(summary.hospital_summaries)
                fig.savefig(output_path / "hospital_health_comparison.png",
                           dpi=150, bbox_inches='tight', facecolor='white')
                plt.close(fig)
                output_files['hospital_chart'] = str(output_path / "hospital_health_comparison.png")

            # 生成科室健康度对比图
            if summary.department_summaries:
                fig = _plot_department_health_comparison(summary.department_summaries)
                fig.savefig(output_path / "department_health_comparison.png",
                           dpi=150, bbox_inches='tight', facecolor='white')
                plt.close(fig)
                output_files['department_chart'] = str(output_path / "department_health_comparison.png")

            # 生成异常类型分布饼图
            fig = _plot_anomaly_type_distribution(summary.anomaly_type_distribution)
            fig.savefig(output_path / "anomaly_type_distribution.png",
                       dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            output_files['type_chart'] = str(output_path / "anomaly_type_distribution.png")

        except ImportError:
            pass  # matplotlib不可用时跳过图表生成

    return output_files


def hospital_summary_to_dict(summary: HospitalAnomalySummary) -> Dict:
    """将HospitalAnomalySummary转换为字典"""
    return {
        'hospital_name': summary.hospital_name,
        'total_doctors': summary.total_doctors,
        'doctors_with_anomaly': summary.doctors_with_anomaly,
        'total_anomalies': summary.total_anomalies,
        'overall_health_score': summary.overall_health_score,
        'anomaly_type_distribution': summary.anomaly_type_distribution,
        'anomaly_severity_distribution': summary.anomaly_severity_distribution,
        'doctor_summaries': [
            {
                'doctor_id': s.doctor_id,
                'hospital_id': getattr(s, 'hospital_id', 'default'),
                'total_score': s.total_score,
                'main_anomaly_type': s.main_anomaly_type,
                'severity_level': s.severity_level,
                'rush_writing_count': s.rush_writing_count,
                'ghost_writing_count': s.ghost_writing_count,
                'backdating_count': s.backdating_count,
                'continuity_break_count': s.continuity_break_count
            }
            for s in summary.doctor_summaries
        ],
        'department_summaries': [
            {
                'department_id': s.department_id,
                'department_name': s.department_name,
                'doctor_count': s.doctor_count,
                'total_anomaly_count': s.total_anomaly_count,
                'avg_score': s.avg_score,
                'health_score': s.health_score,
                'rush_count': s.rush_count,
                'ghost_count': s.ghost_count,
                'backdate_count': s.backdate_count,
                'continuity_count': s.continuity_count
            }
            for s in summary.department_summaries
        ],
        'hospital_summaries': [
            {
                'hospital_id': s.hospital_id,
                'hospital_name': s.hospital_name,
                'doctor_count': s.doctor_count,
                'total_anomaly_count': s.total_anomaly_count,
                'avg_score': s.avg_score,
                'health_score': s.health_score,
                'anomaly_type_distribution': s.anomaly_type_distribution
            }
            for s in summary.hospital_summaries
        ] if summary.hospital_summaries else []
    }


def _plot_doctor_anomaly_distribution(
    doctor_summaries: List[DoctorAnomalySummary]
) -> 'plt.Figure':
    """绘制医生异常分数分布图"""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：异常分数分布直方图
    scores = [s.total_score for s in doctor_summaries]
    axes[0].hist(scores, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
    axes[0].axvline(x=50, color='orange', linestyle='--', linewidth=2, label='中等风险线(50)')
    axes[0].axvline(x=80, color='red', linestyle='--', linewidth=2, label='高风险线(80)')
    axes[0].set_xlabel('异常分数', fontsize=11)
    axes[0].set_ylabel('医生数量', fontsize=11)
    axes[0].set_title('医生异常分数分布', fontsize=13, fontweight='bold')
    axes[0].legend()

    # 右图：异常类型堆叠柱状图（Top 10）
    sorted_doctors = sorted(doctor_summaries, key=lambda x: x.total_score, reverse=True)[:10]
    doctors = [s.doctor_id[:8] for s in sorted_doctors]  # 截断ID显示
    rush = [s.rush_writing_count for s in sorted_doctors]
    ghost = [s.ghost_writing_count for s in sorted_doctors]
    backdate = [s.backdating_count for s in sorted_doctors]
    continuity = [s.continuity_break_count for s in sorted_doctors]

    x = range(len(doctors))
    axes[1].bar(x, rush, label='突击补写', color='#ff6b6b')
    axes[1].bar(x, ghost, bottom=rush, label='代写', color='#4ecdc4')
    axes[1].bar(x, backdate, bottom=[r+g for r,g in zip(rush, ghost)], label='倒填', color='#ffd93d')
    axes[1].bar(x, continuity, bottom=[r+g+b for r,g,b in zip(rush, ghost, backdate)], label='连续性中断', color='#95a5a6')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(doctors, rotation=45, ha='right')
    axes[1].set_xlabel('医生ID', fontsize=11)
    axes[1].set_ylabel('异常次数', fontsize=11)
    axes[1].set_title('Top 10 异常医生类型分布', fontsize=13, fontweight='bold')
    axes[1].legend(loc='upper right')

    plt.tight_layout()
    return fig


def _plot_department_health_comparison(
    department_summaries: List[DepartmentAnomalySummary]
) -> 'plt.Figure':
    """绘制科室健康度对比图"""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：科室健康度柱状图
    depts = [s.department_name[:10] for s in department_summaries]  # 截断名称
    health_scores = [s.health_score for s in department_summaries]
    colors = ['#ff6b6b' if score < 60 else '#ffd93d' if score < 80 else '#4ecdc4'
              for score in health_scores]

    bars = axes[0].bar(range(len(depts)), health_scores, color=colors, edgecolor='black')
    axes[0].set_xticks(range(len(depts)))
    axes[0].set_xticklabels(depts, rotation=45, ha='right')
    axes[0].axhline(y=80, color='green', linestyle='--', linewidth=2, label='良好线(80)')
    axes[0].axhline(y=60, color='orange', linestyle='--', linewidth=2, label='警戒线(60)')
    axes[0].set_xlabel('科室', fontsize=11)
    axes[0].set_ylabel('健康度评分', fontsize=11)
    axes[0].set_title('科室书写健康度对比', fontsize=13, fontweight='bold')
    axes[0].set_ylim(0, 100)
    axes[0].legend()

    # 右图：科室异常数量对比
    total_anomalies = [s.total_anomaly_count for s in department_summaries]
    axes[1].barh(range(len(depts)), total_anomalies, color='steelblue', edgecolor='black')
    axes[1].set_yticks(range(len(depts)))
    axes[1].set_yticklabels(depts)
    axes[1].set_xlabel('异常总数', fontsize=11)
    axes[1].set_title('科室异常数量统计', fontsize=13, fontweight='bold')

    plt.tight_layout()
    return fig


def _plot_hospital_health_comparison(
    hospital_summaries: List['HospitalDimensionSummary']
) -> 'plt.Figure':
    """绘制院区健康度对比图"""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：院区健康度柱状图
    hospitals = [s.hospital_name[:10] for s in hospital_summaries]  # 截断名称
    health_scores = [s.health_score for s in hospital_summaries]
    colors = ['#ff6b6b' if score < 60 else '#ffd93d' if score < 80 else '#4ecdc4'
              for score in health_scores]

    bars = axes[0].bar(range(len(hospitals)), health_scores, color=colors, edgecolor='black')
    axes[0].set_xticks(range(len(hospitals)))
    axes[0].set_xticklabels(hospitals, rotation=45, ha='right')
    axes[0].axhline(y=80, color='green', linestyle='--', linewidth=2, label='良好线(80)')
    axes[0].axhline(y=60, color='orange', linestyle='--', linewidth=2, label='警戒线(60)')
    axes[0].set_xlabel('院区', fontsize=11)
    axes[0].set_ylabel('健康度评分', fontsize=11)
    axes[0].set_title('院区书写健康度对比', fontsize=13, fontweight='bold')
    axes[0].set_ylim(0, 100)
    axes[0].legend()

    # 右图：院区异常数量对比
    total_anomalies = [s.total_anomaly_count for s in hospital_summaries]
    axes[1].barh(range(len(hospitals)), total_anomalies, color='steelblue', edgecolor='black')
    axes[1].set_yticks(range(len(hospitals)))
    axes[1].set_yticklabels(hospitals)
    axes[1].set_xlabel('异常总数', fontsize=11)
    axes[1].set_title('院区异常数量统计', fontsize=13, fontweight='bold')

    plt.tight_layout()
    return fig


def _plot_anomaly_type_distribution(
    type_distribution: Dict[str, int]
) -> 'plt.Figure':
    """绘制异常类型分布饼图"""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8))

    type_names = {
        'rush_writing': '突击补写',
        'ghost_writing': '代写',
        'backdating': '倒填',
        'continuity_break': '连续性中断'
    }

    labels = [type_names.get(k, k) for k in type_distribution.keys()]
    sizes = list(type_distribution.values())

    # 过滤掉数量为0的类型
    filtered = [(l, s) for l, s in zip(labels, sizes) if s > 0]
    if not filtered:
        ax.text(0.5, 0.5, '无异常数据', ha='center', va='center', fontsize=14)
        return fig

    labels, sizes = zip(*filtered)
    colors = ['#ff6b6b', '#4ecdc4', '#ffd93d', '#95a5a6'][:len(labels)]

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        explode=[0.05] * len(labels)
    )

    for text in texts:
        text.set_fontsize(12)
    for autotext in autotexts:
        autotext.set_fontsize(11)
        autotext.set_fontweight('bold')

    ax.set_title('异常类型分布', fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    return fig


def compute_anomaly_type_distribution(
    doctor_summaries: List[DoctorAnomalySummary]
) -> Dict[str, int]:
    """计算异常类型分布统计

    Args:
        doctor_summaries: 医生异常汇总列表

    Returns:
        异常类型 -> 数量的字典
    """
    distribution = {
        'rush_writing': 0,
        'ghost_writing': 0,
        'backdating': 0,
        'continuity_break': 0
    }

    for summary in doctor_summaries:
        distribution['rush_writing'] += summary.rush_writing_count
        distribution['ghost_writing'] += summary.ghost_writing_count
        distribution['backdating'] += summary.backdating_count
        distribution['continuity_break'] += summary.continuity_break_count

    return distribution


def compute_severity_distribution(
    doctor_summaries: List[DoctorAnomalySummary]
) -> Dict[str, int]:
    """计算严重程度分布统计

    Args:
        doctor_summaries: 医生异常汇总列表

    Returns:
        严重程度 -> 数量的字典
    """
    distribution = {
        '严重': 0,
        '较高': 0,
        '中等': 0,
        '轻微': 0,
        '正常': 0
    }

    for summary in doctor_summaries:
        distribution[summary.severity_level] += 1

    return distribution


def generate_hospital_dimension_summary(
    doctor_summaries: List[DoctorAnomalySummary],
    hospital_name_map: Optional[Dict[str, str]] = None
) -> List[HospitalDimensionSummary]:
    """生成院区维度汇总

    Args:
        doctor_summaries: 医生异常汇总列表
        hospital_name_map: 院区ID到院区名称的映射

    Returns:
        院区维度汇总列表
    """
    if hospital_name_map is None:
        hospital_name_map = {}

    # 按院区分组
    hospital_groups: Dict[str, List[DoctorAnomalySummary]] = {}
    for summary in doctor_summaries:
        hospital_id = getattr(summary, 'hospital_id', 'default')
        if hospital_id not in hospital_groups:
            hospital_groups[hospital_id] = []
        hospital_groups[hospital_id].append(summary)

    # 生成院区汇总
    hospital_summaries = []
    for hospital_id, doctors in hospital_groups.items():
        if not doctors:
            continue

        # 计算异常类型分布
        type_dist = {
            'rush_writing': 0,
            'ghost_writing': 0,
            'backdating': 0,
            'continuity_break': 0
        }
        total_anomaly = 0

        for d in doctors:
            type_dist['rush_writing'] += d.rush_writing_count
            type_dist['ghost_writing'] += d.ghost_writing_count
            type_dist['backdating'] += d.backdating_count
            type_dist['continuity_break'] += d.continuity_break_count
            total_anomaly += (d.rush_writing_count + d.ghost_writing_count +
                            d.backdating_count + d.continuity_break_count)

        avg_score = sum(d.total_score for d in doctors) / len(doctors)
        hospital_health = compute_hospital_health_score(doctors)

        hospital_summary = HospitalDimensionSummary(
            hospital_id=hospital_id,
            hospital_name=hospital_name_map.get(hospital_id, hospital_id),
            doctor_count=len(doctors),
            total_anomaly_count=total_anomaly,
            avg_score=round(avg_score, 1),
            health_score=hospital_health,
            anomaly_type_distribution=type_dist
        )
        hospital_summaries.append(hospital_summary)

    # 按健康度升序排序
    hospital_summaries.sort(key=lambda x: x.health_score)

    return hospital_summaries


def generate_hospital_summary(
    hospital_name: str,
    anomaly_results: List[AnomalyDetectionResult],
    doctor_department_map: Optional[Dict[str, Tuple[str, str]]] = None,
    doctor_hospital_map: Optional[Dict[str, str]] = None,
    hospital_name_map: Optional[Dict[str, str]] = None
) -> HospitalAnomalySummary:
    """生成完整的全院异常汇总

    Args:
        hospital_name: 医院名称
        anomaly_results: 各医生的异常检测结果列表
        doctor_department_map: 医生ID到(科室ID, 科室名)的映射
        doctor_hospital_map: 医生ID到院区ID的映射
        hospital_name_map: 院区ID到院区名称的映射

    Returns:
        全院异常汇总对象
    """
    # 1. 按医生聚合异常
    doctor_summaries = aggregate_anomalies_by_doctor(anomaly_results, doctor_hospital_map)

    # 2. 计算异常类型分布
    type_distribution = compute_anomaly_type_distribution(doctor_summaries)

    # 3. 计算严重程度分布
    severity_distribution = compute_severity_distribution(doctor_summaries)

    # 4. 计算全院健康度
    health_score = compute_hospital_health_score(doctor_summaries)

    # 5. 生成科室汇总
    department_summaries = generate_department_summary(doctor_summaries, doctor_department_map)

    # 6. 生成院区维度汇总
    hospital_summaries = generate_hospital_dimension_summary(doctor_summaries, hospital_name_map)

    # 7. 统计有异常的医生数
    doctors_with_anomaly = sum(1 for s in doctor_summaries if s.has_anomaly)

    # 8. 统计总异常数
    total_anomalies = sum(type_distribution.values())

    return HospitalAnomalySummary(
        hospital_name=hospital_name,
        total_doctors=len(doctor_summaries),
        doctors_with_anomaly=doctors_with_anomaly,
        total_anomalies=total_anomalies,
        overall_health_score=health_score,
        doctor_summaries=doctor_summaries,
        department_summaries=department_summaries,
        anomaly_type_distribution=type_distribution,
        anomaly_severity_distribution=severity_distribution,
        hospital_summaries=hospital_summaries
    )

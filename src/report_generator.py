"""报告生成模块 - 生成结构化Markdown格式的书写节奏考古报告"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving
import base64
from io import BytesIO
from typing import List, Dict, Optional
from pathlib import Path

from .rhythm_features import RhythmFeatures, features_to_dict
from .baseline import BaselineStats, BaselineComparison, baseline_to_dict
from .change_point import ChangePointResult, ChangePoint, change_point_result_to_dict
from .anomaly_detector import (
    AnomalyDetectionResult, AnomalyEvent, AnomalyType, Severity,
    anomaly_detection_result_to_dict
)


# 严重程度中文字符映射
SEVERITY_TEXT = {
    Severity.LOW: "低",
    Severity.MEDIUM: "中",
    Severity.HIGH: "高",
    Severity.CRITICAL: "严重"
}

# 异常类型中文字符映射
ANOMALY_TYPE_TEXT = {
    AnomalyType.RUSH_WRITING: "突击补写",
    AnomalyType.GHOST_WRITING: "代写",
    AnomalyType.BACKDATING: "倒填",
    AnomalyType.CONTINUITY_BREAK: "连续性中断",
    AnomalyType.NONE: "无异常"
}


def generate_executive_summary(
    doctor_id: str,
    features_list: List[RhythmFeatures],
    anomaly_result: AnomalyDetectionResult,
    baseline: Optional[BaselineStats] = None,
    baseline_comparison: Optional[BaselineComparison] = None
) -> str:
    """生成个人书写节奏画像（一段话总结）

    Args:
        doctor_id: 医生ID
        features_list: 节奏特征列表
        anomaly_result: 异常检测结果
        baseline: 基线对象
        baseline_comparison: 基线比对结果

    Returns:
        一段话总结
    """
    total_sessions = len(features_list)
    total_events = sum(f.event_count for f in features_list) if features_list else 0
    avg_speed = sum(f.writing_speed for f in features_list) / total_sessions if total_sessions > 0 else 0
    night_ratio = sum(f.night_writing_ratio for f in features_list) / total_sessions if total_sessions > 0 else 0

    # 判断书写节奏特征
    if avg_speed < 0.5:
        speed_desc = "节奏较慢"
    elif avg_speed < 1.0:
        speed_desc = "节奏中等"
    elif avg_speed < 2.0:
        speed_desc = "节奏较快"
    else:
        speed_desc = "节奏很快"

    # 判断夜间书写
    if night_ratio > 0.5:
        night_desc = "夜间书写占比很高"
    elif night_ratio > 0.3:
        night_desc = "有一定夜间书写"
    elif night_ratio > 0.1:
        night_desc = "偶尔夜间书写"
    else:
        night_desc = "基本在白天书写"

    # 判断异常情况
    if anomaly_result.total_score >= 80:
        risk_desc = "存在较高风险，建议重点关注"
    elif anomaly_result.total_score >= 50:
        risk_desc = "存在一定风险，建议适当关注"
    elif anomaly_result.total_score >= 20:
        risk_desc = "存在轻微异常，建议留意观察"
    else:
        risk_desc = "整体表现正常"

    # 基线偏离判断
    baseline_desc = ""
    if baseline_comparison and baseline_comparison.anomaly_dimensions:
        dim_count = len(baseline_comparison.anomaly_dimensions)
        baseline_desc = f"，与个人基线相比有{dim_count}个维度存在偏差"

    summary = (
        f"医生 {doctor_id} 共分析 {total_sessions} 个书写窗口，"
        f"合计 {total_events} 条书写记录。整体书写{speed_desc}，{night_desc}。"
        f"异常检测综合评分 {anomaly_result.total_score:.1f}/100，{risk_desc}{baseline_desc}。"
    )

    return summary


def generate_anomaly_list(anomaly_result: AnomalyDetectionResult) -> str:
    """列出所有异常事件（时间、类型、严重程度）

    Args:
        anomaly_result: 异常检测结果

    Returns:
        Markdown格式的异常列表
    """
    if not anomaly_result.anomalies:
        return "**未发现明显异常**\n\n本分析周期内未检测到突击补写、代写、倒填或连续性中断等异常行为。"

    lines = []
    lines.append("| 时间 | 类型 | 严重程度 | 描述 |")
    lines.append("|------|------|----------|------|")

    # 按时间排序
    sorted_anomalies = sorted(anomaly_result.anomalies, key=lambda a: a.timestamp)

    for anomaly in sorted_anomalies:
        ts_str = anomaly.timestamp.strftime("%Y-%m-%d %H:%M") if anomaly.timestamp else "未知"
        type_text = ANOMALY_TYPE_TEXT.get(anomaly.anomaly_type, anomaly.anomaly_type.value)
        severity_text = SEVERITY_TEXT.get(anomaly.severity, anomaly.severity.value)

        # 截断描述到合理长度
        desc = anomaly.description
        if len(desc) > 50:
            desc = desc[:47] + "..."

        lines.append(f"| {ts_str} | {type_text} | {severity_text} | {desc} |")

    # 添加汇总行
    lines.append("")
    lines.append(f"**异常汇总**：突击补写 {anomaly_result.rush_writing_count} 次，"
                 f"代写 {anomaly_result.ghost_writing_count} 次，"
                 f"倒填 {anomaly_result.backdating_count} 次，"
                 f"连续性中断 {anomaly_result.continuity_break_count} 次。")

    return "\n".join(lines)


def generate_remediation_suggestions(
    anomaly_result: AnomalyDetectionResult,
    change_point_result: Optional[ChangePointResult] = None
) -> str:
    """生成整改建议清单，语气为'建议关注'而非'指控'

    Args:
        anomaly_result: 异常检测结果
        change_point_result: 变点检测结果

    Returns:
        Markdown格式的整改建议
    """
    suggestions = []

    # 突击补写建议
    if anomaly_result.rush_writing_count > 0:
        suggestions.append(
            f"- **建议关注**：检测到 {anomaly_result.rush_writing_count} 处疑似突击补写迹象。"
            f"建议核查相关时段的病历书写记录，确认是否存在非正常补写情况。"
        )

    # 代写建议
    if anomaly_result.ghost_writing_count > 0:
        suggestions.append(
            f"- **建议关注**：发现 {anomaly_result.ghost_writing_count} 处书写节奏偏离个人基线。"
            f"建议了解当时实际情况，确认是否为本人书写或存在代写可能。"
        )

    # 倒填建议
    if anomaly_result.backdating_count > 0:
        suggestions.append(
            f"- **建议关注**：检测到 {anomaly_result.backdating_count} 处时间戳逻辑矛盾。"
            f"建议核查相关病历的时间记录，确认是否存在倒填情况，如有系统原因需同步优化。"
        )

    # 连续性中断建议
    if anomaly_result.continuity_break_count > 0:
        suggestions.append(
            f"- **建议关注**：发现 {anomaly_result.continuity_break_count} 处书写连续性中断。"
            f"建议关注相关时段的病历完成情况，确认是否影响病历完整性和时效性。"
        )

    # 变点分析建议
    if change_point_result and len(change_point_result.significant_points) > 3:
        suggestions.append(
            f"- **建议关注**：该医生近期书写节奏变点较多（{len(change_point_result.significant_points)} 个），"
            f"建议了解是否存在工作流程变化或外部因素影响。"
        )

    # 无异常时的正面反馈
    if not suggestions:
        suggestions.append("- 该医生的书写节奏整体正常，建议保持现有良好习惯。")

    return "\n".join(suggestions)


def generate_archaeology_narrative(
    doctor_id: str,
    features_list: List[RhythmFeatures],
    change_point_result: ChangePointResult,
    anomaly_result: AnomalyDetectionResult
) -> str:
    """用叙事化语言描述发现的异常（'在X点，书写节奏突然从Y变到Z，暗示...'）

    Args:
        doctor_id: 医生ID
        features_list: 节奏特征列表
        change_point_result: 变点检测结果
        anomaly_result: 异常检测结果

    Returns:
        Markdown格式的考古叙事
    """
    narratives = []

    if not features_list:
        narratives.append(
            f"**病历书写节奏考古解读**：医生 {doctor_id} 的数据显示分析时段内无有效书写记录，"
            f"无法进行节奏分析。"
        )
        return "\n".join(narratives)

    # 找最显著的变点
    if change_point_result.significant_points:
        most_significant = max(
            change_point_result.significant_points,
            key=lambda cp: cp.confidence
        )

        if most_significant.timestamp:
            ts_str = most_significant.timestamp.strftime("%Y年%m月%d日 %H:%M")

            if most_significant.change_type.value == "acceleration":
                narratives.append(
                    f"**节奏变点发现**：在 {ts_str}，书写节奏突然加快。"
                    f"此前平均书写间隔为 {most_significant.before_mean_interval:.1f} 秒，"
                    f"此后变为 {most_significant.after_mean_interval:.1f} 秒，"
                    f"速度提升约 {most_significant.speed_ratio:.1f} 倍。"
                    f"这种突然的加速可能暗示突击完成或非正常书写状态。"
                )
            elif most_significant.change_type.value == "deceleration":
                narratives.append(
                    f"**节奏变点发现**：在 {ts_str}，书写节奏明显放缓。"
                    f"此前书写状态较为流畅，此后出现较多停顿，"
                    f"平均间隔从 {most_significant.before_mean_interval:.1f} 秒拉长至 "
                    f"{most_significant.after_mean_interval:.1f} 秒。"
                    f"这种变化可能与工作被打断或注意力分散有关。"
                )
            elif most_significant.change_type.value == "interruption":
                narratives.append(
                    f"**节奏中断发现**：在 {ts_str}，出现明显的书写中断。"
                    f"中断前后书写状态发生剧烈变化，"
                    f"暗示可能存在长时间的注意力中断或工作流程变化。"
                )

    # 夜间书写叙事
    high_night_features = [f for f in features_list if f.night_writing_ratio > 0.3]
    if high_night_features:
        night_count = len(high_night_features)
        narratives.append(
            f"**夜间书写模式**：在分析的 {len(features_list)} 个书写窗口中，"
            f"有 {night_count} 个窗口的夜间书写比例超过 30%。"
            f"这可能反映了该医生的工作习惯，或暗示存在突击书写的情况。"
        )

    # 书写速度异常叙事
    if features_list:
        speeds = [f.writing_speed for f in features_list]
        avg_speed = sum(speeds) / len(speeds)
        max_speed = max(speeds)
        if max_speed > avg_speed * 2 and max_speed > 1.0:
            narratives.append(
                f"**速度异常观察**：在个别时段观察到极高的书写速度（峰值约 {max_speed:.2f} 字符/秒），"
                f"远超平均水平（{avg_speed:.2f} 字符/秒）的两倍。"
                f"这种异常高速可能与书写内容简化或复制粘贴有关，建议适当复核。"
            )

    # 综合判断
    if anomaly_result.total_score >= 80:
        narratives.append(
            f"**综合评估**：医生 {doctor_id} 的书写节奏存在明显异常模式，"
            f"异常评分达到 {anomaly_result.total_score:.1f}/100。"
            f"建议结合上述发现进行进一步核实。"
        )
    elif anomaly_result.total_score >= 50:
        narratives.append(
            f"**综合评估**：医生 {doctor_id} 的书写节奏存在一定波动，"
            f"异常评分为 {anomaly_result.total_score:.1f}/100。"
            f"整体在可接受范围内，但建议保持关注。"
        )
    elif narratives:
        narratives.append(
            f"**综合评估**：医生 {doctor_id} 的书写节奏基本正常，"
            f"异常评分仅为 {anomaly_result.total_score:.1f}/100。"
            f"上述发现可能是正常的工作波动。"
        )

    if not narratives:
        narratives.append(
            f"**节奏考古小结**：医生 {doctor_id} 的书写节奏整体平稳，"
            f"未发现明显的异常模式。"
        )

    return "\n\n".join(narratives)


def generate_rhythm_profile(
    doctor_id: str,
    features_list: List[RhythmFeatures],
    baseline: Optional[BaselineStats] = None
) -> str:
    """生成个人节奏画像详情

    Args:
        doctor_id: 医生ID
        features_list: 节奏特征列表
        baseline: 基线对象

    Returns:
        Markdown格式的节奏画像
    """
    if not features_list:
        return "**节奏画像**：数据不足，无法生成画像。"

    lines = []
    lines.append("### 节奏特征统计")
    lines.append("")

    # 汇总统计
    total_events = sum(f.event_count for f in features_list)
    total_duration = sum(f.duration_seconds for f in features_list)
    total_night = sum(f.event_count * f.night_writing_ratio for f in features_list)

    avg_speed = sum(f.writing_speed for f in features_list) / len(features_list)
    avg_night_ratio = total_night / total_events if total_events > 0 else 0

    lines.append(f"| 指标 | 数值 |")
    lines.append(f"|------|------|")
    lines.append(f"| 书写窗口数 | {len(features_list)} |")
    lines.append(f"| 总事件数 | {total_events} |")
    lines.append(f"| 总书写时长 | {total_duration / 3600:.2f} 小时 |")
    lines.append(f"| 平均书写速度 | {avg_speed:.3f} 字符/秒 |")
    lines.append(f"| 平均夜间比例 | {avg_night_ratio:.1%} |")

    # 基线对比
    if baseline:
        lines.append("")
        lines.append("### 与个人基线对比")
        lines.append("")
        lines.append(f"| 指标 | 当前值 | 基线值 | 偏差 |")
        lines.append(f"|------|--------|--------|------|")

        for field in ['writing_speed', 'night_writing_ratio', 'pause_frequency']:
            if field in baseline.feature_means:
                current = sum(getattr(f, field, 0) for f in features_list) / len(features_list)
                baseline_val = baseline.feature_means[field]
                deviation = (current - baseline_val) / baseline_val if baseline_val != 0 else 0
                deviation_str = f"{deviation:+.1%}" if baseline_val != 0 else "N/A"
                field_name = {
                    'writing_speed': '书写速度',
                    'night_writing_ratio': '夜间比例',
                    'pause_frequency': '停顿频率'
                }.get(field, field)
                lines.append(f"| {field_name} | {current:.3f} | {baseline_val:.3f} | {deviation_str} |")

    return "\n".join(lines)


def save_report(
    output_path: str,
    doctor_id: str,
    features_list: List[RhythmFeatures],
    anomaly_result: AnomalyDetectionResult,
    change_point_result: Optional[ChangePointResult] = None,
    baseline: Optional[BaselineStats] = None,
    baseline_comparison: Optional[BaselineComparison] = None
) -> str:
    """输出Markdown格式报告

    Args:
        output_path: 输出文件路径
        doctor_id: 医生ID
        features_list: 节奏特征列表
        anomaly_result: 异常检测结果
        change_point_result: 变点检测结果
        baseline: 基线对象
        baseline_comparison: 基线比对结果

    Returns:
        保存的文件路径
    """
    lines = []

    # 标题
    lines.append("# 病历书写节奏考古报告")
    lines.append("")
    lines.append(f"**医生ID**: {doctor_id}")
    lines.append(f"**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # 执行摘要
    lines.append("## 一、执行摘要")
    lines.append("")
    summary = generate_executive_summary(
        doctor_id, features_list, anomaly_result, baseline, baseline_comparison
    )
    lines.append(f"{summary}")
    lines.append("")

    # 异常概览
    lines.append("## 二、异常概览")
    lines.append("")
    lines.append(f"**异常总分**: {anomaly_result.total_score}/100")
    lines.append("")
    lines.append(f"- 突击补写: {anomaly_result.rush_writing_count} 次")
    lines.append(f"- 代写: {anomaly_result.ghost_writing_count} 次")
    lines.append(f"- 倒填: {anomaly_result.backdating_count} 次")
    lines.append(f"- 连续性中断: {anomaly_result.continuity_break_count} 次")
    lines.append("")

    # 异常明细
    lines.append("## 三、异常明细")
    lines.append("")
    anomaly_list = generate_anomaly_list(anomaly_result)
    lines.append(anomaly_list)
    lines.append("")

    # 节奏画像
    lines.append("## 四、节奏画像")
    lines.append("")
    profile = generate_rhythm_profile(doctor_id, features_list, baseline)
    lines.append(profile)
    lines.append("")

    # 考古叙事
    if change_point_result:
        lines.append("## 五、节奏考古解读")
        lines.append("")
        narrative = generate_archaeology_narrative(
            doctor_id, features_list, change_point_result, anomaly_result
        )
        lines.append(narrative)
        lines.append("")

    # 整改建议
    lines.append("## 六、整改建议")
    lines.append("")
    suggestions = generate_remediation_suggestions(anomaly_result, change_point_result)
    lines.append(suggestions)
    lines.append("")

    # 变点详情（如果有）
    if change_point_result and change_point_result.significant_points:
        lines.append("## 附录：显著变点列表")
        lines.append("")
        lines.append("| 时间 | 类型 | 置信度 | 间隔比 |")
        lines.append("|------|------|--------|-------|")
        for cp in change_point_result.significant_points[:10]:  # 最多显示10个
            ts_str = cp.timestamp.strftime("%Y-%m-%d %H:%M") if cp.timestamp else "未知"
            lines.append(
                f"| {ts_str} | {cp.change_type.value} | "
                f"{cp.confidence:.2f} | {cp.speed_ratio:.2f} |"
            )
        if len(change_point_result.significant_points) > 10:
            lines.append(f"\n*（共 {len(change_point_result.significant_points)} 个变点，仅显示前10个）*")

    # 写入文件
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

    return str(output_file)


def generate_hospital_summary_report(
    hospital_name: str,
    doctor_results: List[Dict],
    overall_health_score: float
) -> str:
    """生成全院汇总报告

    Args:
        hospital_name: 医院名称
        doctor_results: 各医生分析结果列表
        overall_health_score: 全院健康度评分

    Returns:
        Markdown格式的全院汇总报告
    """
    lines = []

    lines.append("# 全院病历书写健康度汇总报告")
    lines.append("")
    lines.append(f"**医院名称**: {hospital_name}")
    lines.append(f"**统计时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**分析医生数**: {len(doctor_results)}")
    lines.append("")

    # 全院健康度
    lines.append("## 全院书写健康度评分")
    lines.append("")
    lines.append(f"**综合评分**: {overall_health_score:.1f}/100")
    lines.append("")

    if overall_health_score >= 80:
        lines.append("全院书写健康度良好，大部分医生书写节奏正常。")
    elif overall_health_score >= 60:
        lines.append("全院书写健康度中等，建议关注部分异常医生。")
    else:
        lines.append("全院书写健康度偏低，建议重点排查异常情况。")

    lines.append("")

    # 异常医生排行
    lines.append("## 异常医生排行榜")
    lines.append("")

    # 按异常分数排序
    sorted_doctors = sorted(
        doctor_results,
        key=lambda x: x.get('anomaly_score', 0),
        reverse=True
    )

    if sorted_doctors:
        lines.append("| 排名 | 医生ID | 异常评分 | 主要异常类型 |")
        lines.append("|------|--------|----------|--------------|")

        for i, doctor in enumerate(sorted_doctors[:10], 1):  # 前10名
            doctor_id = doctor.get('doctor_id', '未知')
            score = doctor.get('anomaly_score', 0)
            main_type = doctor.get('main_anomaly_type', '无')
            lines.append(f"| {i} | {doctor_id} | {score:.1f} | {main_type} |")

    lines.append("")

    # 异常类型分布
    lines.append("## 异常类型分布")
    lines.append("")

    total_rush = sum(d.get('rush_count', 0) for d in doctor_results)
    total_ghost = sum(d.get('ghost_count', 0) for d in doctor_results)
    total_backdate = sum(d.get('backdate_count', 0) for d in doctor_results)
    total_continuity = sum(d.get('continuity_count', 0) for d in doctor_results)

    lines.append(f"- 突击补写: {total_rush} 例")
    lines.append(f"- 代写: {total_ghost} 例")
    lines.append(f"- 倒填: {total_backdate} 例")
    lines.append(f"- 连续性中断: {total_continuity} 例")

    return "\n".join(lines)


def _fig_to_base64(fig: plt.Figure) -> str:
    """将matplotlib Figure转换为base64编码的PNG字符串

    Args:
        fig: matplotlib Figure对象

    Returns:
        base64编码的PNG字符串（不含前缀）
    """
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64


def _generate_toc_html() -> str:
    """生成目录导航HTML

    Returns:
        目录HTML字符串
    """
    return """
    <nav class="toc">
        <h2>目录</h2>
        <ul>
            <li><a href="#summary">一、执行摘要</a></li>
            <li><a href="#anomaly-overview">二、异常概览</a></li>
            <li><a href="#anomaly-detail">三、异常明细</a></li>
            <li><a href="#rhythm-profile">四、节奏画像</a></li>
            <li><a href="#archaeology">五、节奏考古解读</a></li>
            <li><a href="#suggestions">六、整改建议</a></li>
            <li><a href="#appendix">附录：显著变点列表</a></li>
        </ul>
    </nav>
    """


def _generate_html_header(title: str, doctor_id: str) -> str:
    """生成HTML头部（head标签和CSS样式）

    Args:
        title: 页面标题
        doctor_id: 医生ID

    Returns:
        HTML头部字符串
    """
    return f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title} - {doctor_id}</title>
    <style>
        :root {{
            --primary-color: #2563eb;
            --secondary-color: #3b82f6;
            --danger-color: #dc2626;
            --warning-color: #f59e0b;
            --success-color: #16a34a;
            --bg-color: #f8fafc;
            --card-bg: #ffffff;
            --text-primary: #1e293b;
            --text-secondary: #64748b;
            --border-color: #e2e8f0;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                         "Helvetica Neue", Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            line-height: 1.6;
        }}

        .container {{
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }}

        .header {{
            background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
            color: white;
            padding: 40px;
            border-radius: 12px;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}

        .header h1 {{
            font-size: 2rem;
            margin-bottom: 10px;
        }}

        .header .meta {{
            opacity: 0.9;
            font-size: 0.95rem;
        }}

        .toc {{
            background: var(--card-bg);
            border-radius: 12px;
            padding: 25px;
            margin-bottom: 30px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
            border: 1px solid var(--border-color);
        }}

        .toc h2 {{
            font-size: 1.25rem;
            margin-bottom: 15px;
            color: var(--text-primary);
        }}

        .toc ul {{
            list-style: none;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 10px;
        }}

        .toc a {{
            color: var(--primary-color);
            text-decoration: none;
            padding: 8px 12px;
            border-radius: 6px;
            transition: background-color 0.2s;
        }}

        .toc a:hover {{
            background-color: #eff6ff;
        }}

        .section {{
            background: var(--card-bg);
            border-radius: 12px;
            padding: 25px;
            margin-bottom: 25px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
            border: 1px solid var(--border-color);
        }}

        .section h2 {{
            font-size: 1.35rem;
            color: var(--text-primary);
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 2px solid var(--border-color);
        }}

        .section h3 {{
            font-size: 1.1rem;
            color: var(--text-primary);
            margin: 20px 0 10px;
        }}

        .summary-card {{
            background: linear-gradient(135deg, #f0f9ff, #e0f2fe);
            padding: 20px;
            border-radius: 10px;
            border-left: 4px solid var(--primary-color);
        }}

        .anomaly-overview-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }}

        .stat-card {{
            background: var(--bg-color);
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            border: 1px solid var(--border-color);
        }}

        .stat-card .value {{
            font-size: 2rem;
            font-weight: bold;
            color: var(--primary-color);
        }}

        .stat-card .label {{
            color: var(--text-secondary);
            font-size: 0.9rem;
            margin-top: 5px;
        }}

        .stat-card.danger .value {{
            color: var(--danger-color);
        }}

        .anomaly-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}

        .anomaly-table th,
        .anomaly-table td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid var(--border-color);
        }}

        .anomaly-table th {{
            background-color: var(--bg-color);
            font-weight: 600;
            color: var(--text-primary);
        }}

        .anomaly-table tr:hover {{
            background-color: #f8fafc;
        }}

        .badge {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 500;
        }}

        .badge-critical {{ background: #fef2f2; color: #dc2626; }}
        .badge-high {{ background: #fff7ed; color: #ea580c; }}
        .badge-medium {{ background: #fefce8; color: #ca8a04; }}
        .badge-low {{ background: #f0fdf4; color: #16a34a; }}

        .chart-container {{
            text-align: center;
            margin: 20px 0;
        }}

        .chart-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        }}

        .suggestion-item {{
            background: var(--bg-color);
            padding: 15px;
            border-radius: 8px;
            margin: 10px 0;
            border-left: 3px solid var(--primary-color);
        }}

        .suggestion-item.warning {{
            border-left-color: var(--warning-color);
        }}

        .suggestion-item.danger {{
            border-left-color: var(--danger-color);
        }}

        .narrative {{
            background: linear-gradient(135deg, #faf5ff, #f3e8ff);
            padding: 20px;
            border-radius: 10px;
            margin: 15px 0;
            border-left: 4px solid #9333ea;
        }}

        .narrative h4 {{
            color: #7c3aed;
            margin-bottom: 10px;
        }}

        .no-anomaly {{
            background: linear-gradient(135deg, #f0fdf4, #dcfce7);
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            color: var(--success-color);
        }}

        .footer {{
            text-align: center;
            padding: 30px;
            color: var(--text-secondary);
            font-size: 0.9rem;
        }}

        @media print {{
            body {{ background: white; }}
            .toc {{ display: none; }}
            .section {{ break-inside: avoid; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header class="header">
            <h1>病历书写节奏考古报告</h1>
            <div class="meta">
                <span>医生ID: <strong>{doctor_id}</strong></span> |
                <span>生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</span>
            </div>
        </header>
"""


def _generate_html_footer() -> str:
    """生成HTML底部

    Returns:
        HTML底部字符串
    """
    return """
        <footer class="footer">
            <p>病历书写节奏考古报告 · 由 Medical Record Rhythm Archaeology 生成</p>
        </footer>
    </div>
</body>
</html>
"""


def _escape_html(text: str) -> str:
    """转义HTML特殊字符

    Args:
        text: 原始文本

    Returns:
        转义后的文本
    """
    return (text
            .replace('&', '&amp;')
            .replace('<', '&lt;')
            .replace('>', '&gt;')
            .replace('"', '&quot;')
            .replace("'", '&#39;'))


def generate_html_report(
    output_path: str,
    doctor_id: str,
    features_list: List[RhythmFeatures],
    anomaly_result: AnomalyDetectionResult,
    change_point_result: Optional[ChangePointResult] = None,
    baseline: Optional[BaselineStats] = None,
    baseline_comparison: Optional[BaselineComparison] = None,
    charts: Optional[Dict[str, plt.Figure]] = None
) -> str:
    """输出HTML格式报告

    Args:
        output_path: 输出文件路径
        doctor_id: 医生ID
        features_list: 节奏特征列表
        anomaly_result: 异常检测结果
        change_point_result: 变点检测结果
        baseline: 基线对象
        baseline_comparison: 基线比对结果
        charts: 预先生成的图表字典（图表名->Figure对象）

    Returns:
        保存的文件路径
    """
    # 生成HTML头部
    html_parts = [_generate_html_header("病历书写节奏考古报告", doctor_id)]

    # 目录导航
    html_parts.append(_generate_toc_html())

    # ========== 一、执行摘要 ==========
    html_parts.append('<section id="summary" class="section">')
    html_parts.append('<h2>一、执行摘要</h2>')
    summary = generate_executive_summary(
        doctor_id, features_list, anomaly_result, baseline, baseline_comparison
    )
    html_parts.append(f'<div class="summary-card">{_escape_html(summary)}</div>')
    html_parts.append('</section>')

    # ========== 二、异常概览 ==========
    html_parts.append('<section id="anomaly-overview" class="section">')
    html_parts.append('<h2>二、异常概览</h2>')

    # 异常总分卡片
    score_class = "danger" if anomaly_result.total_score >= 50 else ""
    html_parts.append(f'''
        <div class="anomaly-overview-grid">
            <div class="stat-card {score_class}">
                <div class="value">{anomaly_result.total_score}</div>
                <div class="label">异常总分 (0-100)</div>
            </div>
            <div class="stat-card">
                <div class="value">{anomaly_result.rush_writing_count}</div>
                <div class="label">突击补写</div>
            </div>
            <div class="stat-card">
                <div class="value">{anomaly_result.ghost_writing_count}</div>
                <div class="label">代写</div>
            </div>
            <div class="stat-card">
                <div class="value">{anomaly_result.backdating_count}</div>
                <div class="label">倒填</div>
            </div>
            <div class="stat-card">
                <div class="value">{anomaly_result.continuity_break_count}</div>
                <div class="label">连续性中断</div>
            </div>
        </div>
    ''')
    html_parts.append('</section>')

    # ========== 三、异常明细 ==========
    html_parts.append('<section id="anomaly-detail" class="section">')
    html_parts.append('<h2>三、异常明细</h2>')

    if not anomaly_result.anomalies:
        html_parts.append('<div class="no-anomaly">未发现明显异常</div>')
    else:
        sorted_anomalies = sorted(anomaly_result.anomalies, key=lambda a: a.timestamp)

        html_parts.append('''
            <table class="anomaly-table">
                <thead>
                    <tr>
                        <th>时间</th>
                        <th>类型</th>
                        <th>严重程度</th>
                        <th>描述</th>
                    </tr>
                </thead>
                <tbody>
        ''')

        for anomaly in sorted_anomalies:
            ts_str = anomaly.timestamp.strftime("%Y-%m-%d %H:%M") if anomaly.timestamp else "未知"
            type_text = ANOMALY_TYPE_TEXT.get(anomaly.anomaly_type, anomaly.anomaly_type.value)

            severity_class = {
                Severity.CRITICAL: 'badge-critical',
                Severity.HIGH: 'badge-high',
                Severity.MEDIUM: 'badge-medium',
                Severity.LOW: 'badge-low'
            }.get(anomaly.severity, 'badge-low')
            severity_text = SEVERITY_TEXT.get(anomaly.severity, anomaly.severity.value)

            desc = _escape_html(anomaly.description)
            if len(desc) > 100:
                desc = desc[:97] + "..."

            html_parts.append(f'''
                    <tr>
                        <td>{ts_str}</td>
                        <td>{type_text}</td>
                        <td><span class="badge {severity_class}">{severity_text}</span></td>
                        <td>{desc}</td>
                    </tr>
            ''')

        html_parts.append('</tbody></table>')

        # 异常汇总
        html_parts.append(f'''
            <div style="margin-top: 15px; padding: 10px; background: #f8fafc; border-radius: 6px;">
                <strong>异常汇总：</strong>
                突击补写 {anomaly_result.rush_writing_count} 次，
                代写 {anomaly_result.ghost_writing_count} 次，
                倒填 {anomaly_result.backdating_count} 次，
                连续性中断 {anomaly_result.continuity_break_count} 次。
            </div>
        ''')

    html_parts.append('</section>')

    # ========== 四、节奏画像 ==========
    html_parts.append('<section id="rhythm-profile" class="section">')
    html_parts.append('<h2>四、节奏画像</h2>')

    if features_list:
        total_events = sum(f.event_count for f in features_list)
        total_duration = sum(f.duration_seconds for f in features_list)
        total_night = sum(f.event_count * f.night_writing_ratio for f in features_list)
        avg_speed = sum(f.writing_speed for f in features_list) / len(features_list)
        avg_night_ratio = total_night / total_events if total_events > 0 else 0

        html_parts.append(f'''
            <h3>节奏特征统计</h3>
            <div class="anomaly-overview-grid">
                <div class="stat-card">
                    <div class="value">{len(features_list)}</div>
                    <div class="label">书写窗口数</div>
                </div>
                <div class="stat-card">
                    <div class="value">{total_events}</div>
                    <div class="label">总事件数</div>
                </div>
                <div class="stat-card">
                    <div class="value">{total_duration / 3600:.2f}</div>
                    <div class="label">总书写时长(小时)</div>
                </div>
                <div class="stat-card">
                    <div class="value">{avg_speed:.3f}</div>
                    <div class="label">平均书写速度(字符/秒)</div>
                </div>
                <div class="stat-card">
                    <div class="value">{avg_night_ratio:.1%}</div>
                    <div class="label">平均夜间比例</div>
                </div>
            </div>
        ''')

        # 嵌入雷达图
        if charts and 'radar' in charts:
            img_base64 = _fig_to_base64(charts['radar'])
            html_parts.append(f'''
                <div class="chart-container">
                    <h3>节奏雷达图</h3>
                    <img src="data:image/png;base64,{img_base64}" alt="节奏雷达图">
                </div>
            ''')

    else:
        html_parts.append('<p>数据不足，无法生成画像。</p>')

    html_parts.append('</section>')

    # ========== 五、节奏考古解读 ==========
    if change_point_result:
        html_parts.append('<section id="archaeology" class="section">')
        html_parts.append('<h2>五、节奏考古解读</h2>')

        narrative = generate_archaeology_narrative(
            doctor_id, features_list, change_point_result, anomaly_result
        )

        # 将Markdown叙事分段处理为HTML
        paragraphs = narrative.split('\n\n')
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if para.startswith('**') and ':' in para:
                # 标题段落
                title_end = para.index(':') + 1
                title = para[:title_end].replace('**', '').strip()
                content = para[title_end:].strip()
                html_parts.append(f'''
                    <div class="narrative">
                        <h4>{_escape_html(title)}</h4>
                        <p>{_escape_html(content)}</p>
                    </div>
                ''')
            else:
                html_parts.append(f'<p>{_escape_html(para)}</p>')

        # 嵌入变点时间线
        if charts and 'timeline' in charts:
            img_base64 = _fig_to_base64(charts['timeline'])
            html_parts.append(f'''
                <div class="chart-container">
                    <h3>变点时间线</h3>
                    <img src="data:image/png;base64,{img_base64}" alt="变点时间线">
                </div>
            ''')

        # 嵌入变点类型分布
        if charts and 'distribution' in charts:
            img_base64 = _fig_to_base64(charts['distribution'])
            html_parts.append(f'''
                <div class="chart-container">
                    <h3>变点类型分布</h3>
                    <img src="data:image/png;base64,{img_base64}" alt="变点类型分布">
                </div>
            ''')

        html_parts.append('</section>')

    # ========== 六、整改建议 ==========
    html_parts.append('<section id="suggestions" class="section">')
    html_parts.append('<h2>六、整改建议</h2>')

    suggestions = generate_remediation_suggestions(anomaly_result, change_point_result)
    suggestion_lines = suggestions.split('\n')

    for line in suggestion_lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('- **建议关注'):
            # 根据内容判断严重程度
            content = line.replace('- **建议关注**：', '').replace('**', '')
            if '突击补写' in content or '倒填' in content:
                badge_class = 'danger'
            elif '代写' in content:
                badge_class = 'warning'
            else:
                badge_class = ''

            html_parts.append(f'''
                <div class="suggestion-item {badge_class}">
                    <strong>建议关注：</strong> {_escape_html(content)}
                </div>
            ''')
        elif line.startswith('- 该医生'):
            content = line.replace('- ', '')
            html_parts.append(f'''
                <div class="suggestion-item">
                    <p>{_escape_html(content)}</p>
                </div>
            ''')

    html_parts.append('</section>')

    # ========== 附录：显著变点列表 ==========
    if change_point_result and change_point_result.significant_points:
        html_parts.append('<section id="appendix" class="section">')
        html_parts.append('<h2>附录：显著变点列表</h2>')

        html_parts.append('''
            <table class="anomaly-table">
                <thead>
                    <tr>
                        <th>时间</th>
                        <th>类型</th>
                        <th>置信度</th>
                        <th>间隔比</th>
                    </tr>
                </thead>
                <tbody>
        ''')

        for cp in change_point_result.significant_points[:10]:
            ts_str = cp.timestamp.strftime("%Y-%m-%d %H:%M") if cp.timestamp else "未知"
            html_parts.append(f'''
                    <tr>
                        <td>{ts_str}</td>
                        <td>{cp.change_type.value}</td>
                        <td>{cp.confidence:.2f}</td>
                        <td>{cp.speed_ratio:.2f}</td>
                    </tr>
            ''')

        html_parts.append('</tbody></table>')

        if len(change_point_result.significant_points) > 10:
            html_parts.append(f'<p style="margin-top: 10px; color: var(--text-secondary);">（共 {len(change_point_result.significant_points)} 个变点，仅显示前10个）</p>')

        html_parts.append('</section>')

    # HTML底部
    html_parts.append(_generate_html_footer())

    # 写入文件
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    html_content = '\n'.join(html_parts)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html_content)

    return str(output_file)


def generate_html_report_with_charts(
    output_path: str,
    doctor_id: str,
    features_list: List[RhythmFeatures],
    anomaly_result: AnomalyDetectionResult,
    change_point_result: Optional[ChangePointResult] = None,
    baseline: Optional[BaselineStats] = None,
    baseline_comparison: Optional[BaselineComparison] = None
) -> str:
    """生成带图表的HTML报告（自动生成所有图表）

    Args:
        output_path: 输出文件路径
        doctor_id: 医生ID
        features_list: 节奏特征列表
        anomaly_result: 异常检测结果
        change_point_result: 变点检测结果
        baseline: 基线对象
        baseline_comparison: 基线比对结果

    Returns:
        保存的文件路径
    """
    # 延迟导入可视化模块，避免循环依赖
    from .visualization import (
        plot_rhythm_radar,
        plot_change_point_timeline,
        plot_change_type_distribution
    )

    charts = {}

    # 生成雷达图
    if features_list:
        try:
            features = features_list[0]
            radar_fig = plot_rhythm_radar(features, baseline, baseline_comparison)
            charts['radar'] = radar_fig
        except Exception:
            pass

    # 生成变点时间线
    if change_point_result and features_list:
        try:
            timeline_fig = plot_change_point_timeline(features_list, change_point_result)
            charts['timeline'] = timeline_fig
        except Exception:
            pass

    # 生成变点类型分布
    if change_point_result and change_point_result.change_points:
        try:
            dist_fig = plot_change_type_distribution(change_point_result)
            charts['distribution'] = dist_fig
        except Exception:
            pass

    return generate_html_report(
        output_path=output_path,
        doctor_id=doctor_id,
        features_list=features_list,
        anomaly_result=anomaly_result,
        change_point_result=change_point_result,
        baseline=baseline,
        baseline_comparison=baseline_comparison,
        charts=charts
    )

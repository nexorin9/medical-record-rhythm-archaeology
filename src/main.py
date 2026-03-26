"""病历书写节奏考古器 - CLI入口"""

import click
import os
import sys
import pickle
import hashlib
from pathlib import Path
from typing import Optional, List, Dict, Tuple

import numpy as np
import pandas as pd

# 导入项目模块
from . import data_loader
from . import rhythm_features
from . import baseline
from . import change_point
from . import anomaly_detector
from . import visualization
from . import report_generator
from . import hospital_summary


# ============================================================================
# 缓存机制
# ============================================================================

class ComputationCache:
    """计算结果缓存管理器"""

    def __init__(self, cache_dir: str = "./.cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_key(self, doctor_id: str, data_hash: str, step: str) -> str:
        """生成缓存键

        Args:
            doctor_id: 医生ID
            data_hash: 数据哈希
            step: 计算步骤标识

        Returns:
            缓存键字符串
        """
        key_str = f"{doctor_id}_{data_hash}_{step}"
        return hashlib.md5(key_str.encode()).hexdigest()

    def _get_cache_path(self, cache_key: str) -> Path:
        """获取缓存文件路径"""
        return self.cache_dir / f"{cache_key}.pkl"

    def get(self, doctor_id: str, df: 'pd.DataFrame', step: str) -> Optional[any]:
        """获取缓存的计算结果

        Args:
            doctor_id: 医生ID
            df: DataFrame（用于计算数据哈希）
            step: 计算步骤标识

        Returns:
            缓存的结果，如不存在返回None
        """
        # 计算数据哈希
        data_hash = hashlib.md5(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()
        cache_key = self._get_cache_key(doctor_id, data_hash, step)
        cache_path = self._get_cache_path(cache_key)

        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except Exception:
                return None
        return None

    def set(self, doctor_id: str, df: 'pd.DataFrame', step: str, result: any) -> None:
        """保存计算结果到缓存

        Args:
            doctor_id: 医生ID
            df: DataFrame（用于计算数据哈希）
            step: 计算步骤标识
            result: 要缓存的结果
        """
        # 计算数据哈希
        data_hash = hashlib.md5(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()
        cache_key = self._get_cache_key(doctor_id, data_hash, step)
        cache_path = self._get_cache_path(cache_key)

        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(result, f)
        except Exception:
            pass  # 缓存失败不影响主流程

    def clear(self) -> None:
        """清空缓存目录"""
        import shutil
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)


def log(verbose: bool, msg: str):
    """ verbose模式打印日志 """
    if verbose:
        click.echo(msg)


def analyze_single_doctor(
    df: 'pd.DataFrame',
    doctor_id: str,
    output_dir: str,
    baseline_path: Optional[str],
    save_charts: bool,
    verbose: bool,
    fast: bool = False
) -> Tuple['anomaly_detector.AnomalyDetectionResult', 'rhythm_features.RhythmFeatures', 'change_point.ChangePointResult', Optional['baseline.BaselineStats']]:
    """分析单个医生的完整流程

    Returns:
        (anomaly_result, features_list, change_point_result, baseline)
    """
    log(verbose, f"\n[分析] 开始分析医生 {doctor_id}")

    # Step 1: 数据加载与验证
    log(verbose, f"  [1/7] 加载并验证数据...")
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    log(verbose, f"      共 {len(df_sorted)} 条记录")

    # Step 2: 提取节奏特征
    log(verbose, f"  [2/7] 提取节奏特征...")
    features_list, features_summary = rhythm_features.extract_features_per_session(
        df_sorted, doctor_id, "timestamp", None, 30
    )
    log(verbose, f"      识别出 {len(features_list)} 个书写窗口")

    # Step 3: 加载或构建基线
    log(verbose, f"  [3/7] 加载/构建基线...")
    if baseline_path:
        try:
            loaded_baseline = baseline.load_baseline(doctor_id, baseline_path)
            log(verbose, f"      已加载已有基线（样本数: {loaded_baseline.sample_count}）")
            baseline_obj = loaded_baseline
            is_loaded = True
        except baseline.BaselineLoadError as e:
            log(verbose, f"      未找到基线，构建新基线...")
            baseline_obj, features_list, is_loaded = baseline.load_or_build_baseline(
                df_sorted, doctor_id, baseline_path, "timestamp", None, 30
            )
    else:
        baseline_obj, features_list, is_loaded = baseline.load_or_build_baseline(
            df_sorted, doctor_id, baseline_path, "timestamp", None, 30
        )
    log(verbose, f"      基线构建完成（样本数: {baseline_obj.sample_count}）")

    # Step 4: 变点检测
    log(verbose, f"  [4/7] 检测变点...")
    # 为变点检测准备数据 - 需要inter-event-time序列
    inter_times, window_ids = rhythm_features.compute_inter_event_times(df_sorted, "timestamp", 30)
    df_sorted["inter_event_time"] = inter_times
    # 使用书写速度作为信号（速度 = 1/间隔）- 向量化计算
    inter_event_values = df_sorted["inter_event_time"].values
    df_sorted["writing_speed"] = np.where(
        inter_event_values > 0,
        1.0 / inter_event_values,
        0.0
    )
    # fast模式使用更高惩罚参数以减少变点数量，提升速度
    cp_penalty = 10.0 if fast else 3.0
    cp_result = change_point.detect_and_analyze_change_points(
        df_sorted, "timestamp", "writing_speed", pen=cp_penalty
    )
    log(verbose, f"      检测到 {cp_result.total_points} 个变点，{len(cp_result.significant_points)} 个显著变点")

    # Step 5: 异常检测
    log(verbose, f"  [5/7] 检测异常行为...")
    anomaly_result = anomaly_detector.detect_all_anomalies(
        df_sorted, doctor_id, baseline_obj, features_list, cp_result
    )
    log(verbose, f"      异常总分: {anomaly_result.total_score}/100")
    log(verbose, f"      突击补写: {anomaly_result.rush_writing_count} 次")
    log(verbose, f"      代写: {anomaly_result.ghost_writing_count} 次")
    log(verbose, f"      倒填: {anomaly_result.backdating_count} 次")
    log(verbose, f"      连续性中断: {anomaly_result.continuity_break_count} 次")

    # Step 6: 生成可视化（可选）
    if save_charts:
        log(verbose, f"  [6/7] 生成可视化图表...")
        _save_charts(doctor_id, features_list, cp_result, anomaly_result, baseline_obj, output_dir, verbose)

    # Step 7: 生成报告
    log(verbose, f"  [7/7] 生成分析报告...")
    report_file = _save_report(
        doctor_id, features_list, anomaly_result, cp_result, baseline_obj, output_dir
    )
    log(verbose, f"      报告已保存: {report_file}")

    return anomaly_result, features_list, cp_result, baseline_obj


def _save_charts(
    doctor_id: str,
    features_list: List['rhythm_features.RhythmFeatures'],
    cp_result: 'change_point.ChangePointResult',
    anomaly_result: 'anomaly_detector.AnomalyDetectionResult',
    baseline_obj: Optional['baseline.BaselineStats'],
    output_dir: str,
    verbose: bool
):
    """保存可视化图表"""
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端

    output_path = Path(output_dir)
    charts_dir = output_path / "charts" / doctor_id
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 如果有多个窗口，取第一个（主窗口）用于雷达图
    main_features = features_list[0] if features_list else None

    # 1. 节奏雷达图
    if main_features:
        try:
            fig = visualization.plot_rhythm_radar(
                main_features, baseline_obj, None,
                title=f"医生 {doctor_id} 书写节奏雷达图"
            )
            visualization.save_radar_chart(fig, str(charts_dir / f"{doctor_id}_radar.png"))
            plt_close(fig)
        except Exception as e:
            log(verbose, f"      雷达图生成失败: {e}")

    # 2. 变点时间线
    if features_list and cp_result.change_points:
        try:
            fig = visualization.plot_change_point_timeline(
                features_list, cp_result, anomaly_result,
                title=f"医生 {doctor_id} 书写节奏变点时间线"
            )
            visualization.save_timeline_chart(fig, str(charts_dir / f"{doctor_id}_timeline.png"))
            plt_close(fig)
        except Exception as e:
            log(verbose, f"      变点时间线生成失败: {e}")

    # 3. 变点类型分布图
    if cp_result.change_points:
        try:
            fig = visualization.plot_change_type_distribution(
                cp_result, None,
                title=f"医生 {doctor_id} 变点类型分布"
            )
            visualization.save_distribution_chart(fig, str(charts_dir / f"{doctor_id}_distribution.png"))
            plt_close(fig)
        except Exception as e:
            log(verbose, f"      变点分布图生成失败: {e}")


def plt_close(fig):
    """安全关闭matplotlib figure"""
    import matplotlib.pyplot as plt
    try:
        plt.close(fig)
    except Exception:
        pass


def _save_report(
    doctor_id: str,
    features_list: List['rhythm_features.RhythmFeatures'],
    anomaly_result: 'anomaly_detector.AnomalyDetectionResult',
    cp_result: Optional['change_point.ChangePointResult'],
    baseline_obj: Optional['baseline.BaselineStats'],
    output_dir: str
) -> str:
    """保存分析报告"""
    output_path = Path(output_dir)
    reports_dir = output_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_file = reports_dir / f"{doctor_id}_report.md"

    report_generator.save_report(
        str(report_file),
        doctor_id,
        features_list,
        anomaly_result,
        cp_result,
        baseline_obj,
        None
    )

    return str(report_file)


def run_single_mode(
    input_path: str,
    output_dir: str,
    doctor_id: Optional[str],
    baseline_path: Optional[str],
    save_charts: bool,
    verbose: bool,
    fast: bool = False
):
    """单医生分析模式"""
    log(verbose, "\n[模式] 单医生分析模式")

    # 加载数据
    log(verbose, f"\n[数据] 加载文件: {input_path}")
    df = data_loader.load_and_validate(input_path, doctor_id)

    # 获取医生列表
    doctors = data_loader.get_doctor_list(df)
    log(verbose, f"[数据] 数据中共有 {len(doctors)} 位医生")

    # 如果未指定医生，取第一个
    target_doctor = doctor_id if doctor_id else doctors[0]
    log(verbose, f"[分析] 目标医生: {target_doctor}")

    # 过滤该医生的数据
    df_doctor = data_loader.filter_by_doctor(df, target_doctor)

    # 执行分析
    analyze_single_doctor(
        df_doctor, target_doctor, output_dir,
        baseline_path, save_charts, verbose, fast
    )


def run_batch_mode(
    input_path: str,
    output_dir: str,
    baseline_path: Optional[str],
    save_charts: bool,
    verbose: bool,
    fast: bool = False
):
    """批量医生分析模式"""
    import pandas as pd

    log(verbose, "\n[模式] 批量医生分析模式")

    # 加载数据
    log(verbose, f"\n[数据] 加载文件: {input_path}")
    df = data_loader.load_and_validate(input_path)

    # 获取所有医生
    doctors = data_loader.get_doctor_list(df)
    log(verbose, f"[数据] 数据中共有 {len(doctors)} 位医生")

    output_path = Path(output_dir)
    all_results = []

    # 分析每位医生
    for i, doc_id in enumerate(doctors, 1):
        log(verbose, f"\n[{i}/{len(doctors)}] 分析医生 {doc_id}...")

        df_doctor = data_loader.filter_by_doctor(df, doc_id)

        try:
            anomaly_result, features_list, cp_result, baseline_obj = analyze_single_doctor(
                df_doctor, doc_id, output_dir,
                baseline_path, save_charts, verbose, fast
            )
            all_results.append(anomaly_result)
        except Exception as e:
            log(verbose, f"      医生 {doc_id} 分析失败: {e}")
            continue

    # 生成汇总报告
    if all_results:
        log(verbose, f"\n[汇总] 生成批量分析汇总...")
        _save_batch_summary(all_results, output_dir, verbose)


def run_hospital_mode(
    input_path: str,
    output_dir: str,
    baseline_path: Optional[str],
    save_charts: bool,
    verbose: bool,
    fast: bool = False
):
    """全院分析模式"""
    import pandas as pd

    log(verbose, "\n[模式] 全院分析模式")

    # 加载数据
    log(verbose, f"\n[数据] 加载文件: {input_path}")
    df = data_loader.load_and_validate(input_path)

    # 获取所有医生
    doctors = data_loader.get_doctor_list(df)
    log(verbose, f"[数据] 数据中共有 {len(doctors)} 位医生")

    all_anomaly_results = []

    # Step 1: 分析每位医生
    log(verbose, f"\n[Step 1] 开始逐医生分析...")
    for i, doc_id in enumerate(doctors, 1):
        log(verbose, f"\n[{i}/{len(doctors)}] 分析医生 {doc_id}...")

        df_doctor = data_loader.filter_by_doctor(df, doc_id)

        try:
            anomaly_result, features_list, cp_result, baseline_obj = analyze_single_doctor(
                df_doctor, doc_id, output_dir,
                baseline_path, save_charts, verbose, fast
            )
            all_anomaly_results.append(anomaly_result)
        except Exception as e:
            log(verbose, f"      医生 {doc_id} 分析失败: {e}")
            continue

    # Step 2: 全院汇总
    log(verbose, f"\n[Step 2] 全院异常汇总...")
    if all_anomaly_results:
        hospital_summary_result = hospital_summary.generate_hospital_summary(
            "全院",
            all_anomaly_results,
            None
        )

        log(verbose, f"      全院书写健康度评分: {hospital_summary_result.overall_health_score}/100")
        log(verbose, f"      异常医生数: {hospital_summary_result.doctors_with_anomaly}/{hospital_summary_result.total_doctors}")
        log(verbose, f"      异常类型分布: 突击补写 {hospital_summary_result.anomaly_type_distribution.get('rush_writing', 0)}, "
                    f"代写 {hospital_summary_result.anomaly_type_distribution.get('ghost_writing', 0)}, "
                    f"倒填 {hospital_summary_result.anomaly_type_distribution.get('backdating', 0)}, "
                    f"连续性中断 {hospital_summary_result.anomaly_type_distribution.get('continuity_break', 0)}")

        # 保存全院汇总
        log(verbose, f"\n[Step 3] 保存全院汇总...")
        output_path = Path(output_dir)
        summary_files = hospital_summary.save_hospital_summary(
            hospital_summary_result,
            str(output_path / "hospital_summary"),
            include_charts=save_charts
        )

        for key, file_path in summary_files.items():
            log(verbose, f"      {key}: {file_path}")

        # 生成全院报告
        _save_hospital_report(hospital_summary_result, output_dir, verbose)
    else:
        log(verbose, "      未收集到任何分析结果")


def _save_batch_summary(
    results: List['anomaly_detector.AnomalyDetectionResult'],
    output_dir: str,
    verbose: bool
):
    """保存批量分析汇总"""
    output_path = Path(output_dir)
    summary_file = output_path / "batch_summary.md"

    lines = []
    lines.append("# 批量分析汇总报告")
    lines.append("")
    lines.append(f"**生成时间**: {__import__('pandas').Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append(f"**分析医生数**: {len(results)}")
    lines.append("")

    # 按异常分数排序
    sorted_results = sorted(results, key=lambda x: x.total_score, reverse=True)

    lines.append("## 异常医生排行榜")
    lines.append("")
    lines.append("| 排名 | 医生ID | 异常总分 | 突击补写 | 代写 | 倒填 | 连续性中断 |")
    lines.append("|------|--------|----------|----------|------|------|------------|")

    for i, result in enumerate(sorted_results, 1):
        lines.append(f"| {i} | {result.doctor_id} | {result.total_score} | "
                    f"{result.rush_writing_count} | {result.ghost_writing_count} | "
                    f"{result.backdating_count} | {result.continuity_break_count} |")

    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

    log(verbose, f"      汇总报告: {summary_file}")


def _save_hospital_report(
    summary: 'hospital_summary.HospitalAnomalySummary',
    output_dir: str,
    verbose: bool
):
    """保存全院汇总Markdown报告"""
    output_path = Path(output_dir)
    report_file = output_path / "hospital_report.md"

    lines = []
    lines.append("# 全院病历书写健康度汇总报告")
    lines.append("")
    lines.append(f"**生成时间**: {__import__('pandas').Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**分析医生数**: {summary.total_doctors}")
    lines.append("")

    # 健康度评分
    lines.append("## 全院书写健康度评分")
    lines.append("")
    lines.append(f"**综合评分**: {summary.overall_health_score}/100")
    lines.append("")

    if summary.overall_health_score >= 80:
        lines.append("全院书写健康度良好，大部分医生书写节奏正常。")
    elif summary.overall_health_score >= 60:
        lines.append("全院书写健康度中等，建议关注部分异常医生。")
    else:
        lines.append("全院书写健康度偏低，建议重点排查异常情况。")

    lines.append("")

    # 异常统计
    lines.append("## 异常统计")
    lines.append("")
    lines.append(f"- 异常医生数: {summary.doctors_with_anomaly}")
    lines.append(f"- 异常类型分布:")
    lines.append(f"  - 突击补写: {summary.anomaly_type_distribution.get('rush_writing', 0)} 例")
    lines.append(f"  - 代写: {summary.anomaly_type_distribution.get('ghost_writing', 0)} 例")
    lines.append(f"  - 倒填: {summary.anomaly_type_distribution.get('backdating', 0)} 例")
    lines.append(f"  - 连续性中断: {summary.anomaly_type_distribution.get('continuity_break', 0)} 例")
    lines.append("")

    # 严重程度分布
    lines.append("## 严重程度分布")
    lines.append("")
    lines.append(f"- 严重: {summary.anomaly_severity_distribution.get('严重', 0)} 人")
    lines.append(f"- 较高: {summary.anomaly_severity_distribution.get('较高', 0)} 人")
    lines.append(f"- 中等: {summary.anomaly_severity_distribution.get('中等', 0)} 人")
    lines.append(f"- 轻微: {summary.anomaly_severity_distribution.get('轻微', 0)} 人")
    lines.append(f"- 正常: {summary.anomaly_severity_distribution.get('正常', 0)} 人")
    lines.append("")

    # 排行榜
    ranked = hospital_summary.rank_doctors_by_anomaly(summary.doctor_summaries, 10)

    lines.append("## 重点关注医生（Top 10）")
    lines.append("")
    lines.append("| 排名 | 医生ID | 异常评分 | 主要异常 | 严重程度 |")
    lines.append("|------|--------|----------|----------|----------|")

    for i, doc in enumerate(ranked, 1):
        lines.append(f"| {i} | {doc.doctor_id} | {doc.total_score} | {doc.main_anomaly_type} | {doc.severity_level} |")

    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

    log(verbose, f"      全院报告: {report_file}")


# ============================================================================
# 增量分析相关函数
# ============================================================================

def detect_new_records(
    df: 'pd.DataFrame',
    baseline: 'baseline.BaselineStats',
    timestamp_col: str = "timestamp"
) -> 'pd.DataFrame':
    """识别比基线更新时间更新的记录

    Args:
        df: 完整数据DataFrame
        baseline: 医生基线对象
        timestamp_col: 时间戳列名

    Returns:
        只包含新记录的DataFrame
    """
    if baseline.last_update_time is None:
        # 没有基线更新时间，说明是新建基线，返回所有数据
        return df

    # 解析基线最后更新时间
    last_update = pd.to_datetime(baseline.last_update_time)

    # 过滤出新数据（时间戳 > 基线最后更新时间）
    new_records = df[df[timestamp_col] > last_update]

    return new_records


def get_doctor_last_update_time(
    doctor_id: str,
    baseline_dir: str = "./baselines"
) -> Optional[str]:
    """获取医生基线的最后更新时间

    Args:
        doctor_id: 医生ID
        baseline_dir: 基线目录

    Returns:
        最后更新时间字符串，或None（如果不存在）
    """
    try:
        bl = baseline.load_baseline(doctor_id, baseline_dir)
        return bl.last_update_time
    except baseline.BaselineLoadError:
        return None


def incremental_anomaly_detection(
    df: 'pd.DataFrame',
    doctor_id: str,
    baseline: 'baseline.BaselineStats',
    timestamp_col: str = "timestamp",
    char_col: Optional[str] = None,
    gap_threshold_minutes: int = 30
) -> Tuple['anomaly_detector.AnomalyDetectionResult', 'rhythm_features.RhythmFeatures', 'change_point.ChangePointResult', 'pd.DataFrame']:
    """对增量数据执行异常检测

    Args:
        df: 新增时间戳数据
        doctor_id: 医生ID
        baseline: 基线对象
        timestamp_col: 时间戳列名
        char_col: 字符数列名
        gap_threshold_minutes: 窗口间隔阈值

    Returns:
        (anomaly_result, features, change_point_result, new_records_df)
    """
    # 按时间排序
    df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)

    # 提取新数据的节奏特征
    features_list, features_summary = rhythm_features.extract_features_per_session(
        df_sorted, doctor_id, timestamp_col, char_col, gap_threshold_minutes
    )

    # 如果没有新书写窗口，创建空结果
    if not features_list:
        # 返回空结果
        empty_features = rhythm_features.RhythmFeatures(
            doctor_id=doctor_id,
            window_id=0,
            start_time=df_sorted[timestamp_col].min() if len(df_sorted) > 0 else None,
            end_time=df_sorted[timestamp_col].max() if len(df_sorted) > 0 else None,
            event_count=0,
            mean_inter_event_time=0.0,
            std_inter_event_time=0.0,
            median_inter_event_time=0.0,
            writing_speed=0.0,
            pause_frequency=0.0,
            night_writing_ratio=0.0,
            day_writing_ratio=0.0,
            pause_q25=0.0,
            pause_q50=0.0,
            pause_q75=0.0,
            pause_q90=0.0,
            pause_q95=0.0
        )
        features_list = [empty_features]

    main_features = features_list[0]

    # 计算变点（对新数据）
    inter_times, window_ids = rhythm_features.compute_inter_event_times(df_sorted, timestamp_col, gap_threshold_minutes)
    df_sorted["inter_event_time"] = inter_times
    # 向量化计算书写速度
    inter_event_values = df_sorted["inter_event_time"].values
    df_sorted["writing_speed"] = np.where(
        inter_event_values > 0,
        1.0 / inter_event_values,
        0.0
    )

    if len(df_sorted) >= 2:
        cp_result = change_point.detect_and_analyze_change_points(
            df_sorted, timestamp_col, "writing_speed"
        )
    else:
        # 数据太少，无法做变点检测
        cp_result = change_point.ChangePointResult(
            change_points=[],
            significant_points=[],
            total_points=0,
            change_type_counts={'acceleration': 0, 'deceleration': 0, 'interruption': 0, 'unknown': 0},
            clusters=[]
        )

    # 异常检测
    anomaly_result = anomaly_detector.detect_all_anomalies(
        df_sorted, doctor_id, baseline, features_list, cp_result
    )

    return anomaly_result, main_features, cp_result, df_sorted


def generate_incremental_report(
    doctor_id: str,
    new_anomaly_result: 'anomaly_detector.AnomalyDetectionResult',
    previous_score: Optional[float],
    new_records_count: int,
    last_update_time: str,
    output_dir: str
) -> str:
    """生成增量分析报告

    Args:
        doctor_id: 医生ID
        new_anomaly_result: 新数据异常检测结果
        previous_score: 上次异常评分（如果有）
        new_records_count: 新记录数
        last_update_time: 基线最后更新时间
        output_dir: 输出目录

    Returns:
        报告文件路径
    """
    import pandas as pd

    output_path = Path(output_dir)
    reports_dir = output_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_file = reports_dir / f"{doctor_id}_incremental_report.md"

    lines = []
    lines.append(f"# 增量分析报告 - 医生 {doctor_id}")
    lines.append("")
    lines.append(f"**生成时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**增量时间范围**: {last_update_time} 之后的新数据")
    lines.append(f"**新增记录数**: {new_records_count}")
    lines.append("")

    # 增量摘要
    lines.append("## 增量分析摘要")
    lines.append("")

    if previous_score is not None:
        score_diff = new_anomaly_result.total_score - previous_score
        score_diff_str = f"+{score_diff:.1f}" if score_diff >= 0 else f"{score_diff:.1f}"
        lines.append(f"- 异常评分变化: {previous_score:.1f} → {new_anomaly_result.total_score:.1f} ({score_diff_str})")
    else:
        lines.append(f"- 当前异常评分: {new_anomaly_result.total_score:.1f}")

    lines.append(f"- 新增书写窗口: {new_anomaly_result.window_count}")
    lines.append("")

    # 新异常检测结果
    lines.append("## 异常检测结果")
    lines.append("")
    lines.append(f"- 突击补写: {new_anomaly_result.rush_writing_count} 次")
    lines.append(f"- 代写嫌疑: {new_anomaly_result.ghost_writing_count} 次")
    lines.append(f"- 倒填嫌疑: {new_anomaly_result.backdating_count} 次")
    lines.append(f"- 连续性中断: {new_anomaly_result.continuity_break_count} 次")
    lines.append("")

    # 风险评估
    if new_anomaly_result.total_score >= 70:
        risk_level = "高风险"
    elif new_anomaly_result.total_score >= 50:
        risk_level = "中等风险"
    elif new_anomaly_result.total_score >= 30:
        risk_level = "低风险"
    else:
        risk_level = "正常"

    lines.append(f"**风险等级**: {risk_level}")
    lines.append("")

    # 异常事件列表（如果有）
    if new_anomaly_result.anomaly_events:
        lines.append("## 新增异常事件")
        lines.append("")
        lines.append("| 时间 | 类型 | 严重程度 | 描述 |")
        lines.append("|------|------|----------|------|")

        for event in new_anomaly_result.anomaly_events:
            lines.append(f"| {event.timestamp} | {event.anomaly_type.value} | {event.severity.value} | {event.description} |")

        lines.append("")

    # 建议
    lines.append("## 建议")
    lines.append("")

    if new_anomaly_result.total_score >= 50:
        lines.append("建议关注近期书写行为，核实是否存在异常情况。")
    else:
        lines.append("本次增量数据未发现明显异常。")

    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

    return str(report_file)


def run_incremental_mode(
    input_path: str,
    output_dir: str,
    baseline_path: Optional[str],
    doctor_id: Optional[str],
    save_charts: bool,
    verbose: bool,
    fast: bool = False
):
    """增量分析模式 - 只分析新增数据

    流程：
    1. 加载新数据
    2. 对每个医生：
       a. 加载已有基线（如果有）
       b. 识别基线时间之后的新记录
       c. 对新记录执行异常检测
       d. 生成增量报告
    """
    import pandas as pd

    log(verbose, "\n[模式] 增量分析模式")

    # 加载新数据
    log(verbose, f"\n[数据] 加载文件: {input_path}")
    df = data_loader.load_and_validate(input_path)

    # 获取所有医生
    doctors = data_loader.get_doctor_list(df)
    log(verbose, f"[数据] 数据中共有 {len(doctors)} 位医生")

    # 如果指定了医生，只分析该医生
    target_doctors = [doctor_id] if doctor_id else doctors

    all_incremental_results = []

    for doc_id in target_doctors:
        if doc_id not in doctors:
            log(verbose, f"\n[跳过] 医生 {doc_id} 不在数据中")
            continue

        log(verbose, f"\n[增量分析] 医生 {doc_id}...")

        # 过滤该医生的数据
        df_doctor = data_loader.filter_by_doctor(df, doc_id)

        # 尝试加载基线
        baseline_dir = baseline_path or "./baselines"
        baseline_exists = True
        try:
            bl = baseline.load_baseline(doc_id, baseline_dir)
            log(verbose, f"      已加载基线，最后更新: {bl.last_update_time or '未知'}")
        except baseline.BaselineLoadError:
            baseline_exists = False
            bl = None
            log(verbose, f"      未找到基线，将对新数据构建基线")

        # 识别新记录
        if bl and bl.last_update_time:
            new_records = detect_new_records(df_doctor, bl)
            log(verbose, f"      新增记录数: {len(new_records)} / {len(df_doctor)}")
        else:
            # 没有基线，所有数据都是新的
            new_records = df_doctor
            log(verbose, f"      新记录数: {len(new_records)}")

        if len(new_records) == 0:
            log(verbose, f"      无新数据，跳过")
            continue

        # 如果有基线，执行增量异常检测
        if baseline_exists and bl:
            # 增量检测
            anomaly_result, features, cp_result, new_records_df = incremental_anomaly_detection(
                new_records, doc_id, bl
            )

            # 获取上次评分（从基线计算，简化处理）
            previous_score = bl.overall_writing_speed * 10 if bl else None  # 简化估计

            # 生成增量报告
            report_file = generate_incremental_report(
                doc_id,
                anomaly_result,
                previous_score,
                len(new_records),
                bl.last_update_time or "未知",
                output_dir
            )
            log(verbose, f"      增量报告: {report_file}")
            log(verbose, f"      新异常评分: {anomaly_result.total_score}/100")

            all_incremental_results.append(anomaly_result)

            # 可选保存图表
            if save_charts:
                log(verbose, f"      生成可视化...")
                _save_charts(doc_id, [features], cp_result, anomaly_result, bl, output_dir, verbose)

        else:
            # 没有基线，使用全量数据构建初始基线
            log(verbose, f"      无基线，使用全量数据构建初始基线...")
            # 使用 df_doctor（全量数据）而非 new_records 来构建初始基线
            anomaly_result, features_list, cp_result, new_bl = analyze_single_doctor(
                df_doctor, doc_id, output_dir,
                None, save_charts, verbose, fast
            )

            # 设置最后更新时间并保存基线
            if new_bl:
                # 使用全量数据的最大时间戳作为最后更新时间
                last_ts = df_doctor["timestamp"].max()
                new_bl.last_update_time = last_ts.strftime('%Y-%m-%d %H:%M:%S') if pd.notna(last_ts) else None
                try:
                    baseline.save_baseline_with_version(new_bl, baseline_dir, doc_id)
                    log(verbose, f"      基线已保存")
                except Exception as e:
                    log(verbose, f"      基线保存失败: {e}")

    # 生成汇总（如果分析了多个医生）
    if len(all_incremental_results) > 1:
        log(verbose, f"\n[汇总] 生成增量分析汇总...")
        _save_batch_summary(all_incremental_results, output_dir, verbose)


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """病历书写节奏考古器

    从病历书写时间戳序列中提取医生个人书写节奏（速度分布、间隔矩阵、变点），
    检测突击补写、代写、倒填等异常行为，输出书写节奏考古报告。
    """
    pass


@cli.command()
@click.option(
    "--input",
    "-i",
    "input_path",
    type=click.Path(exists=True),
    required=True,
    help="输入CSV文件路径（必须包含：doctor_id, timestamp, event_type, patient_id字段）",
)
@click.option(
    "--output",
    "-o",
    "output_dir",
    type=click.Path(),
    default="./output",
    help="输出目录路径（默认：./output）",
)
@click.option(
    "--doctor-id",
    "-d",
    "doctor_id",
    type=str,
    default=None,
    help="指定医生ID（不指定则分析所有医生）",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="显示详细日志输出",
)
@click.option(
    "--mode",
    "-m",
    type=click.Choice(["single", "batch", "hospital"]),
    default="single",
    help="分析模式：single=单医生，batch=多医生，hospital=全院",
)
@click.option(
    "--baseline-path",
    "-b",
    "baseline_path",
    type=click.Path(),
    default=None,
    help="基线文件路径（目录或JSON文件）",
)
@click.option(
    "--save-charts",
    is_flag=True,
    default=True,
    help="保存图表到输出目录",
)
@click.option(
    "--report-only",
    is_flag=True,
    default=False,
    help="只生成报告，不保存图表",
)
@click.option(
    "--incremental",
    is_flag=True,
    default=False,
    help="增量分析模式：只分析比基线更新的数据",
)
@click.option(
    "--fast",
    is_flag=True,
    default=False,
    help="快速模式：跳过可视化，使用更高惩罚参数提升变点检测速度（适合大数据量）",
)
def analyze(
    input_path,
    output_dir,
    doctor_id,
    verbose,
    mode,
    baseline_path,
    save_charts,
    report_only,
    incremental,
    fast,
):
    """执行病历书写节奏分析

    示例:
        # 单医生分析
        python -m src.main analyze -i data/sample.csv -d D001 -v

        # 全院分析
        python -m src.main analyze -i data/sample.csv -m hospital -v -o ./output

        # 使用已有基线
        python -m src.main analyze -i data/sample.csv -d D001 -b ./baselines -v

        # 增量分析（只分析基线后的新数据）
        python -m src.main analyze -i data/new_records.csv -d D001 --incremental -v

        # 快速模式（适合大数据量）
        python -m src.main analyze -i data/large.csv -m hospital --fast -v
    """
    # 处理 report-only 模式
    if report_only:
        save_charts = False

    # 处理 fast 模式
    if fast:
        save_charts = False  # 跳过可视化

    if verbose:
        click.echo("=" * 60)
        click.echo("病历书写节奏考古器 v0.1.0")
        click.echo("=" * 60)

    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if verbose:
        click.echo(f"\n[配置]")
        click.echo(f"  输入文件: {input_path}")
        click.echo(f"  输出目录: {output_dir}")
        click.echo(f"  分析模式: {mode}" + (" (增量)" if incremental else ""))
        if doctor_id:
            click.echo(f"  指定医生: {doctor_id}")
        if baseline_path:
            click.echo(f"  基线路径: {baseline_path}")
        click.echo(f"  保存图表: {save_charts}")

    try:
        if incremental:
            # 增量分析模式
            run_incremental_mode(input_path, output_dir, baseline_path, doctor_id, save_charts, verbose, fast)
        elif mode == "single":
            run_single_mode(input_path, output_dir, doctor_id, baseline_path, save_charts, verbose, fast)
        elif mode == "batch":
            run_batch_mode(input_path, output_dir, baseline_path, save_charts, verbose, fast)
        elif mode == "hospital":
            run_hospital_mode(input_path, output_dir, baseline_path, save_charts, verbose, fast)
    except data_loader.DataLoadError as e:
        click.echo(f"\n[错误] 数据加载失败: {e}", err=True)
        sys.exit(1)
    except data_loader.SchemaValidationError as e:
        click.echo(f"\n[错误] 数据格式验证失败: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"\n[错误] 分析过程发生异常: {e}", err=True)
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

    if verbose:
        click.echo("\n" + "=" * 60)
        click.echo("分析完成")
        click.echo("=" * 60)
    else:
        click.echo("分析完成")


# 保留 main 作为别名指向 cli (兼容旧用法)
def main(
    input_path=None,
    output_dir=None,
    doctor_id=None,
    verbose=None,
    mode=None,
    baseline_path=None,
    save_charts=None,
    report_only=None,
    incremental=None,
):
    """兼容旧用法的入口点"""
    # 如果没有任何参数，显示帮助
    if input_path is None:
        ctx = click.make_pass_context_class()(None)
        ctx.invoke(cli, standalone_mode=False)
        return
    # 否则执行分析
    analyze(
        input_path=input_path,
        output_dir=output_dir or "./output",
        doctor_id=doctor_id,
        verbose=verbose or False,
        mode=mode or "single",
        baseline_path=baseline_path,
        save_charts=save_charts if save_charts is not None else True,
        report_only=report_only or False,
        incremental=incremental or False,
    )


# ============================================================================
# 基线库管理子命令
# ============================================================================

@cli.group(name="baseline")
def baseline_group():
    """基线库管理命令"""
    pass


@baseline_group.command(name="list")
@click.option(
    "--baseline-dir",
    "-b",
    "baseline_dir",
    type=click.Path(),
    default="./baselines",
    help="基线文件目录（默认：./baselines）",
)
def list_baselines_cmd(baseline_dir):
    """列出所有已保存的医生基线"""
    baselines = baseline.list_baselines(baseline_dir)

    if not baselines:
        click.echo("未找到任何基线文件")
        return

    click.echo(f"\n{'医生ID':<12} {'版本':<8} {'样本数':<8} {'创建时间':<20} {'书写速度':<10} {'夜间比例':<10}")
    click.echo("-" * 80)

    for b in baselines:
        version_str = str(b['version'])
        created_time = b.get('created_time', 'N/A')
        if created_time and created_time != 'N/A' and len(created_time) > 19:
            created_time = created_time[:19]
        click.echo(
            f"{b['doctor_id']:<12} {version_str:<8} {b.get('sample_count', 0):<8} "
            f"{created_time:<20} {b.get('overall_writing_speed', 0):<10.2f} "
            f"{b.get('overall_night_ratio', 0):<10.2f}"
        )

    click.echo(f"\n共 {len(baselines)} 个基线")


@baseline_group.command(name="delete")
@click.option(
    "--baseline-dir",
    "-b",
    "baseline_dir",
    type=click.Path(),
    default="./baselines",
    help="基线文件目录（默认：./baselines）",
)
@click.option(
    "--doctor-id",
    "-d",
    "doctor_id",
    type=str,
    required=True,
    help="医生ID（必需）",
)
@click.option(
    "--version",
    "-v",
    "version",
    type=int,
    default=None,
    help="指定版本号（不指定则删除所有版本）",
)
@click.option(
    "--force",
    "-f",
    is_flag=True,
    default=False,
    help="跳过确认提示",
)
def delete_baseline_cmd(baseline_dir, doctor_id, version, force):
    """删除指定医生的基线"""
    # 确认删除
    if not force:
        if version:
            confirm = click.confirm(f"确定要删除医生 {doctor_id} 的基线版本 v{version} 吗？")
        else:
            confirm = click.confirm(f"确定要删除医生 {doctor_id} 的所有基线版本吗？")

        if not confirm:
            click.echo("取消删除")
            return

    deleted = baseline.delete_baseline(doctor_id, baseline_dir, version)

    if deleted:
        click.echo(f"已删除 {len(deleted)} 个文件：")
        for f in deleted:
            click.echo(f"  - {f}")
    else:
        click.echo(f"未找到医生 {doctor_id} 的基线")


@baseline_group.command(name="update")
@click.option(
    "--baseline-dir",
    "-b",
    "baseline_dir",
    type=click.Path(),
    default="./baselines",
    help="基线文件目录（默认：./baselines）",
)
@click.option(
    "--doctor-id",
    "-d",
    "doctor_id",
    type=str,
    required=True,
    help="医生ID（必需）",
)
@click.option(
    "--input",
    "-i",
    "input_path",
    type=click.Path(exists=True),
    required=True,
    help="新数据CSV文件路径",
)
@click.option(
    "--sliding-window",
    "-s",
    "sliding_window_size",
    type=int,
    default=100,
    help="滑动窗口大小（默认：100）",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    default=False,
    help="显示详细输出",
)
def update_baseline_cmd(baseline_dir, doctor_id, input_path, sliding_window_size, verbose):
    """用新数据更新已有基线（滑动窗口方式）"""
    if verbose:
        click.echo(f"正在更新医生 {doctor_id} 的基线...")
        click.echo(f"  数据文件: {input_path}")
        click.echo(f"  基线目录: {baseline_dir}")
        click.echo(f"  滑动窗口: {sliding_window_size}")

    try:
        # 加载新数据
        df = data_loader.load_and_validate(input_path, doctor_id)

        # 过滤该医生的数据
        df_doctor = data_loader.filter_by_doctor(df, doctor_id)

        if len(df_doctor) == 0:
            click.echo(f"错误: 数据中没有医生 {doctor_id} 的记录", err=True)
            return

        # 更新基线
        updated_baseline, success = baseline.update_baseline(
            df_doctor,
            doctor_id,
            baseline_dir,
            "timestamp",
            None,
            30,
            sliding_window_size
        )

        if not success:
            click.echo("基线更新失败", err=True)
            return

        # 保存新版本
        new_file = baseline.save_baseline_with_version(updated_baseline, baseline_dir, doctor_id)
        latest_version = baseline.get_latest_version(doctor_id, baseline_dir)

        if verbose:
            click.echo(f"\n基线更新成功!")
            click.echo(f"  医生ID: {doctor_id}")
            click.echo(f"  新版本: v{latest_version}")
            click.echo(f"  样本数: {updated_baseline.sample_count}")
            click.echo(f"  保存位置: {new_file}")
        else:
            click.echo(f"基线已更新: 医生 {doctor_id} -> v{latest_version}")

    except data_loader.DataLoadError as e:
        click.echo(f"数据加载失败: {e}", err=True)
    except data_loader.SchemaValidationError as e:
        click.echo(f"数据格式验证失败: {e}", err=True)
    except Exception as e:
        click.echo(f"更新失败: {e}", err=True)
        if verbose:
            import traceback
            traceback.print_exc()


@baseline_group.command(name="versions")
@click.option(
    "--baseline-dir",
    "-b",
    "baseline_dir",
    type=click.Path(),
    default="./baselines",
    help="基线文件目录（默认：./baselines）",
)
def baseline_versions_cmd(baseline_dir):
    """显示所有医生的基线版本信息"""
    versions = baseline.baseline_versioning(baseline_dir)

    if not versions:
        click.echo("未找到任何基线版本信息")
        return

    click.echo("\n医生基线版本信息:")
    click.echo("-" * 40)

    for doctor_id, version_list in sorted(versions.items()):
        version_str = ", ".join([str(v) for v in version_list])
        click.echo(f"  {doctor_id}: {version_str}")

    click.echo(f"\n共 {len(versions)} 位医生有基线")


if __name__ == "__main__":
    cli()


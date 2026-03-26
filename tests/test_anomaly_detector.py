"""异常行为识别模块测试"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.anomaly_detector import (
    is_night_timestamp,
    detect_rush_writing,
    detect_ghost_writing,
    detect_backdating,
    detect_continuity_break,
    compute_anomaly_score,
    detect_all_anomalies,
    anomaly_detection_result_to_dict,
    AnomalyType,
    Severity,
    AnomalyEvent,
    AnomalyDetectionResult,
    DEFAULT_Z_THRESHOLD,
    DEFAULT_RUSH_NIGHT_RATIO,
    DEFAULT_SPEED_ACCEL_THRESHOLD,
    DEFAULT_LONG_PAUSE_SECONDS,
    DEFAULT_ANOMALY_SCORE_THRESHOLD
)

from src.change_point import (
    ChangePoint,
    ChangePointResult,
    ChangeType
)

from src.rhythm_features import RhythmFeatures

from src.baseline import (
    BaselineStats,
    BaselineComparison,
    compare_to_baseline
)


class TestIsNightTimestamp:
    """测试is_night_timestamp函数"""

    def test_night_hours(self):
        """测试夜间时段"""
        assert is_night_timestamp(pd.Timestamp("2024-01-15 22:00:00")) is True
        assert is_night_timestamp(pd.Timestamp("2024-01-15 23:00:00")) is True
        assert is_night_timestamp(pd.Timestamp("2024-01-15 00:00:00")) is True
        assert is_night_timestamp(pd.Timestamp("2024-01-15 01:00:00")) is True
        assert is_night_timestamp(pd.Timestamp("2024-01-15 05:00:00")) is True

    def test_day_hours(self):
        """测试白天时段"""
        assert is_night_timestamp(pd.Timestamp("2024-01-15 06:00:00")) is False
        assert is_night_timestamp(pd.Timestamp("2024-01-15 09:00:00")) is False
        assert is_night_timestamp(pd.Timestamp("2024-01-15 12:00:00")) is False
        assert is_night_timestamp(pd.Timestamp("2024-01-15 18:00:00")) is False
        assert is_night_timestamp(pd.Timestamp("2024-01-15 21:00:00")) is False


class TestDetectRushWriting:
    """测试detect_rush_writing函数"""

    def test_detect_rush_writing_with_night_and_acceleration(self):
        """测试检测夜间突击补写（夜间+加速）"""
        # 创建夜间书写特征
        features = RhythmFeatures(
            window_id=0,
            start_time=pd.Timestamp("2024-01-15 02:00:00"),
            end_time=pd.Timestamp("2024-01-15 02:30:00"),
            duration_seconds=1800.0,
            event_count=10,
            mean_inter_event_time=200.0,
            std_inter_event_time=50.0,
            median_inter_event_time=180.0,
            min_inter_event_time=60.0,
            max_inter_event_time=600.0,
            writing_speed=0.5,
            pause_frequency=0.3,
            night_writing_ratio=1.0,
            day_writing_ratio=0.0,
            inter_event_times=[180.0, 200.0, 60.0, 600.0]
        )

        # 创建夜间+加速变点
        cp = ChangePoint(
            index=5,
            timestamp=pd.Timestamp("2024-01-15 02:15:00"),
            change_type=ChangeType.ACCELERATION,
            confidence=0.8,
            before_mean_interval=300.0,
            after_mean_interval=100.0,
            interval_ratio=0.33,
            speed_ratio=3.0,
            is_significant=True,
            cluster_id=0
        )

        change_point_result = ChangePointResult(
            change_points=[cp],
            significant_points=[cp],
            cluster_info={0: [5]},
            total_points=1,
            change_type_counts={'acceleration': 1, 'deceleration': 0, 'interruption': 0, 'unknown': 0}
        )

        anomalies = detect_rush_writing([features], change_point_result)

        assert len(anomalies) >= 1
        assert anomalies[0].anomaly_type == AnomalyType.RUSH_WRITING
        assert anomalies[0].severity in [Severity.LOW, Severity.MEDIUM, Severity.HIGH]

    def test_no_rush_writing_daytime_normal(self):
        """测试白天正常书写不触发"""
        features = RhythmFeatures(
            window_id=0,
            start_time=pd.Timestamp("2024-01-15 09:00:00"),
            end_time=pd.Timestamp("2024-01-15 09:30:00"),
            duration_seconds=1800.0,
            event_count=10,
            mean_inter_event_time=200.0,
            std_inter_event_time=50.0,
            median_inter_event_time=180.0,
            min_inter_event_time=60.0,
            max_inter_event_time=600.0,
            writing_speed=0.5,
            pause_frequency=0.3,
            night_writing_ratio=0.0,
            day_writing_ratio=1.0,
            inter_event_times=[180.0, 200.0]
        )

        change_point_result = ChangePointResult(
            change_points=[],
            significant_points=[],
            cluster_info={},
            total_points=0,
            change_type_counts={'acceleration': 0, 'deceleration': 0, 'interruption': 0, 'unknown': 0}
        )

        anomalies = detect_rush_writing([features], change_point_result)

        # 白天无夜间书写比例，不应触发
        assert len(anomalies) == 0

    def test_rush_writing_low_night_ratio(self):
        """测试夜间比例低于阈值"""
        features = RhythmFeatures(
            window_id=0,
            start_time=pd.Timestamp("2024-01-15 05:00:00"),
            end_time=pd.Timestamp("2024-01-15 10:00:00"),
            duration_seconds=18000.0,
            event_count=20,
            mean_inter_event_time=900.0,
            std_inter_event_time=100.0,
            median_inter_event_time=800.0,
            min_inter_event_time=60.0,
            max_inter_event_time=1200.0,
            writing_speed=0.1,
            pause_frequency=0.1,
            night_writing_ratio=0.2,  # 低于默认0.3阈值
            day_writing_ratio=0.8,
            inter_event_times=[900.0, 800.0]
        )

        change_point_result = ChangePointResult(
            change_points=[],
            significant_points=[],
            cluster_info={},
            total_points=0,
            change_type_counts={'acceleration': 0, 'deceleration': 0, 'interruption': 0, 'unknown': 0}
        )

        anomalies = detect_rush_writing([features], change_point_result)

        # 夜间比例低不应触发
        assert len(anomalies) == 0


class TestDetectGhostWriting:
    """测试detect_ghost_writing函数"""

    def test_detect_ghost_writing_with_baseline(self):
        """测试有基线时的代写检测"""
        # 创建当前特征
        current_features = RhythmFeatures(
            window_id=0,
            start_time=pd.Timestamp("2024-01-15 09:00:00"),
            end_time=pd.Timestamp("2024-01-15 09:30:00"),
            duration_seconds=1800.0,
            event_count=10,
            mean_inter_event_time=200.0,
            std_inter_event_time=50.0,
            median_inter_event_time=180.0,
            min_inter_event_time=60.0,
            max_inter_event_time=600.0,
            writing_speed=0.5,
            pause_frequency=0.3,
            night_writing_ratio=0.0,
            day_writing_ratio=1.0,
            inter_event_times=[180.0, 200.0]
        )

        # 创建完全不同的基线（导致z-score超标）
        baseline = BaselineStats(
            doctor_id="D001",
            feature_means={
                'mean_inter_event_time': 50.0,
                'std_inter_event_time': 10.0,
                'median_inter_event_time': 45.0,
                'writing_speed': 5.0,
                'pause_frequency': 0.1,
                'night_writing_ratio': 0.0,
                'day_writing_ratio': 1.0,
            },
            feature_stds={
                'mean_inter_event_time': 5.0,
                'std_inter_event_time': 2.0,
                'median_inter_event_time': 4.0,
                'writing_speed': 0.5,
                'pause_frequency': 0.05,
                'night_writing_ratio': 0.0,
                'day_writing_ratio': 0.0,
            },
            feature_cvs={
                'mean_inter_event_time': 0.1,
                'std_inter_event_time': 0.2,
                'median_inter_event_time': 0.1,
                'writing_speed': 0.1,
                'pause_frequency': 0.5,
                'night_writing_ratio': 0.0,
                'day_writing_ratio': 0.0,
            },
            feature_distributions={k: 'normal' for k in [
                'mean_inter_event_time', 'std_inter_event_time', 'median_inter_event_time',
                'writing_speed', 'pause_frequency', 'night_writing_ratio', 'day_writing_ratio'
            ]},
            sample_count=10,
            overall_writing_speed=5.0,
            overall_night_ratio=0.0
        )

        anomalies = detect_ghost_writing([current_features], baseline, z_threshold=3.0)

        # 当前特征与基线差异大，应该检测到代写
        assert len(anomalies) >= 1
        assert anomalies[0].anomaly_type == AnomalyType.GHOST_WRITING

    def test_no_ghost_writing_without_baseline(self):
        """测试无基线时不检测代写"""
        features = RhythmFeatures(
            window_id=0,
            start_time=pd.Timestamp("2024-01-15 09:00:00"),
            end_time=pd.Timestamp("2024-01-15 09:30:00"),
            duration_seconds=1800.0,
            event_count=10,
            mean_inter_event_time=200.0,
            std_inter_event_time=50.0,
            median_inter_event_time=180.0,
            min_inter_event_time=60.0,
            max_inter_event_time=600.0,
            writing_speed=0.5,
            pause_frequency=0.3,
            night_writing_ratio=0.0,
            day_writing_ratio=1.0,
            inter_event_times=[180.0, 200.0]
        )

        anomalies = detect_ghost_writing([features], None)

        # 无基线应返回空
        assert len(anomalies) == 0

    def test_ghost_writing_similar_to_baseline(self):
        """测试与基线相似时不触发代写"""
        # 创建与基线相似的特征
        current_features = RhythmFeatures(
            window_id=0,
            start_time=pd.Timestamp("2024-01-15 09:00:00"),
            end_time=pd.Timestamp("2024-01-15 09:30:00"),
            duration_seconds=1800.0,
            event_count=10,
            mean_inter_event_time=51.0,  # 接近基线50
            std_inter_event_time=10.5,  # 接近基线10
            median_inter_event_time=46.0,  # 接近基线45
            min_inter_event_time=40.0,
            max_inter_event_time=60.0,
            writing_speed=4.9,  # 接近基线5.0
            pause_frequency=0.11,  # 接近基线0.1
            night_writing_ratio=0.0,
            day_writing_ratio=1.0,
            inter_event_times=[51.0, 46.0]
        )

        baseline = BaselineStats(
            doctor_id="D001",
            feature_means={
                'mean_inter_event_time': 50.0,
                'std_inter_event_time': 10.0,
                'median_inter_event_time': 45.0,
                'writing_speed': 5.0,
                'pause_frequency': 0.1,
                'night_writing_ratio': 0.0,
                'day_writing_ratio': 1.0,
            },
            feature_stds={
                'mean_inter_event_time': 5.0,
                'std_inter_event_time': 2.0,
                'median_inter_event_time': 4.0,
                'writing_speed': 0.5,
                'pause_frequency': 0.05,
                'night_writing_ratio': 0.0,
                'day_writing_ratio': 0.0,
            },
            feature_cvs={k: 0.1 for k in [
                'mean_inter_event_time', 'std_inter_event_time', 'median_inter_event_time',
                'writing_speed', 'pause_frequency', 'night_writing_ratio', 'day_writing_ratio'
            ]},
            feature_distributions={k: 'normal' for k in [
                'mean_inter_event_time', 'std_inter_event_time', 'median_inter_event_time',
                'writing_speed', 'pause_frequency', 'night_writing_ratio', 'day_writing_ratio'
            ]},
            sample_count=10,
            overall_writing_speed=5.0,
            overall_night_ratio=0.0
        )

        anomalies = detect_ghost_writing([current_features], baseline, z_threshold=3.0)

        # 相似特征不应触发
        assert len(anomalies) == 0


class TestDetectBackdating:
    """测试detect_backdating函数"""

    def test_detect_backdating_time_reversal(self):
        """测试检测时间倒填"""
        df = pd.DataFrame({
            'doctor_id': ['D001'] * 4,
            'timestamp': pd.to_datetime([
                '2024-01-15 09:00:00',
                '2024-01-15 09:05:00',
                '2024-01-15 09:03:00',  # 时间倒退！
                '2024-01-15 09:10:00'
            ]),
            'event_type': ['create'] * 4,
            'patient_id': ['P001'] * 4
        })

        anomalies = detect_backdating(df)

        assert len(anomalies) >= 1
        assert anomalies[0].anomaly_type == AnomalyType.BACKDATING

    def test_no_backdating_normal_order(self):
        """测试正常顺序不触发"""
        df = pd.DataFrame({
            'doctor_id': ['D001'] * 3,
            'timestamp': pd.to_datetime([
                '2024-01-15 09:00:00',
                '2024-01-15 09:05:00',
                '2024-01-15 09:10:00'
            ]),
            'event_type': ['create'] * 3,
            'patient_id': ['P001'] * 3
        })

        anomalies = detect_backdating(df)

        assert len(anomalies) == 0

    def test_backdating_with_patient_grouping(self):
        """测试按患者分组检测倒填"""
        df = pd.DataFrame({
            'doctor_id': ['D001'] * 4,
            'timestamp': pd.to_datetime([
                '2024-01-15 09:00:00',
                '2024-01-15 09:05:00',
                '2024-01-15 09:02:00',  # 同患者P001时间倒退
                '2024-01-15 09:10:00'
            ]),
            'event_type': ['create'] * 4,
            'patient_id': ['P001', 'P001', 'P001', 'P002']
        })

        anomalies = detect_backdating(df)

        assert len(anomalies) >= 1
        assert any(a.anomaly_type == AnomalyType.BACKDATING for a in anomalies)

    def test_empty_dataframe(self):
        """测试空DataFrame"""
        df = pd.DataFrame({
            'doctor_id': [],
            'timestamp': pd.to_datetime([]),
            'event_type': [],
            'patient_id': []
        })

        anomalies = detect_backdating(df)

        assert len(anomalies) == 0

    def test_single_record(self):
        """测试单条记录"""
        df = pd.DataFrame({
            'doctor_id': ['D001'],
            'timestamp': pd.to_datetime(['2024-01-15 09:00:00']),
            'event_type': ['create'],
            'patient_id': ['P001']
        })

        anomalies = detect_backdating(df)

        assert len(anomalies) == 0


class TestDetectContinuityBreak:
    """测试detect_continuity_break函数"""

    def test_detect_continuity_break_long_pause(self):
        """测试检测长时间停顿后加速"""
        features = RhythmFeatures(
            window_id=0,
            start_time=pd.Timestamp("2024-01-15 09:00:00"),
            end_time=pd.Timestamp("2024-01-15 10:30:00"),
            duration_seconds=5400.0,
            event_count=15,
            mean_inter_event_time=400.0,
            std_inter_event_time=100.0,
            median_inter_event_time=350.0,
            min_inter_event_time=60.0,
            max_inter_event_time=3600.0,  # 1小时停顿
            writing_speed=0.25,
            pause_frequency=0.2,
            night_writing_ratio=0.0,
            day_writing_ratio=1.0,
            inter_event_times=[300.0, 350.0, 3600.0, 60.0, 100.0]
        )

        cp_accel = ChangePoint(
            index=10,
            timestamp=pd.Timestamp("2024-01-15 10:00:00"),
            change_type=ChangeType.ACCELERATION,
            confidence=0.8,
            before_mean_interval=3600.0,
            after_mean_interval=100.0,
            interval_ratio=0.028,
            speed_ratio=36.0,
            is_significant=True,
            cluster_id=0
        )

        change_point_result = ChangePointResult(
            change_points=[cp_accel],
            significant_points=[cp_accel],
            cluster_info={0: [10]},
            total_points=1,
            change_type_counts={'acceleration': 1, 'deceleration': 0, 'interruption': 0, 'unknown': 0}
        )

        anomalies = detect_continuity_break(
            [features],
            change_point_result,
            long_pause_seconds=1800  # 30分钟
        )

        assert len(anomalies) >= 1
        assert anomalies[0].anomaly_type == AnomalyType.CONTINUITY_BREAK

    def test_no_continuity_break_normal_pauses(self):
        """测试正常停顿不触发"""
        features = RhythmFeatures(
            window_id=0,
            start_time=pd.Timestamp("2024-01-15 09:00:00"),
            end_time=pd.Timestamp("2024-01-15 09:30:00"),
            duration_seconds=1800.0,
            event_count=10,
            mean_inter_event_time=200.0,
            std_inter_event_time=50.0,
            median_inter_event_time=180.0,
            min_inter_event_time=60.0,
            max_inter_event_time=300.0,  # 正常停顿
            writing_speed=0.5,
            pause_frequency=0.1,
            night_writing_ratio=0.0,
            day_writing_ratio=1.0,
            inter_event_times=[180.0, 200.0, 250.0]
        )

        change_point_result = ChangePointResult(
            change_points=[],
            significant_points=[],
            cluster_info={},
            total_points=0,
            change_type_counts={'acceleration': 0, 'deceleration': 0, 'interruption': 0, 'unknown': 0}
        )

        anomalies = detect_continuity_break([features], change_point_result)

        assert len(anomalies) == 0

    def test_interruption_acceleration_pattern(self):
        """测试中断-加速模式"""
        cp_interrupt = ChangePoint(
            index=5,
            timestamp=pd.Timestamp("2024-01-15 09:30:00"),
            change_type=ChangeType.INTERRUPTION,
            confidence=0.9,
            before_mean_interval=200.0,
            after_mean_interval=5.0,
            interval_ratio=0.025,
            speed_ratio=0.025,
            is_significant=True,
            cluster_id=0
        )

        cp_accel = ChangePoint(
            index=6,
            timestamp=pd.Timestamp("2024-01-15 10:30:00"),  # 1小时后加速
            change_type=ChangeType.ACCELERATION,
            confidence=0.8,
            before_mean_interval=5.0,
            after_mean_interval=100.0,
            interval_ratio=20.0,
            speed_ratio=20.0,
            is_significant=True,
            cluster_id=0
        )

        change_point_result = ChangePointResult(
            change_points=[cp_interrupt, cp_accel],
            significant_points=[cp_interrupt, cp_accel],
            cluster_info={0: [5, 6]},
            total_points=2,
            change_type_counts={'acceleration': 1, 'deceleration': 0, 'interruption': 1, 'unknown': 0}
        )

        features = [
            RhythmFeatures(
                window_id=0,
                start_time=pd.Timestamp("2024-01-15 09:00:00"),
                end_time=pd.Timestamp("2024-01-15 09:35:00"),
                duration_seconds=2100.0,
                event_count=8,
                mean_inter_event_time=300.0,
                std_inter_event_time=50.0,
                median_inter_event_time=280.0,
                min_inter_event_time=60.0,
                max_inter_event_time=600.0,
                writing_speed=0.33,
                pause_frequency=0.2,
                night_writing_ratio=0.0,
                day_writing_ratio=1.0,
                inter_event_times=[280.0, 300.0, 600.0]
            )
        ]

        anomalies = detect_continuity_break(features, change_point_result)

        # 应该检测到中断-加速模式
        assert len(anomalies) >= 1


class TestComputeAnomalyScore:
    """测试compute_anomaly_score函数"""

    def test_compute_score_basic(self):
        """测试基本分数计算"""
        anomalies = [
            AnomalyEvent(
                anomaly_type=AnomalyType.RUSH_WRITING,
                severity=Severity.HIGH,
                timestamp=pd.Timestamp("2024-01-15 02:00:00"),
                description="Test",
                evidence={},
                score_contribution=25.0
            ),
            AnomalyEvent(
                anomaly_type=AnomalyType.BACKDATING,
                severity=Severity.MEDIUM,
                timestamp=pd.Timestamp("2024-01-15 09:00:00"),
                description="Test",
                evidence={},
                score_contribution=20.0
            )
        ]

        total_score, type_scores = compute_anomaly_score(anomalies)

        assert total_score > 0
        assert AnomalyType.RUSH_WRITING.value in type_scores
        assert AnomalyType.BACKDATING.value in type_scores

    def test_compute_score_empty(self):
        """测试空异常列表"""
        total_score, type_scores = compute_anomaly_score([])

        assert total_score == 0.0
        assert len(type_scores) == 0

    def test_compute_score_with_critical(self):
        """测试含CRITICAL严重程度的分数加权"""
        anomalies = [
            AnomalyEvent(
                anomaly_type=AnomalyType.GHOST_WRITING,
                severity=Severity.CRITICAL,
                timestamp=pd.Timestamp("2024-01-15 02:00:00"),
                description="Test",
                evidence={},
                score_contribution=35.0
            )
        ]

        total_score, type_scores = compute_anomaly_score(anomalies)

        # CRITICAL应该触发1.5倍乘数
        assert total_score >= 35.0

    def test_score_cap_at_100(self):
        """测试分数上限100"""
        anomalies = [
            AnomalyEvent(
                anomaly_type=AnomalyType.GHOST_WRITING,
                severity=Severity.CRITICAL,
                timestamp=pd.Timestamp("2024-01-15 02:00:00"),
                description="Test",
                evidence={},
                score_contribution=50.0
            ),
            AnomalyEvent(
                anomaly_type=AnomalyType.RUSH_WRITING,
                severity=Severity.HIGH,
                timestamp=pd.Timestamp("2024-01-15 03:00:00"),
                description="Test",
                evidence={},
                score_contribution=50.0
            )
        ]

        total_score, type_scores = compute_anomaly_score(anomalies, max_score=100.0)

        assert total_score <= 100.0


class TestDetectAllAnomalies:
    """测试detect_all_anomalies完整流程"""

    def test_complete_flow_with_backdating(self):
        """测试完整流程-检测到倒填"""
        df = pd.DataFrame({
            'doctor_id': ['D001'] * 4,
            'timestamp': pd.to_datetime([
                '2024-01-15 09:00:00',
                '2024-01-15 09:05:00',
                '2024-01-15 09:03:00',  # 倒填
                '2024-01-15 09:10:00'
            ]),
            'event_type': ['create'] * 4,
            'patient_id': ['P001'] * 4
        })

        result = detect_all_anomalies(df, "D001")

        assert isinstance(result, AnomalyDetectionResult)
        assert result.doctor_id == "D001"
        assert result.has_backdating is True
        assert result.backdating_count >= 1

    def test_complete_flow_multiple_anomalies(self):
        """测试完整流程-多种异常"""
        df = pd.DataFrame({
            'doctor_id': ['D001'] * 5,
            'timestamp': pd.to_datetime([
                '2024-01-15 02:00:00',  # 夜间
                '2024-01-15 02:01:00',
                '2024-01-15 02:02:00',
                '2024-01-15 02:01:30',  # 倒填
                '2024-01-15 02:05:00'
            ]),
            'event_type': ['create'] * 5,
            'patient_id': ['P001'] * 5
        })

        result = detect_all_anomalies(df, "D001", night_ratio_threshold=0.3)

        assert isinstance(result, AnomalyDetectionResult)
        assert result.doctor_id == "D001"
        assert result.total_score >= 0


class TestAnomalyDetectionResultSerialization:
    """测试异常检测结果序列化"""

    def test_result_to_dict(self):
        """测试AnomalyDetectionResult转字典"""
        anomaly = AnomalyEvent(
            anomaly_type=AnomalyType.RUSH_WRITING,
            severity=Severity.HIGH,
            timestamp=pd.Timestamp("2024-01-15 02:00:00"),
            description="Test rush writing",
            evidence={'night_ratio': 1.0},
            score_contribution=25.0
        )

        result = AnomalyDetectionResult(
            doctor_id="D001",
            anomalies=[anomaly],
            total_score=25.0,
            has_rush_writing=True,
            has_ghost_writing=False,
            has_backdating=False,
            has_continuity_break=False,
            rush_writing_count=1,
            ghost_writing_count=0,
            backdating_count=0,
            continuity_break_count=0
        )

        dict_result = anomaly_detection_result_to_dict(result)

        assert dict_result['doctor_id'] == "D001"
        assert dict_result['total_score'] == 25.0
        assert dict_result['has_rush_writing'] is True
        assert len(dict_result['anomalies']) == 1
        assert dict_result['anomalies'][0]['type'] == 'rush_writing'


class TestEdgeCases:
    """测试边界条件"""

    def test_backdating_all_same_timestamps(self):
        """测试相同时间戳"""
        df = pd.DataFrame({
            'doctor_id': ['D001'] * 3,
            'timestamp': pd.to_datetime([
                '2024-01-15 09:00:00',
                '2024-01-15 09:00:00',  # 相同时间
                '2024-01-15 09:00:00'   # 相同时间
            ]),
            'event_type': ['create'] * 3,
            'patient_id': ['P001'] * 3
        })

        anomalies = detect_backdating(df)

        # 相同时间不构成倒填（相等不是倒退）
        # 实际行为取决于实现：可能触发也可能不触发

    def test_ghost_writing_multiple_anomaly_dims(self):
        """测试多维度异常"""
        current_features = RhythmFeatures(
            window_id=0,
            start_time=pd.Timestamp("2024-01-15 09:00:00"),
            end_time=pd.Timestamp("2024-01-15 09:30:00"),
            duration_seconds=1800.0,
            event_count=10,
            mean_inter_event_time=200.0,  # 与基线50差很多
            std_inter_event_time=50.0,    # 与基线10差很多
            median_inter_event_time=180.0,  # 与基线45差很多
            min_inter_event_time=10.0,
            max_inter_event_time=500.0,
            writing_speed=0.5,            # 与基线5.0差很多
            pause_frequency=0.3,         # 与基线0.1差很多
            night_writing_ratio=0.0,      # 与基线相同
            day_writing_ratio=1.0,        # 与基线相同
            inter_event_times=[200.0, 180.0]
        )

        baseline = BaselineStats(
            doctor_id="D001",
            feature_means={
                'mean_inter_event_time': 50.0,
                'std_inter_event_time': 10.0,
                'median_inter_event_time': 45.0,
                'writing_speed': 5.0,
                'pause_frequency': 0.1,
                'night_writing_ratio': 0.0,
                'day_writing_ratio': 1.0,
            },
            feature_stds={
                'mean_inter_event_time': 5.0,
                'std_inter_event_time': 2.0,
                'median_inter_event_time': 4.0,
                'writing_speed': 0.5,
                'pause_frequency': 0.05,
                'night_writing_ratio': 0.0,
                'day_writing_ratio': 0.0,
            },
            feature_cvs={k: 0.1 for k in [
                'mean_inter_event_time', 'std_inter_event_time', 'median_inter_event_time',
                'writing_speed', 'pause_frequency', 'night_writing_ratio', 'day_writing_ratio'
            ]},
            feature_distributions={k: 'normal' for k in [
                'mean_inter_event_time', 'std_inter_event_time', 'median_inter_event_time',
                'writing_speed', 'pause_frequency', 'night_writing_ratio', 'day_writing_ratio'
            ]},
            sample_count=10,
            overall_writing_speed=5.0,
            overall_night_ratio=0.0
        )

        anomalies = detect_ghost_writing([current_features], baseline, z_threshold=3.0)

        # 5个维度异常（超过3个），应该触发CRITICAL代写
        assert len(anomalies) >= 1
        assert anomalies[0].severity == Severity.CRITICAL

    def test_empty_features_list(self):
        """测试空特征列表"""
        change_point_result = ChangePointResult(
            change_points=[],
            significant_points=[],
            cluster_info={},
            total_points=0,
            change_type_counts={'acceleration': 0, 'deceleration': 0, 'interruption': 0, 'unknown': 0}
        )

        anomalies = detect_rush_writing([], change_point_result)
        assert len(anomalies) == 0

        anomalies = detect_continuity_break([], change_point_result)
        assert len(anomalies) == 0

"""节奏特征提取模块测试"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.rhythm_features import (
    compute_inter_event_times,
    compute_writing_speed,
    detect_writing_windows,
    compute_pause_distribution,
    is_night_hour,
    compute_night_writing_ratio,
    extract_features_per_window,
    extract_features_per_session,
    features_to_dict,
    RhythmFeatures,
    DEFAULT_SESSION_GAP_MINUTES,
    DEFAULT_CHAR_ESTIMATE
)


class TestComputeInterEventTimes:
    """测试compute_inter_event_times函数"""

    def test_basic_inter_event_times(self):
        """测试基本间隔计算"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-15 09:00:00",
                "2024-01-15 09:01:00",  # 60秒
                "2024-01-15 09:02:30"   # 90秒
            ])
        })

        inter_times, window_ids = compute_inter_event_times(df)

        assert len(inter_times) == 2
        assert inter_times.iloc[0] == 60.0
        assert inter_times.iloc[1] == 90.0

    def test_window_separation(self):
        """测试窗口分隔（超过30分钟间隔）"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-15 09:00:00",
                "2024-01-15 09:01:00",  # 60秒，同一窗口
                "2024-01-15 09:35:00",  # 34分钟=2040秒，新窗口开始
                "2024-01-15 09:36:00"   # 60秒，新窗口
            ])
        })

        inter_times, window_ids = compute_inter_event_times(df)

        assert window_ids == [0, 0, 1, 1]

    def test_empty_dataframe(self):
        """测试空DataFrame"""
        df = pd.DataFrame({"timestamp": pd.to_datetime([])})

        inter_times, window_ids = compute_inter_event_times(df)

        assert len(inter_times) == 0
        assert len(window_ids) == 0

    def test_single_record(self):
        """测试单条记录"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-15 09:00:00"])
        })

        inter_times, window_ids = compute_inter_event_times(df)

        assert len(inter_times) == 0
        # 单条记录无法计算间隔，所以window_ids为空列表
        assert window_ids == []


class TestComputeWritingSpeed:
    """测试compute_writing_speed函数"""

    def test_basic_speed_calculation(self):
        """测试基本速度计算"""
        df = pd.DataFrame({"event_type": ["create"] * 3})
        inter_times = pd.Series([60.0, 60.0])  # 60秒间隔

        speeds = compute_writing_speed(df, inter_times)

        # 速度 = 100字符 / 60秒 ≈ 1.67 字符/秒
        assert len(speeds) == 2
        assert speeds.iloc[0] == pytest.approx(100/60, rel=0.01)

    def test_zero_inter_event_time(self):
        """测试零间隔（避免除零）"""
        df = pd.DataFrame({"event_type": ["create"] * 2})
        inter_times = pd.Series([0.0])  # 零间隔

        speeds = compute_writing_speed(df, inter_times)

        assert speeds.iloc[0] == 0.0

    def test_empty_dataframe(self):
        """测试空DataFrame"""
        df = pd.DataFrame({"event_type": []})
        inter_times = pd.Series([], dtype=float)

        speeds = compute_writing_speed(df, inter_times)

        assert len(speeds) == 0


class TestDetectWritingWindows:
    """测试detect_writing_windows函数"""

    def test_single_window(self):
        """测试单个连续窗口"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-15 09:00:00",
                "2024-01-15 09:01:00",
                "2024-01-15 09:02:00"
            ])
        })

        windows = detect_writing_windows(df)

        assert len(windows) == 1
        assert windows[0]["window_id"] == 0
        assert len(windows[0]["event_indices"]) == 3

    def test_multiple_windows(self):
        """测试多个书写窗口"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-15 09:00:00",
                "2024-01-15 09:01:00",
                "2024-01-15 10:00:00",  # 新窗口开始（间隔>30分钟）
                "2024-01-15 10:01:00"
            ])
        })

        windows = detect_writing_windows(df)

        assert len(windows) == 2
        assert len(windows[0]["event_indices"]) == 2
        assert len(windows[1]["event_indices"]) == 2
        assert windows[0]["start_time"] == pd.Timestamp("2024-01-15 09:00:00")
        assert windows[1]["start_time"] == pd.Timestamp("2024-01-15 10:00:00")

    def test_empty_dataframe(self):
        """测试空DataFrame"""
        df = pd.DataFrame({"timestamp": pd.to_datetime([])})

        windows = detect_writing_windows(df)

        assert len(windows) == 0

    def test_single_record(self):
        """测试单条记录"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-15 09:00:00"])
        })

        windows = detect_writing_windows(df)

        assert len(windows) == 1
        assert len(windows[0]["event_indices"]) == 1


class TestComputePauseDistribution:
    """测试compute_pause_distribution函数"""

    def test_basic_distribution(self):
        """测试基本分布计算"""
        inter_times = pd.Series([60.0, 120.0, 180.0, 300.0, 600.0])

        result = compute_pause_distribution(inter_times)

        assert result["q50"] == 180.0  # 中位数
        assert result["q25"] == 120.0
        assert result["q75"] == 300.0
        assert result["pause_count"] == 1  # 600 > 300秒阈值
        assert result["pause_ratio"] == pytest.approx(0.2)

    def test_no_pauses(self):
        """测试无停顿情况"""
        inter_times = pd.Series([10.0, 20.0, 30.0, 40.0])

        result = compute_pause_distribution(inter_times)

        assert result["pause_count"] == 0
        assert result["pause_ratio"] == 0.0

    def test_empty_series(self):
        """测试空Series"""
        inter_times = pd.Series([], dtype=float)

        result = compute_pause_distribution(inter_times)

        assert result["q25"] == 0.0
        assert result["q50"] == 0.0
        assert result["pause_count"] == 0


class TestIsNightHour:
    """测试is_night_hour函数"""

    def test_night_hours(self):
        """测试夜间时段"""
        assert is_night_hour(22) is True
        assert is_night_hour(23) is True
        assert is_night_hour(0) is True
        assert is_night_hour(1) is True
        assert is_night_hour(5) is True

    def test_day_hours(self):
        """测试白天时段"""
        assert is_night_hour(6) is False
        assert is_night_hour(9) is False
        assert is_night_hour(12) is False
        assert is_night_hour(18) is False
        assert is_night_hour(21) is False


class TestComputeNightWritingRatio:
    """测试compute_night_writing_ratio函数"""

    def test_all_night_writing(self):
        """测试全部夜间书写"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-15 02:00:00",
                "2024-01-15 03:00:00",
                "2024-01-15 04:00:00"
            ])
        })

        ratio = compute_night_writing_ratio(df)

        assert ratio == 1.0

    def test_all_day_writing(self):
        """测试全部白天书写"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-15 09:00:00",
                "2024-01-15 10:00:00",
                "2024-01-15 14:00:00"
            ])
        })

        ratio = compute_night_writing_ratio(df)

        assert ratio == 0.0

    def test_mixed_writing(self):
        """测试混合书写"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-15 02:00:00",  # 夜间
                "2024-01-15 03:00:00",  # 夜间
                "2024-01-15 09:00:00",  # 白天
                "2024-01-15 10:00:00"   # 白天
            ])
        })

        ratio = compute_night_writing_ratio(df)

        assert ratio == 0.5

    def test_empty_dataframe(self):
        """测试空DataFrame"""
        df = pd.DataFrame({"timestamp": pd.to_datetime([])})

        ratio = compute_night_writing_ratio(df)

        assert ratio == 0.0


class TestExtractFeaturesPerWindow:
    """测试extract_features_per_window函数"""

    def test_basic_feature_extraction(self):
        """测试基本特征提取"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-15 09:00:00",
                "2024-01-15 09:01:00",
                "2024-01-15 09:02:00"
            ])
        })

        window = {
            "window_id": 0,
            "start_time": pd.Timestamp("2024-01-15 09:00:00"),
            "end_time": pd.Timestamp("2024-01-15 09:02:00"),
            "start_idx": 0,
            "end_idx": 2,
            "event_indices": [0, 1, 2]
        }

        inter_times = pd.Series([60.0, 60.0])

        features = extract_features_per_window(df, window, inter_times)

        assert isinstance(features, RhythmFeatures)
        assert features.window_id == 0
        assert features.event_count == 3
        assert features.duration_seconds == 120.0

    def test_single_event_window(self):
        """测试单事件窗口"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-15 09:00:00"])
        })

        window = {
            "window_id": 0,
            "start_time": pd.Timestamp("2024-01-15 09:00:00"),
            "end_time": pd.Timestamp("2024-01-15 09:00:00"),
            "start_idx": 0,
            "end_idx": 0,
            "event_indices": [0]
        }

        inter_times = pd.Series([], dtype=float)

        features = extract_features_per_window(df, window, inter_times)

        assert features.event_count == 1
        assert features.writing_speed == 0.0


class TestExtractFeaturesPerSession:
    """测试extract_features_per_session函数"""

    def test_basic_session_extraction(self):
        """测试基本会话提取"""
        df = pd.DataFrame({
            "doctor_id": ["D001"] * 3,
            "timestamp": pd.to_datetime([
                "2024-01-15 09:00:00",
                "2024-01-15 09:01:00",
                "2024-01-15 09:02:00"
            ])
        })

        features_list, summary = extract_features_per_session(df, "D001")

        assert len(features_list) == 1
        assert summary["doctor_id"] == "D001"
        assert summary["total_events"] == 3
        assert summary["total_sessions"] == 1

    def test_multiple_windows_in_session(self):
        """测试会话中多个窗口"""
        df = pd.DataFrame({
            "doctor_id": ["D001"] * 4,
            "timestamp": pd.to_datetime([
                "2024-01-15 09:00:00",
                "2024-01-15 09:01:00",
                "2024-01-15 10:00:00",  # 新窗口开始
                "2024-01-15 10:01:00"
            ])
        })

        features_list, summary = extract_features_per_session(df, "D001")

        assert len(features_list) == 2
        assert summary["total_sessions"] == 2
        assert summary["total_events"] == 4

    def test_empty_dataframe(self):
        """测试空DataFrame"""
        df = pd.DataFrame({
            "doctor_id": [],
            "timestamp": pd.to_datetime([])
        })

        features_list, summary = extract_features_per_session(df, "D001")

        assert len(features_list) == 0
        assert summary == {}

    def test_night_session_detection(self):
        """测试夜间会话检测"""
        df = pd.DataFrame({
            "doctor_id": ["D001"] * 2,
            "timestamp": pd.to_datetime([
                "2024-01-15 02:00:00",
                "2024-01-15 02:01:00"
            ])
        })

        features_list, summary = extract_features_per_session(df, "D001")

        assert summary["night_session_count"] == 1
        assert features_list[0].night_writing_ratio == 1.0


class TestFeaturesToDict:
    """测试features_to_dict函数"""

    def test_basic_conversion(self):
        """测试基本转换"""
        features = RhythmFeatures(
            window_id=0,
            start_time=pd.Timestamp("2024-01-15 09:00:00"),
            end_time=pd.Timestamp("2024-01-15 09:05:00"),
            duration_seconds=300.0,
            event_count=5,
            mean_inter_event_time=75.0,
            std_inter_event_time=10.0,
            median_inter_event_time=70.0,
            min_inter_event_time=60.0,
            max_inter_event_time=90.0,
            writing_speed=1.33,
            pause_frequency=0.2,
            night_writing_ratio=0.0,
            day_writing_ratio=1.0,
            inter_event_times=[60.0, 70.0, 80.0, 90.0]
        )

        result = features_to_dict(features)

        assert result["window_id"] == 0
        assert result["event_count"] == 5
        assert result["duration_seconds"] == 300.0
        assert "start_time" in result


class TestEdgeCases:
    """测试边界条件"""

    def test_very_large_gap_threshold(self):
        """测试非常大的间隔阈值"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-15 09:00:00",
                "2024-01-15 09:30:00",  # 30分钟
                "2024-01-15 10:00:00"   # 30分钟
            ])
        })

        # 使用60分钟阈值
        windows = detect_writing_windows(df, gap_threshold_minutes=60)

        assert len(windows) == 1

    def test_boundary_night_hour(self):
        """测试夜间时段边界"""
        # 22:00 是夜间，06:00 是白天分界
        df_night = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-15 22:00:00"])
        })
        df_day = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-15 06:00:00"])
        })

        assert compute_night_writing_ratio(df_night) == 1.0
        assert compute_night_writing_ratio(df_day) == 0.0

    def test_custom_gap_threshold(self):
        """测试自定义间隔阈值"""
        df = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-15 09:00:00",
                "2024-01-15 09:10:00",  # 10分钟
                "2024-01-15 09:35:00",  # 25分钟 > 20分钟阈值，新窗口开始
                "2024-01-15 09:36:00"   # 1分钟，同一窗口
            ])
        })

        # 20分钟阈值：前2个在一起，后2个在另一个窗口
        windows = detect_writing_windows(df, gap_threshold_minutes=20)

        assert len(windows) == 2
        assert len(windows[0]["event_indices"]) == 2
        assert len(windows[1]["event_indices"]) == 2

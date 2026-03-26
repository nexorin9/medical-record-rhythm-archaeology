"""数据加载模块测试"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os

from src.data_loader import (
    load_csv,
    validate_schema,
    parse_timestamps,
    filter_by_doctor,
    get_doctor_list,
    load_and_validate,
    DataLoadError,
    SchemaValidationError,
    REQUIRED_FIELDS
)


class TestLoadCSV:
    """测试load_csv函数"""

    def test_load_valid_csv(self, tmp_path):
        """测试加载有效的CSV文件"""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("doctor_id,timestamp,event_type,patient_id\nD001,2024-01-15 09:00:00,create,P001")

        df = load_csv(str(csv_file))

        assert len(df) == 1
        assert "doctor_id" in df.columns

    def test_load_nonexistent_file(self):
        """测试加载不存在的文件"""
        with pytest.raises(DataLoadError, match="文件不存在"):
            load_csv("nonexistent_file.csv")

    def test_load_non_csv_file(self, tmp_path):
        """测试加载非CSV文件"""
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("some content")

        with pytest.raises(DataLoadError, match="仅支持CSV格式文件"):
            load_csv(str(txt_file))

    def test_load_empty_csv(self, tmp_path):
        """测试加载空CSV文件"""
        csv_file = tmp_path / "empty.csv"
        csv_file.write_text("")

        with pytest.raises(DataLoadError):
            load_csv(str(csv_file))


class TestValidateSchema:
    """测试validate_schema函数"""

    def test_valid_schema(self):
        """测试包含所有必需字段的DataFrame"""
        df = pd.DataFrame({
            "doctor_id": ["D001"],
            "timestamp": ["2024-01-15 09:00:00"],
            "event_type": ["create"],
            "patient_id": ["P001"]
        })

        # 不应抛出异常
        validate_schema(df)

    def test_missing_required_fields(self):
        """测试缺少必需字段"""
        df = pd.DataFrame({
            "doctor_id": ["D001"],
            "timestamp": ["2024-01-15 09:00:00"]
            # 缺少 event_type 和 patient_id
        })

        with pytest.raises(SchemaValidationError, match="CSV缺少必要字段"):
            validate_schema(df)

    def test_all_fields_missing(self):
        """测试所有字段都缺失"""
        df = pd.DataFrame({"unrelated_column": [1, 2, 3]})

        with pytest.raises(SchemaValidationError) as exc_info:
            validate_schema(df)

        # 验证错误信息中包含所有必需字段
        error_msg = str(exc_info.value)
        for field in REQUIRED_FIELDS:
            assert field in error_msg


class TestParseTimestamps:
    """测试parse_timestamps函数"""

    def test_parse_standard_format(self):
        """测试标准格式时间戳解析"""
        df = pd.DataFrame({
            "doctor_id": ["D001"],
            "timestamp": ["2024-01-15 09:00:00"],
            "event_type": ["create"],
            "patient_id": ["P001"]
        })

        result = parse_timestamps(df)

        assert pd.api.types.is_datetime64_any_dtype(result["timestamp"])

    def test_parse_slash_format(self):
        """测试斜杠分隔的日期格式"""
        df = pd.DataFrame({
            "doctor_id": ["D001"],
            "timestamp": ["2024/01/15 09:00:00"],
            "event_type": ["create"],
            "patient_id": ["P001"]
        })

        result = parse_timestamps(df)

        assert pd.api.types.is_datetime64_any_dtype(result["timestamp"])

    def test_parse_date_only_format(self):
        """测试仅日期格式"""
        df = pd.DataFrame({
            "doctor_id": ["D001"],
            "timestamp": ["2024-01-15"],
            "event_type": ["create"],
            "patient_id": ["P001"]
        })

        result = parse_timestamps(df)

        assert pd.api.types.is_datetime64_any_dtype(result["timestamp"])

    def test_parse_invalid_timestamp(self):
        """测试无效时间戳"""
        df = pd.DataFrame({
            "doctor_id": ["D001"],
            "timestamp": ["not-a-date"],
            "event_type": ["create"],
            "patient_id": ["P001"]
        })

        with pytest.raises(DataLoadError, match="时间戳解析失败"):
            parse_timestamps(df)

    def test_parse_with_nat_values(self):
        """测试包含NaT值的日期"""
        df = pd.DataFrame({
            "doctor_id": ["D001", "D002"],
            "timestamp": ["2024-01-15 09:00:00", "invalid"],
            "event_type": ["create", "create"],
            "patient_id": ["P001", "P002"]
        })

        with pytest.raises(DataLoadError, match="时间戳解析失败"):
            parse_timestamps(df)


class TestFilterByDoctor:
    """测试filter_by_doctor函数"""

    def test_filter_existing_doctor(self):
        """测试过滤已存在的医生"""
        df = pd.DataFrame({
            "doctor_id": ["D001", "D001", "D002"],
            "timestamp": ["2024-01-15 09:00:00", "2024-01-15 09:01:00", "2024-01-15 09:00:00"],
            "event_type": ["create", "create", "create"],
            "patient_id": ["P001", "P002", "P003"]
        })
        df = parse_timestamps(df)

        result = filter_by_doctor(df, "D001")

        assert len(result) == 2
        assert all(result["doctor_id"] == "D001")

    def test_filter_nonexistent_doctor(self):
        """测试过滤不存在的医生"""
        df = pd.DataFrame({
            "doctor_id": ["D001", "D002"],
            "timestamp": ["2024-01-15 09:00:00", "2024-01-15 09:01:00"],
            "event_type": ["create", "create"],
            "patient_id": ["P001", "P002"]
        })
        df = parse_timestamps(df)

        with pytest.raises(DataLoadError, match="未找到医生ID"):
            filter_by_doctor(df, "D999")

    def test_filter_none_returns_all(self):
        """测试doctor_id为None时返回所有数据"""
        df = pd.DataFrame({
            "doctor_id": ["D001", "D002"],
            "timestamp": ["2024-01-15 09:00:00", "2024-01-15 09:01:00"],
            "event_type": ["create", "create"],
            "patient_id": ["P001", "P002"]
        })
        df = parse_timestamps(df)

        result = filter_by_doctor(df, None)

        assert len(result) == 2


class TestGetDoctorList:
    """测试get_doctor_list函数"""

    def test_get_doctor_list(self):
        """测试获取医生列表"""
        df = pd.DataFrame({
            "doctor_id": ["D001", "D002", "D001", "D003"],
            "timestamp": ["2024-01-15 09:00:00"] * 4,
            "event_type": ["create"] * 4,
            "patient_id": ["P001", "P002", "P003", "P004"]
        })

        doctors = get_doctor_list(df)

        assert len(doctors) == 3
        assert set(doctors) == {"D001", "D002", "D003"}

    def test_get_doctor_list_no_column(self):
        """测试没有doctor_id列时返回空列表"""
        df = pd.DataFrame({
            "timestamp": ["2024-01-15 09:00:00"],
            "event_type": ["create"],
            "patient_id": ["P001"]
        })

        doctors = get_doctor_list(df)

        assert doctors == []


class TestLoadAndValidate:
    """测试load_and_validate完整流程"""

    def test_complete_flow(self, tmp_path):
        """测试完整的加载验证流程"""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text(
            "doctor_id,timestamp,event_type,patient_id\n"
            "D001,2024-01-15 09:00:00,create,P001\n"
            "D001,2024-01-15 09:00:30,create,P002"
        )

        result = load_and_validate(str(csv_file), doctor_id="D001")

        assert len(result) == 2
        assert result["doctor_id"].iloc[0] == "D001"
        # 验证按时间排序
        assert result["timestamp"].iloc[0] <= result["timestamp"].iloc[1]

    def test_flow_missing_fields(self, tmp_path):
        """测试流程中字段缺失"""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text(
            "doctor_id,timestamp\n"  # 缺少必要字段
            "D001,2024-01-15 09:00:00"
        )

        with pytest.raises(SchemaValidationError):
            load_and_validate(str(csv_file))


class TestEdgeCases:
    """测试边界条件"""

    def test_empty_dataframe(self, tmp_path):
        """测试空DataFrame"""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("doctor_id,timestamp,event_type,patient_id\n")

        with pytest.raises(DataLoadError, match="CSV文件为空"):
            load_csv(str(csv_file))

    def test_single_record(self, tmp_path):
        """测试单条记录"""
        csv_file = tmp_path / "test.csv"
        csv_file.write_text(
            "doctor_id,timestamp,event_type,patient_id\n"
            "D001,2024-01-15 09:00:00,create,P001"
        )

        result = load_and_validate(str(csv_file))

        assert len(result) == 1

    def test_special_characters_in_path(self, tmp_path):
        """测试路径中包含特殊字符"""
        csv_file = tmp_path / "test file.csv"
        csv_file.write_text(
            "doctor_id,timestamp,event_type,patient_id\n"
            "D001,2024-01-15 09:00:00,create,P001"
        )

        result = load_csv(str(csv_file))

        assert len(result) == 1

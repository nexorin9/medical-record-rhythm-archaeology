"""数据加载模块 - 病历书写时间戳CSV加载与验证"""

import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from datetime import datetime
import json


class DataLoadError(Exception):
    """数据加载异常"""
    pass


class SchemaValidationError(Exception):
    """字段验证异常"""
    pass


class HospitalMappingError(Exception):
    """院区/HIS映射异常"""
    pass


REQUIRED_FIELDS = ["doctor_id", "timestamp", "event_type", "patient_id"]

# 默认HIS字段映射配置
DEFAULT_FIELD_MAPPING = {
    # 标准字段 -> 别名映射（不同HIS的可能字段名）
    "doctor_id": ["doctor_id", "doctorCode", "doctor_code", "emp_no", "empNo", "yishengID", "ysid"],
    "timestamp": ["timestamp", "create_time", "createTime", "write_time", "writeTime", "opertime", "operTime"],
    "event_type": ["event_type", "eventType", "action_type", "actionType", "caozuozlx", "czlx"],
    "patient_id": ["patient_id", "patientId", "patient_code", "patientCode", "bingrenid", "brid"],
    "hospital_id": ["hospital_id", "hospitalId", "hospital_code", "hospitalCode", "yiyuanid", "yyid"],
    "department_id": ["department_id", "deptId", "dept_code", "deptCode", "keshiid", "ksid"],
    "department_name": ["department_name", "deptName", "keshi", "ksmc"],
}


class HospitalMapping:
    """院区/HIS字段映射配置"""

    def __init__(self):
        self._mappings: Dict[str, Dict[str, str]] = {}  # hospital_id -> 字段映射
        self._field_standards: Dict[str, str] = {}  # 字段别名 -> 标准字段名

    def add_mapping(self, hospital_id: str, field_map: Dict[str, str]) -> None:
        """添加院区字段映射

        Args:
            hospital_id: 院区ID
            field_map: 字段映射字典，key是原始字段名，value是标准字段名
                      例如: {"ysid": "doctor_id", "brid": "patient_id", "cjsj": "timestamp"}
        """
        self._mappings[hospital_id] = field_map.copy()

    def add_alias(self, alias: str, standard_field: str) -> None:
        """添加字段别名映射

        Args:
            alias: 字段别名
            standard_field: 标准字段名
        """
        self._field_standards[alias.lower()] = standard_field

    def get_mapping(self, hospital_id: str) -> Dict[str, str]:
        """获取指定院区的字段映射

        Args:
            hospital_id: 院区ID

        Returns:
            字段映射字典
        """
        return self._mappings.get(hospital_id, {})

    def normalize_field(self, field_name: str, hospital_id: Optional[str] = None) -> str:
        """将任意字段名标准化

        Args:
            field_name: 原始字段名
            hospital_id: 可选，指定院区

        Returns:
            标准化的字段名
        """
        field_lower = field_name.lower()

        # 1. 首先检查是否已经是标准字段名
        if field_name in REQUIRED_FIELDS:
            return field_name

        # 2. 检查预定义的别名映射
        if field_lower in self._field_standards:
            return self._field_standards[field_lower]

        # 3. 检查默认HIS别名映射
        for std_field, aliases in DEFAULT_FIELD_MAPPING.items():
            if field_lower in [a.lower() for a in aliases]:
                return std_field

        # 4. 检查院区特定映射
        if hospital_id and hospital_id in self._mappings:
            mapping = self._mappings[hospital_id]
            if field_name in mapping:
                return mapping[field_name]
            if field_lower in [k.lower() for k in mapping.keys()]:
                for k, v in mapping.items():
                    if k.lower() == field_lower:
                        return v

        # 无法识别，返回原字段名
        return field_name

    def to_dict(self) -> Dict:
        """导出映射配置为字典"""
        return {
            "mappings": self._mappings,
            "field_standards": self._field_standards
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "HospitalMapping":
        """从字典加载映射配置"""
        mapping = cls()
        mapping._mappings = data.get("mappings", {})
        mapping._field_standards = data.get("field_standards", {})
        return mapping


# 全局映射配置实例
_global_mapping = HospitalMapping()


def add_hospital_mapping(
    hospital_id: str,
    field_map: Dict[str, str],
    mapping_file: Optional[str] = None
) -> None:
    """配置不同HIS的字段映射（全局配置）

    Args:
        hospital_id: 院区ID
        field_map: 字段映射字典，key是原始字段名，value是标准字段名
        mapping_file: 可选，保存映射配置的文件路径
    """
    _global_mapping.add_mapping(hospital_id, field_map)

    if mapping_file:
        save_hospital_mapping(mapping_file)


def load_hospital_mapping(mapping_file: str) -> HospitalMapping:
    """从文件加载院区映射配置

    Args:
        mapping_file: 映射配置文件路径

    Returns:
        HospitalMapping对象
    """
    path = Path(mapping_file)
    if not path.exists():
        raise HospitalMappingError(f"映射配置文件不存在: {mapping_file}")

    try:
        with open(mapping_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return HospitalMapping.from_dict(data)
    except json.JSONDecodeError as e:
        raise HospitalMappingError(f"映射配置文件格式错误: {e}")


def save_hospital_mapping(mapping_file: str) -> None:
    """保存当前全局映射配置到文件

    Args:
        mapping_file: 保存路径
    """
    data = _global_mapping.to_dict()
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def hospital_code_normalization(
    df: pd.DataFrame,
    hospital_id_col: str = "hospital_id",
    department_id_col: str = "department_id",
    hospital_mapping: Optional[Dict[str, str]] = None,
    department_mapping: Optional[Dict[str, Tuple[str, str]]] = None
) -> pd.DataFrame:
    """统一医院/科室编码

    Args:
        df: pandas DataFrame
        hospital_id_col: 医院ID列名
        department_id_col: 科室ID列名
        hospital_mapping: 医院ID映射字典 {原始ID: 标准ID}
        department_mapping: 科室ID映射字典 {原始ID: (标准ID, 标准名称)}

    Returns:
        标准化后的DataFrame
    """
    df = df.copy()

    # 标准化医院编码
    if hospital_id_col in df.columns and hospital_mapping:
        df[hospital_id_col] = df[hospital_id_col].map(
            lambda x: hospital_mapping.get(str(x), str(x))
        )

    # 标准化科室编码
    if department_id_col in df.columns and department_mapping:
        # 映射科室ID和名称
        df['department_id_normalized'] = df[department_id_col].map(
            lambda x: department_mapping.get(str(x), (str(x), str(x)))[0]
        )
        df['department_name_normalized'] = df[department_id_col].map(
            lambda x: department_mapping.get(str(x), (str(x), str(x)))[1]
        )

    return df


def merge_multi_hospital_data(
    file_paths: List[str],
    hospital_ids: Optional[List[str]] = None,
    field_mapping: Optional[Dict[str, Dict[str, str]]] = None,
    hospital_mapping: Optional[Dict[str, str]] = None,
    department_mapping: Optional[Dict[str, Tuple[str, str]]] = None
) -> pd.DataFrame:
    """合并多院区CSV数据

    Args:
        file_paths: CSV文件路径列表
        hospital_ids: 对应院区ID列表（与file_paths一一对应）
        field_mapping: 可选，院区字段映射 {hospital_id: {原始字段: 标准字段}}
        hospital_mapping: 可选，医院ID标准化映射
        department_mapping: 可选，科室ID标准化映射

    Returns:
        合并后的DataFrame

    Raises:
        HospitalMappingError: 数据格式不一致或字段映射失败
    """
    if not file_paths:
        raise HospitalMappingError("文件列表为空")

    if hospital_ids and len(file_paths) != len(hospital_ids):
        raise HospitalMappingError("file_paths和hospital_ids长度不一致")

    if hospital_ids is None:
        hospital_ids = [None] * len(file_paths)

    if field_mapping is None:
        field_mapping = {}

    all_dataframes = []

    for i, file_path in enumerate(file_paths):
        hospital_id = hospital_ids[i]

        try:
            # 1. 加载CSV
            df = load_csv(file_path)

            # 2. 添加院区标识
            if hospital_id:
                df['hospital_id'] = hospital_id
            elif 'hospital_id' not in df.columns:
                df['hospital_id'] = 'default'

            # 3. 应用字段映射
            mapping_config = field_mapping.get(hospital_id, {}) if hospital_id else {}
            if mapping_config:
                df = _apply_field_mapping(df, mapping_config)
            else:
                # 使用全局映射配置自动标准化字段
                df = _auto_normalize_fields(df, hospital_id)

            all_dataframes.append(df)

        except Exception as e:
            raise HospitalMappingError(
                f"加载文件 {file_path} (院区: {hospital_id}) 失败: {e}"
            )

    # 合并所有数据
    if not all_dataframes:
        raise HospitalMappingError("没有成功加载任何数据")

    merged_df = pd.concat(all_dataframes, ignore_index=True)

    # 标准化医院/科室编码
    if hospital_mapping or department_mapping:
        merged_df = hospital_code_normalization(
            merged_df,
            hospital_mapping=hospital_mapping,
            department_mapping=department_mapping
        )

    return merged_df


def _apply_field_mapping(df: pd.DataFrame, field_map: Dict[str, str]) -> pd.DataFrame:
    """应用字段映射到DataFrame

    Args:
        df: 原始DataFrame
        field_map: 字段映射 {原始字段: 标准字段}

    Returns:
        重命名后的DataFrame
    """
    # 反转映射：标准字段 -> 原始字段
    reverse_map = {v: k for k, v in field_map.items()}

    # 只重命名存在的列
    rename_dict = {
        original: standard
        for original, standard in reverse_map.items()
        if original in df.columns
    }

    return df.rename(columns=rename_dict)


def _auto_normalize_fields(df: pd.DataFrame, hospital_id: Optional[str] = None) -> pd.DataFrame:
    """使用全局映射配置自动标准化字段

    Args:
        df: 原始DataFrame
        hospital_id: 可选，指定院区

    Returns:
        标准化后的DataFrame
    """
    rename_dict = {}

    for col in df.columns:
        normalized = _global_mapping.normalize_field(col, hospital_id)
        if normalized != col:
            rename_dict[col] = normalized

    if rename_dict:
        return df.rename(columns=rename_dict)

    return df


def load_multi_hospital_csv(
    file_path: str,
    hospital_id: str,
    field_map: Optional[Dict[str, str]] = None
) -> pd.DataFrame:
    """加载单个院区的CSV文件并应用字段映射

    Args:
        file_path: CSV文件路径
        hospital_id: 院区ID
        field_map: 可选，字段映射 {原始字段: 标准字段}

    Returns:
        加载并标准化后的DataFrame
    """
    df = load_csv(file_path)

    # 添加院区标识
    df['hospital_id'] = hospital_id

    # 应用字段映射
    if field_map:
        df = _apply_field_mapping(df, field_map)
    else:
        df = _auto_normalize_fields(df, hospital_id)

    return df


def load_csv(file_path: str) -> pd.DataFrame:
    """加载CSV文件

    Args:
        file_path: CSV文件路径

    Returns:
        pandas DataFrame

    Raises:
        DataLoadError: 文件不存在或读取失败
    """
    path = Path(file_path)
    if not path.exists():
        raise DataLoadError(f"文件不存在: {file_path}")
    if not path.suffix.lower() == ".csv":
        raise DataLoadError(f"仅支持CSV格式文件: {file_path}")

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        raise DataLoadError(f"读取CSV文件失败: {e}")

    if df.empty:
        raise DataLoadError("CSV文件为空")

    return df


def validate_schema(df: pd.DataFrame) -> None:
    """验证CSV必须字段

    Args:
        df: pandas DataFrame

    Raises:
        SchemaValidationError: 缺少必要字段
    """
    missing_fields = [field for field in REQUIRED_FIELDS if field not in df.columns]
    if missing_fields:
        raise SchemaValidationError(
            f"CSV缺少必要字段: {', '.join(missing_fields)}。"
            f"必须包含: {', '.join(REQUIRED_FIELDS)}"
        )


def parse_timestamps(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """解析时间戳列为datetime

    Args:
        df: pandas DataFrame
        timestamp_col: 时间戳列名

    Returns:
        解析后的DataFrame（timestamp列转为datetime）

    Raises:
        DataLoadError: 日期解析失败
    """
    df = df.copy()

    # 尝试多种日期格式
    date_formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y%m%d %H:%M:%S",
        "%Y%m%d%H%M%S",
    ]

    parsed = False
    last_error = None

    for fmt in date_formats:
        try:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col], format=fmt)
            parsed = True
            break
        except (ValueError, TypeError):
            continue

    if not parsed:
        # 尝试自动推断格式
        try:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col], infer_datetime_format=True)
            parsed = True
        except Exception as e:
            last_error = e

    if not parsed:
        raise DataLoadError(
            f"时间戳解析失败，请确保格式为标准日期格式。"
            f"示例: 2024-01-15 14:30:00。错误: {last_error}"
        )

    # 检查是否有无效日期（NaT）
    nat_count = df[timestamp_col].isna().sum()
    if nat_count > 0:
        raise DataLoadError(
            f"发现{nat_count}条无效日期记录，请检查时间戳格式"
        )

    return df


def filter_by_doctor(df: pd.DataFrame, doctor_id: Optional[str] = None) -> pd.DataFrame:
    """按医生ID过滤数据

    Args:
        df: pandas DataFrame
        doctor_id: 医生ID（为None则返回全部数据）

    Returns:
        过滤后的DataFrame
    """
    if doctor_id is None:
        return df

    if "doctor_id" not in df.columns:
        raise SchemaValidationError("DataFrame中不包含doctor_id列")

    original_count = len(df)
    filtered = df[df["doctor_id"] == doctor_id].copy()
    filtered_count = len(filtered)

    if filtered_count == 0:
        raise DataLoadError(
            f"未找到医生ID '{doctor_id}' 的记录。"
            f"可用医生ID: {df['doctor_id'].unique().tolist()}"
        )

    return filtered


def get_doctor_list(df: pd.DataFrame) -> List[str]:
    """获取数据中所有医生ID列表

    Args:
        df: pandas DataFrame

    Returns:
        医生ID列表
    """
    if "doctor_id" not in df.columns:
        return []
    return df["doctor_id"].unique().tolist()


def load_and_validate(
    file_path: str,
    doctor_id: Optional[str] = None,
    timestamp_col: str = "timestamp"
) -> pd.DataFrame:
    """加载并验证CSV数据的完整流程

    Args:
        file_path: CSV文件路径
        doctor_id: 可选，按医生ID过滤
        timestamp_col: 时间戳列名

    Returns:
        验证并解析后的DataFrame

    Raises:
        DataLoadError: 文件不存在、读取失败或日期解析失败
        SchemaValidationError: 缺少必要字段
    """
    # 1. 加载CSV
    df = load_csv(file_path)

    # 2. 验证必须字段
    validate_schema(df)

    # 3. 解析时间戳
    df = parse_timestamps(df, timestamp_col)

    # 4. 按医生过滤（可选）
    if doctor_id:
        df = filter_by_doctor(df, doctor_id)

    # 5. 按时间排序
    df = df.sort_values(timestamp_col).reset_index(drop=True)

    return df

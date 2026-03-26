#!/usr/bin/env python3
"""
示例数据生成脚本
生成模拟病历书写时间戳数据，用于测试和演示病历书写节奏考古器。
支持生成正常样本和各类异常样本（突击补写、代写、倒填）。
"""

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

# 医生ID列表
DOCTOR_IDS = ["D001", "D002", "D003", "D004", "D005"]
# 患者ID前缀
PATIENT_ID_PREFIX = "P"


def random_timestamp(
    base_date: datetime,
    start_hour: int = 8,
    end_hour: int = 18,
    min_interval_seconds: int = 30,
    max_interval_seconds: int = 300,
) -> datetime:
    """生成随机时间戳（在工作时段内）"""
    hour = random.randint(start_hour, end_hour)
    minute = random.randint(0, 59)
    second = random.randint(0, 59)
    delta = timedelta(hours=hour - base_date.hour, minutes=minute, seconds=second)
    interval = random.randint(min_interval_seconds, max_interval_seconds)
    return base_date + delta + timedelta(seconds=interval)


def generate_normal_session(
    doctor_id: str,
    start_time: datetime,
    num_events: int = 20,
    avg_interval_seconds: int = 120,
) -> list[dict]:
    """
    生成正常书写节奏数据
    - 书写速度均匀
    - 间隔在合理范围内（30秒到5分钟）
    - 白天工作时段
    """
    records = []
    current_time = start_time

    for i in range(num_events):
        patient_num = (i % 10) + 1
        patient_id = f"{PATIENT_ID_PREFIX}{patient_num:03d}"
        content = f"病历{i + 1}"

        records.append({
            "doctor_id": doctor_id,
            "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": "create",
            "patient_id": patient_id,
            "content": content,
        })

        # 正常间隔：30秒到5分钟
        interval = random.randint(30, 300)
        current_time += timedelta(seconds=interval)

    return records


def generate_rush_session(
    doctor_id: str,
    start_time: datetime,
    num_events: int = 30,
) -> list[dict]:
    """
    生成突击补写样本（夜间+加速）
    - 夜间22:00-06:00开始或包含夜间时段
    - 先慢后快，明显加速模式
    - 短时间内完成大量书写
    """
    records = []

    # 夜间开始时间（设为22:00或更晚）
    night_start = start_time.replace(hour=22, minute=0, second=0)
    current_time = night_start

    for i in range(num_events):
        patient_num = (i % 10) + 1
        patient_id = f"{PATIENT_ID_PREFIX}{patient_num:03d}"
        content = f"补写病历{i + 1}"

        records.append({
            "doctor_id": doctor_id,
            "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": "create",
            "patient_id": patient_id,
            "content": content,
        })

        # 加速模式：初期慢（2-3分钟间隔），后期快（10-30秒间隔）
        if i < num_events // 3:
            interval = random.randint(120, 180)  # 2-3分钟
        elif i < 2 * num_events // 3:
            interval = random.randint(60, 90)  # 1-1.5分钟
        else:
            interval = random.randint(10, 30)  # 10-30秒，极快

        current_time += timedelta(seconds=interval)

    return records


def generate_ghost_session(
    doctor_id: str,
    start_time: datetime,
    num_events: int = 25,
) -> list[dict]:
    """
    生成代写样本（完全偏离基线）
    - 节奏与该医生正常模式完全不同
    - 可能是另一人代写
    - 书写速度异常均匀（机械感）
    """
    records = []
    current_time = start_time

    for i in range(num_events):
        patient_num = (i % 10) + 1
        patient_id = f"{PATIENT_ID_PREFIX}{patient_num:03d}"
        content = f"代写病历{i + 1}"

        records.append({
            "doctor_id": doctor_id,
            "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": "create",
            "patient_id": patient_id,
            "content": content,
        })

        # 机械般均匀的间隔（约45-55秒），完全不符合正常人的书写节奏
        interval = random.randint(45, 55)
        current_time += timedelta(seconds=interval)

    return records


def generate_backdate_session(
    doctor_id: str,
    start_time: datetime,
    num_events: int = 15,
) -> list[dict]:
    """
    生成倒填样本（时间逻辑矛盾）
    - 时间戳在逻辑上矛盾（同一次会话中后一个事件早于前一个）
    - 模拟事后补填日期的情况
    """
    records = []

    # 正常时间顺序
    normal_times = []
    current_time = start_time
    for i in range(num_events):
        normal_times.append(current_time)
        interval = random.randint(60, 300)
        current_time += timedelta(seconds=interval)

    # 打乱时间顺序，创造时间逻辑矛盾
    # 例如：后面记录的时间反而更早
    times = normal_times.copy()
    random.shuffle(times)

    # 保证至少有明显的时间倒填现象：最后一条记录时间早于第一条
    times[-1] = start_time + timedelta(hours=1)
    times[0] = start_time + timedelta(hours=3)

    for i in range(num_events):
        patient_num = (i % 10) + 1
        patient_id = f"{PATIENT_ID_PREFIX}{patient_num:03d}"
        content = f"倒填病历{i + 1}"

        records.append({
            "doctor_id": doctor_id,
            "timestamp": times[i].strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": "create",
            "patient_id": patient_id,
            "content": content,
        })

    # 按时间排序（让矛盾更明显）
    records.sort(key=lambda x: x["timestamp"])

    return records


def generate_continuity_break_session(
    doctor_id: str,
    start_time: datetime,
    num_events_before: int = 10,
    num_events_after: int = 15,
    break_minutes: int = 180,
) -> list[dict]:
    """
    生成连续性中断样本（长时间停顿后突然加速）
    - 正常书写一段时间
    - 长时间停顿（数小时）
    - 停顿后突然加速书写
    """
    records = []
    current_time = start_time

    # 停顿前正常书写
    for i in range(num_events_before):
        patient_num = (i % 5) + 1
        patient_id = f"{PATIENT_ID_PREFIX}{patient_num:03d}"
        content = f"病历前段{i + 1}"

        records.append({
            "doctor_id": doctor_id,
            "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": "create",
            "patient_id": patient_id,
            "content": content,
        })

        interval = random.randint(60, 180)
        current_time += timedelta(seconds=interval)

    # 长时间停顿（例如3小时）
    current_time += timedelta(minutes=break_minutes)

    # 停顿后突然加速
    for i in range(num_events_after):
        patient_num = (i % 5) + 6
        patient_id = f"{PATIENT_ID_PREFIX}{patient_num:03d}"
        content = f"病历后段{i + 1}"

        records.append({
            "doctor_id": doctor_id,
            "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": "create",
            "patient_id": patient_id,
            "content": content,
        })

        # 加速：间隔从正常变为极短
        if i < num_events_after // 2:
            interval = random.randint(10, 20)  # 10-20秒
        else:
            interval = random.randint(5, 15)  # 5-15秒，极快

        current_time += timedelta(seconds=interval)

    return records


def generate_hospital_sample_data(output_path: Optional[str] = None) -> list[dict]:
    """
    生成全院混合样本数据（正常+各类异常）
    返回所有记录列表
    """
    all_records = []
    base_date = datetime(2024, 1, 15, 8, 0, 0)

    # D001: 正常医生 - 上午正常门诊
    d001_start = base_date.replace(hour=8, minute=0)
    all_records.extend(generate_normal_session("D001", d001_start, num_events=20))

    # D002: 正常医生 - 下午门诊
    d002_start = base_date.replace(hour=14, minute=0)
    all_records.extend(generate_normal_session("D002", d002_start, num_events=18))

    # D003: 突击补写 - 夜间补病历
    d003_start = base_date.replace(hour=22, minute=0)
    all_records.extend(generate_rush_session("D003", d003_start, num_events=35))

    # D004: 代写嫌疑 - 节奏机械均匀
    d004_start = base_date.replace(hour=9, minute=0)
    all_records.extend(generate_ghost_session("D004", d004_start, num_events=30))

    # D005: 倒填嫌疑 - 时间逻辑矛盾
    d005_start = base_date.replace(hour=10, minute=0)
    all_records.extend(generate_backdate_session("D005", d005_start, num_events=15))

    # 按时间排序
    all_records.sort(key=lambda x: x["timestamp"])

    # 保存到CSV
    if output_path:
        save_to_csv(all_records, output_path)
        print(f"示例数据已保存到: {output_path}")

    return all_records


def save_to_csv(records: list[dict], output_path: str) -> None:
    """将记录保存为CSV文件"""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["doctor_id", "timestamp", "event_type", "patient_id", "content"]

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def main():
    """主函数：生成示例数据"""
    import argparse

    parser = argparse.ArgumentParser(description="生成模拟病历书写时间戳数据")
    parser.add_argument(
        "--output",
        "-o",
        default="data/sample_data.csv",
        help="输出文件路径（默认: data/sample_data.csv）",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=42,
        help="随机种子（默认: 42，用于复现）",
    )

    args = parser.parse_args()

    # 设置随机种子
    random.seed(args.seed)

    # 生成数据
    output_path = Path(__file__).parent.parent / args.output
    generate_hospital_sample_data(str(output_path))

    print(f"\n生成样本统计:")
    print(f"- 医生数量: 5 (D001-D005)")
    print(f"- 包含样本类型:")
    print(f"  - D001, D002: 正常书写节奏")
    print(f"  - D003: 突击补写（夜间+加速）")
    print(f"  - D004: 代写嫌疑（节奏机械均匀）")
    print(f"  - D005: 倒填嫌疑（时间逻辑矛盾）")


if __name__ == "__main__":
    main()
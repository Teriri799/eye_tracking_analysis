"""
模拟眼动数据生成器
------------------
生成两类被试的注视数据：
  td（典型发育）：注视集中在眼睛区域
  asd（自闭倾向）：注视集中在嘴巴区域

生成连续的区域注视序列，使 I-DT 算法能正确识别注视点。
所有坐标与 face_stimulus.jpg（1920×1080）中人脸的实际位置对齐。
"""

import csv
import os
import random
import math

SCREEN_W, SCREEN_H = 1920, 1080
# 眼睛中心坐标（对应图片中眼睛的实际位置）
EYES_CENTER = (960, 310)
# 嘴巴中心坐标（对应图片中嘴巴的实际位置）
MOUTH_CENTER = (960, 760)
SPREAD = 20          # 注视点散布半径（像素）
DURATION = 10        # 观看时长（秒）
FREQ = 33            # 采样率（Hz）
INVALID_PROB = 0.03  # 眨眼/无效数据概率


def generate_cluster(center_x, center_y, spread, n_points):
    """生成围绕中心点的一个注视簇（连续采样点）"""
    points = []
    for _ in range(n_points):
        x = center_x + random.gauss(0, spread * 0.5)
        y = center_y + random.gauss(0, spread * 0.5)
        x = max(0, min(SCREEN_W, x))
        y = max(0, min(SCREEN_H, y))
        points.append((x, y))
    return points


def generate_scanpath(group):
    """生成自然观看的扫描路径"""
    points = []
    total_frames = DURATION * FREQ  # 330

    if group == "td":
        # td 组：主要注视眼睛，少量看嘴巴
        regions = [
            ((960, 540), 0.25),     # 起始：画面中心
            (EYES_CENTER, 0.35),    # 注视眼睛
            (MOUTH_CENTER, 0.10),   # 扫到嘴巴
            (EYES_CENTER, 0.20),    # 回到眼睛
            ((960, 540), 0.10),     # 自由扫视
        ]
    else:
        # asd 组：主要注视嘴巴，回避眼睛
        regions = [
            ((960, 540), 0.25),
            (MOUTH_CENTER, 0.35),   # 注视嘴巴
            (EYES_CENTER, 0.10),    # 短暂扫到眼睛
            (MOUTH_CENTER, 0.20),   # 回到嘴巴
            ((960, 540), 0.10),
        ]

    for center, weight in regions:
        n = int(total_frames * weight)
        points_per_cluster = random.randint(6, 15)
        remaining = n
        while remaining > 0:
            cluster_size = min(points_per_cluster, remaining)
            points.extend(generate_cluster(center[0], center[1], SPREAD, cluster_size))
            remaining -= cluster_size

    while len(points) < total_frames:
        points.append(points[-1] if points else (960, 540))
    points = points[:total_frames]
    return points


def generate_subject_data(sub_id, group, output_dir="data"):
    """生成一名被试的 raw_gaze.csv"""
    sub_dir = os.path.join(output_dir, sub_id)
    os.makedirs(sub_dir, exist_ok=True)

    points = generate_scanpath(group)

    output_path = os.path.join(sub_dir, "raw_gaze.csv")
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "x", "y", "validity"])
        for i, (x, y) in enumerate(points):
            t = i / FREQ
            if random.random() < INVALID_PROB:
                writer.writerow([round(t, 3), -1, -1, 0])
            else:
                writer.writerow([round(t, 3), round(x, 1), round(y, 1), 1])

    print(f"已生成 {sub_id} ({group:3s}): {len(points)} 采样点")


def main():
    subjects = []
    for i in range(1, 11):
        subjects.append((f"sub_{i:02d}", "td"))
    for i in range(11, 21):
        subjects.append((f"sub_{i:02d}", "asd"))

    for sub_id, group in subjects:
        generate_subject_data(sub_id, group)

    # 生成被试信息表
    info_path = os.path.join("data", "subjects.csv")
    with open(info_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "group"])
        for sub_id, group in subjects:
            writer.writerow([sub_id, group])
    print(f"\n被试信息表: {info_path}")
    print(f"共生成 {len(subjects)} 名被试 (10 td + 10 asd)")


if __name__ == "__main__":
    random.seed(42)
    main()
"""
眼动数据完整分析程序
====================

功能：
1. 读取并清洗 raw_gaze.csv
2. 使用 I-DT 算法识别注视点
3. 绘制单个被试的扫描轨迹图
4. 绘制单个被试和组级热点图
5. 进行眼睛 AOI 和嘴巴 AOI 分析
6. 计算 TFF、TFD、NF、RegCount
7. 进行 td 与 asd 两组统计检验
8. 绘制箱线图并输出汇总结果

数据目录结构：

data/
├── subjects.csv
├── sub_01/
│   └── raw_gaze.csv
├── sub_02/
│   └── raw_gaze.csv
└── ...

刺激图片：

face_stimulus.jpg

运行前建议先执行：

python generate_mock_data.py

然后运行：

python eye_tracking_analysis.py
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from scipy import stats


# ============================================================
# 一、全局参数
# ============================================================

SCREEN_W = 1920
SCREEN_H = 1080

DATA_DIR = "data"
OUTPUT_DIR = "output"
IMAGE_PATH = "face_stimulus.jpg"

# I-DT 参数
MAX_DISPERSION = 40
MIN_DURATION_MS = 100

# 图片中大致的兴趣区
# 根据 generate_mock_data.py：
# EYES_CENTER = (960, 310)
# MOUTH_CENTER = (960, 760)
AOIS = {
    "eyes": {
        "x1": 400,
        "y1": 160,
        "x2": 1520,
        "y2": 440,
    },
    "mouth": {
        "x1": 430,
        "y1": 640,
        "x2": 1490,
        "y2": 900,
    },
}


# 中文显示设置。
# 如果本机没有对应字体，matplotlib 可能会出现中文警告，
# 不影响程序运行。
plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 二、讲义一：读取与清洗
# ============================================================

def load_and_clean(filepath, screen_w=1920, screen_h=1080):
    """
    读取并清洗眼动原始数据。

    支持：
    - raw_gaze.csv
    - raw_gaze.tsv

    原始数据至少需要包含：
    timestamp, x, y

    如果存在 validity 列：
    - validity == 1 表示有效点
    - validity == 0 表示无效点
    """

    # 根据扩展名自动判断分隔符
    if filepath.lower().endswith(".tsv"):
        df = pd.read_csv(filepath, sep="\t")
    else:
        df = pd.read_csv(filepath)

    required_columns = ["timestamp", "x", "y"]
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"文件缺少必要字段：{missing_columns}，"
            f"当前字段为：{list(df.columns)}"
        )

    original_count = len(df)

    # 如果存在 validity 列，优先使用该列清洗无效点
    if "validity" in df.columns:
        df["validity"] = pd.to_numeric(
            df["validity"],
            errors="coerce"
        )
        df = df[df["validity"] == 1].copy()

    # 确保数据类型正确
    for col in ["timestamp", "x", "y"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # 删除缺失值
    df = df.dropna(
        subset=["timestamp", "x", "y"]
    ).copy()

    # 删除超出屏幕范围的坐标
    df = df[
        (df["x"] >= 0)
        & (df["x"] <= screen_w)
        & (df["y"] >= 0)
        & (df["y"] <= screen_h)
    ].copy()

    # 按时间戳排序
    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    # 删除重复时间戳，保留第一条记录
    # 这一步不是必须，但可以避免时间戳重复影响注视时长计算
    df = df.drop_duplicates(
        subset=["timestamp"],
        keep="first"
    ).reset_index(drop=True)

    print(
        f"[清洗] {os.path.basename(filepath)}："
        f"{original_count} -> {len(df)} 个有效点"
    )

    return df


# ============================================================
# 三、讲义二：I-DT 注视点识别
# ============================================================

def identify_fixations(
    df,
    max_dispersion=40,
    min_duration_ms=100
):
    """
    使用 I-DT 算法识别注视点。

    参数：
    df：
        至少包含 timestamp、x、y 三列。
        timestamp 在本项目中单位为秒。
    max_dispersion：
        x 和 y 方向允许的最大散布范围，单位为像素。
    min_duration_ms：
        最小注视时长，单位为毫秒。

    返回：
    DataFrame，包含：

    start_time：
        注视开始时间，单位为秒
    end_time：
        注视结束时间，单位为秒
    duration_ms：
        注视持续时间，单位为毫秒
    x_mean：
        注视平均 x 坐标
    y_mean：
        注视平均 y 坐标
    point_count：
        注视包含的采样点数量
    """

    columns = [
        "start_time",
        "end_time",
        "duration_ms",
        "x_mean",
        "y_mean",
        "point_count",
    ]

    if df.empty:
        return pd.DataFrame(columns=columns)

    points = df[
        ["timestamp", "x", "y"]
    ].to_numpy(dtype=float)

    fixations = []
    i = 0

    while i < len(points):
        j = i + 1

        # 不断扩大窗口
        while j <= len(points):
            window = points[i:j]

            dx = (
                np.max(window[:, 1])
                - np.min(window[:, 1])
            )
            dy = (
                np.max(window[:, 2])
                - np.min(window[:, 2])
            )

            # 在散布阈值范围内，继续扩大窗口
            if dx <= max_dispersion and dy <= max_dispersion:
                j += 1
            else:
                break

        # j 超出范围时，窗口应为 i 到 len(points)-1
        end_index = min(j - 1, len(points))

        if end_index > i:
            window = points[i:end_index]

            # timestamp 原始单位是秒
            duration_ms = (
                window[-1, 0] - window[0, 0]
            ) * 1000

            if duration_ms >= min_duration_ms:
                fixations.append(
                    [
                        window[0, 0],
                        window[-1, 0],
                        duration_ms,
                        np.mean(window[:, 1]),
                        np.mean(window[:, 2]),
                        len(window),
                    ]
                )

            # 使用非重叠窗口
            i = end_index

        else:
            # 极端情况下避免死循环
            i += 1

    return pd.DataFrame(
        fixations,
        columns=columns
    )


# ============================================================
# 四、讲义三：扫描轨迹图
# ============================================================

def draw_scanpath(
    fix_df,
    bg_image_path,
    output_path,
    title=None
):
    """
    绘制单个被试的注视轨迹图。
    """

    if fix_df.empty:
        print(f"[跳过] 没有注视点：{output_path}")
        return

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    if os.path.exists(bg_image_path):
        bg = Image.open(bg_image_path)
        ax.imshow(
            bg,
            extent=[
                0,
                SCREEN_W,
                SCREEN_H,
                0,
            ]
        )

    xs = fix_df["x_mean"].to_numpy()
    ys = fix_df["y_mean"].to_numpy()
    durations = fix_df["duration_ms"].to_numpy()

    max_duration = max(
        float(np.max(durations)),
        1
    )

    sizes = (
        durations / max_duration
    ) * 100 + 20

    # 连接注视点，表示扫描顺序
    ax.plot(
        xs,
        ys,
        color="blue",
        alpha=0.55,
        linewidth=1.5,
        zorder=2,
    )

    # 绘制注视点
    ax.scatter(
        xs,
        ys,
        s=sizes,
        c=np.arange(len(xs)),
        cmap="viridis",
        alpha=0.8,
        edgecolors="white",
        linewidths=0.8,
        zorder=3,
    )

    # 标记注视顺序
    for index, (x, y) in enumerate(zip(xs, ys), start=1):
        ax.text(
            x,
            y,
            str(index),
            color="black",
            fontsize=8,
            ha="center",
            va="center",
            zorder=4,
        )

    # 标记第一个注视点
    ax.scatter(
        xs[0],
        ys[0],
        s=220,
        c="yellow",
        marker="*",
        edgecolors="black",
        zorder=5,
        label="第一个注视点",
    )

    ax.set_xlim(0, SCREEN_W)
    ax.set_ylim(SCREEN_H, 0)
    ax.set_xlabel("屏幕 x 坐标")
    ax.set_ylabel("屏幕 y 坐标")

    if title:
        ax.set_title(title)

    ax.legend()
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()


# ============================================================
# 五、讲义三：单个被试热点图
# ============================================================

def draw_heatmap(
    fix_df,
    bg_image_path,
    output_path,
    title=None
):
    """
    绘制单个被试的注视热点图。
    """

    if fix_df.empty:
        print(f"[跳过] 没有注视点：{output_path}")
        return

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    if os.path.exists(bg_image_path):
        bg = Image.open(
            bg_image_path
        ).convert("L")

        ax.imshow(
            bg,
            cmap="gray",
            extent=[
                0,
                SCREEN_W,
                SCREEN_H,
                0,
            ],
            alpha=0.6,
        )

    x = fix_df["x_mean"].to_numpy()
    y = fix_df["y_mean"].to_numpy()

    hist = ax.hist2d(
        x,
        y,
        bins=[60, 34],
        range=[
            [0, SCREEN_W],
            [0, SCREEN_H],
        ],
        cmap="hot",
        alpha=0.75,
    )

    fig.colorbar(
        hist[3],
        ax=ax,
        label="注视点数量"
    )

    ax.set_xlim(0, SCREEN_W)
    ax.set_ylim(SCREEN_H, 0)

    if title:
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()


# ============================================================
# 六、讲义三：组级热点图
# ============================================================

def draw_group_heatmap(
    fix_list,
    bg_image_path,
    output_path,
    title=None
):
    """
    绘制组级热点图。

    fix_list：
        多个被试的 fixation DataFrame 列表。
    """

    all_x = []
    all_y = []

    for fix_df in fix_list:
        if fix_df.empty:
            continue

        all_x.extend(
            fix_df["x_mean"].tolist()
        )
        all_y.extend(
            fix_df["y_mean"].tolist()
        )

    if len(all_x) == 0:
        print(f"[跳过] 组内没有注视点：{output_path}")
        return

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    if os.path.exists(bg_image_path):
        bg = Image.open(
            bg_image_path
        ).convert("L")

        ax.imshow(
            bg,
            cmap="gray",
            extent=[
                0,
                SCREEN_W,
                SCREEN_H,
                0,
            ],
            alpha=0.55,
        )

    hist = ax.hist2d(
        all_x,
        all_y,
        bins=[60, 34],
        range=[
            [0, SCREEN_W],
            [0, SCREEN_H],
        ],
        cmap="hot",
        alpha=0.8,
    )

    fig.colorbar(
        hist[3],
        ax=ax,
        label="组内注视点数量"
    )

    ax.set_xlim(0, SCREEN_W)
    ax.set_ylim(SCREEN_H, 0)

    if title:
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()


# ============================================================
# 七、讲义四：AOI 判断与指标计算
# ============================================================

def in_aoi(x, y, aoi):
    """
    判断一个坐标是否位于矩形 AOI 内。
    """

    return (
        aoi["x1"] <= x <= aoi["x2"]
        and aoi["y1"] <= y <= aoi["y2"]
    )


def compute_aoi_metrics(
    fix_df,
    aoi,
    stim_onset=0
):
    """
    计算一个 AOI 的四个核心指标：

    TFF：
        Time to First Fixation，首次注视时间，单位为毫秒

    TFD：
        Total Fixation Duration，总注视时长，单位为毫秒

    NF：
        Number of Fixations，注视点数量

    RegCount：
        回视次数
    """

    if fix_df.empty:
        return {
            "TFF": np.nan,
            "TFD": 0.0,
            "NF": 0,
            "RegCount": 0,
        }

    in_aoi_list = []

    for _, row in fix_df.iterrows():
        in_aoi_list.append(
            in_aoi(
                row["x_mean"],
                row["y_mean"],
                aoi
            )
        )

    in_aoi_array = np.array(
        in_aoi_list,
        dtype=bool
    )

    aoi_fix = fix_df[
        in_aoi_array
    ].copy()

    if aoi_fix.empty:
        return {
            "TFF": np.nan,
            "TFD": 0.0,
            "NF": 0,
            "RegCount": 0,
        }

    # timestamp 单位是秒，转换为毫秒
    tff = (
        aoi_fix.iloc[0]["start_time"]
        - stim_onset
    ) * 1000

    tfd = aoi_fix[
        "duration_ms"
    ].sum()

    nf = len(aoi_fix)

    # 按讲义要求统计 0 -> 1 的次数
    reg_count = 0
    previous = 0

    for current in in_aoi_array.astype(int):
        if previous == 0 and current == 1:
            reg_count += 1
        previous = current

    return {
        "TFF": float(tff),
        "TFD": float(tfd),
        "NF": int(nf),
        "RegCount": int(reg_count),
    }


# ============================================================
# 八、批量 AOI 分析
# ============================================================

def analyze_subject(
    subject_id,
    group,
    data_dir=DATA_DIR,
    output_dir=OUTPUT_DIR,
    image_path=IMAGE_PATH
):
    """
    分析一个被试。
    """

    raw_path = os.path.join(
        data_dir,
        subject_id,
        "raw_gaze.csv"
    )

    if not os.path.exists(raw_path):
        print(f"[警告] 文件不存在：{raw_path}")
        return None, None

    # 1. 读取与清洗
    gaze_df = load_and_clean(raw_path)

    # 2. 识别注视点
    fix_df = identify_fixations(
        gaze_df,
        max_dispersion=MAX_DISPERSION,
        min_duration_ms=MIN_DURATION_MS,
    )

    print(
        f"[注视] {subject_id}："
        f"{len(fix_df)} 个注视点"
    )

    # 创建被试输出目录
    subject_output_dir = os.path.join(
        output_dir,
        subject_id
    )
    os.makedirs(
        subject_output_dir,
        exist_ok=True
    )

    # 3. 保存注视点数据
    fixation_path = os.path.join(
        subject_output_dir,
        "fixations.csv"
    )
    fix_df.to_csv(
        fixation_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 4. 绘制轨迹图
    scanpath_path = os.path.join(
        subject_output_dir,
        "scanpath.png"
    )

    draw_scanpath(
        fix_df,
        image_path,
        scanpath_path,
        title=f"{subject_id} ({group}) 扫描轨迹",
    )

    # 5. 绘制热点图
    heatmap_path = os.path.join(
        subject_output_dir,
        "heatmap.png"
    )

    draw_heatmap(
        fix_df,
        image_path,
        heatmap_path,
        title=f"{subject_id} ({group}) 注视热点",
    )

    # 6. 计算 AOI 指标
    eyes_metrics = compute_aoi_metrics(
        fix_df,
        AOIS["eyes"]
    )

    mouth_metrics = compute_aoi_metrics(
        fix_df,
        AOIS["mouth"]
    )

    result = {
        "subject_id": subject_id,
        "group": group,

        "TFF_eyes": eyes_metrics["TFF"],
        "TFD_eyes": eyes_metrics["TFD"],
        "NF_eyes": eyes_metrics["NF"],
        "RegCount_eyes": eyes_metrics["RegCount"],

        "TFF_mouth": mouth_metrics["TFF"],
        "TFD_mouth": mouth_metrics["TFD"],
        "NF_mouth": mouth_metrics["NF"],
        "RegCount_mouth": mouth_metrics["RegCount"],

        "total_fixations": len(fix_df),
        "valid_gaze_points": len(gaze_df),
    }

    return result, fix_df


# ============================================================
# 九、统计检验
# ============================================================

def safe_shapiro(values):
    """
    安全执行 Shapiro-Wilk 正态性检验。
    """

    values = pd.Series(values).dropna()

    if len(values) < 3:
        return {
            "W": np.nan,
            "p": np.nan,
        }

    # Shapiro 对样本量过大时会发出警告
    if len(values) > 5000:
        values = values.sample(
            5000,
            random_state=42
        )

    result = stats.shapiro(values)

    return {
        "W": float(result.statistic),
        "p": float(result.pvalue),
    }


def run_group_statistics(summary_df):
    """
    对 td 和 asd 两组进行统计检验。

    主要比较：
    1. 眼睛 AOI 的 TFD
    2. 嘴巴 AOI 的 TFD
    """

    statistic_results = []

    for metric in ["TFD_eyes", "TFD_mouth"]:
        td_values = summary_df[
            summary_df["group"] == "td"
        ][metric].dropna()

        asd_values = summary_df[
            summary_df["group"] == "asd"
        ][metric].dropna()

        print("\n" + "=" * 60)
        print(f"指标：{metric}")
        print("=" * 60)

        print(
            f"td：n={len(td_values)}, "
            f"均值={td_values.mean():.2f}, "
            f"标准差={td_values.std():.2f}"
        )

        print(
            f"asd：n={len(asd_values)}, "
            f"均值={asd_values.mean():.2f}, "
            f"标准差={asd_values.std():.2f}"
        )

        td_normality = safe_shapiro(td_values)
        asd_normality = safe_shapiro(asd_values)

        print(
            f"td Shapiro-Wilk："
            f"W={td_normality['W']:.4f}, "
            f"p={td_normality['p']:.4f}"
        )

        print(
            f"asd Shapiro-Wilk："
            f"W={asd_normality['W']:.4f}, "
            f"p={asd_normality['p']:.4f}"
        )

        if len(td_values) >= 2 and len(asd_values) >= 2:
            # Welch 独立样本 t 检验，不要求两组方差相等
            t_result = stats.ttest_ind(
                td_values,
                asd_values,
                equal_var=False
            )

            # Mann-Whitney U 非参数检验
            u_result = stats.mannwhitneyu(
                td_values,
                asd_values,
                alternative="two-sided"
            )

            print(
                f"Welch t-test："
                f"t={t_result.statistic:.4f}, "
                f"p={t_result.pvalue:.4f}"
            )

            print(
                f"Mann-Whitney U："
                f"U={u_result.statistic:.4f}, "
                f"p={u_result.pvalue:.4f}"
            )

            statistic_results.append(
                {
                    "metric": metric,
                    "td_n": len(td_values),
                    "asd_n": len(asd_values),
                    "td_mean": td_values.mean(),
                    "td_sd": td_values.std(),
                    "asd_mean": asd_values.mean(),
                    "asd_sd": asd_values.std(),
                    "td_shapiro_p": td_normality["p"],
                    "asd_shapiro_p": asd_normality["p"],
                    "welch_t": t_result.statistic,
                    "welch_p": t_result.pvalue,
                    "mannwhitney_u": u_result.statistic,
                    "mannwhitney_p": u_result.pvalue,
                }
            )

    return pd.DataFrame(statistic_results)


# ============================================================
# 十、绘制箱线图
# ============================================================

def draw_boxplot(
    summary_df,
    column,
    output_path,
    title,
    ylabel
):
    """
    绘制 td 与 asd 两组箱线图。
    """

    td_values = summary_df[
        summary_df["group"] == "td"
    ][column].dropna()

    asd_values = summary_df[
        summary_df["group"] == "asd"
    ][column].dropna()

    if len(td_values) == 0 and len(asd_values) == 0:
        print(f"[跳过] 没有可用于绘图的数据：{column}")
        return

    plt.figure(figsize=(7, 5))

    plt.boxplot(
        [td_values, asd_values],
        tick_labels=["TD", "ASD"],
        patch_artist=True,
        boxprops={
            "facecolor": "lightblue"
        },
        medianprops={
            "color": "red",
            "linewidth": 2
        },
    )

    # 添加每个被试的原始数据点
    x_td = np.random.normal(
        1,
        0.04,
        size=len(td_values)
    )
    x_asd = np.random.normal(
        2,
        0.04,
        size=len(asd_values)
    )

    plt.scatter(
        x_td,
        td_values,
        color="black",
        alpha=0.7,
        zorder=3,
    )

    plt.scatter(
        x_asd,
        asd_values,
        color="black",
        alpha=0.7,
        zorder=3,
    )

    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()


# ============================================================
# 十一、主程序
# ============================================================

def main():
    """
    执行完整分析流程。
    """

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    subjects_path = os.path.join(
        DATA_DIR,
        "subjects.csv"
    )

    if not os.path.exists(subjects_path):
        raise FileNotFoundError(
            f"没有找到被试信息表：{subjects_path}\n"
            f"请先运行 generate_mock_data.py"
        )

    subjects_df = pd.read_csv(
        subjects_path
    )

    required_columns = [
        "subject_id",
        "group"
    ]

    for col in required_columns:
        if col not in subjects_df.columns:
            raise ValueError(
                f"subjects.csv 缺少字段：{col}"
            )

    all_results = []
    fixation_by_group = {
        "td": [],
        "asd": [],
    }

    # 分析全部被试
    for _, row in subjects_df.iterrows():
        subject_id = str(row["subject_id"])
        group = str(row["group"]).lower()

        result, fix_df = analyze_subject(
            subject_id=subject_id,
            group=group,
            data_dir=DATA_DIR,
            output_dir=OUTPUT_DIR,
            image_path=IMAGE_PATH,
        )

        if result is not None:
            all_results.append(result)

            if group not in fixation_by_group:
                fixation_by_group[group] = []

            fixation_by_group[group].append(fix_df)

    if len(all_results) == 0:
        raise RuntimeError(
            "没有成功分析任何被试。"
        )

    # 汇总 AOI 指标
    summary_df = pd.DataFrame(
        all_results
    )

    summary_path = os.path.join(
        OUTPUT_DIR,
        "all_aoi_metrics.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("AOI 指标汇总")
    print("=" * 60)
    print(summary_df.to_string(index=False))
    print(f"\n已保存：{summary_path}")

    # 绘制组级热点图
    for group, fix_list in fixation_by_group.items():
        if len(fix_list) == 0:
            continue

        group_heatmap_path = os.path.join(
            OUTPUT_DIR,
            f"group_heatmap_{group}.png"
        )

        draw_group_heatmap(
            fix_list=fix_list,
            bg_image_path=IMAGE_PATH,
            output_path=group_heatmap_path,
            title=f"{group.upper()} 组级注视热点图",
        )

    # 统计检验
    stats_df = run_group_statistics(
        summary_df
    )

    stats_path = os.path.join(
        OUTPUT_DIR,
        "statistical_results.csv"
    )

    stats_df.to_csv(
        stats_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n统计结果已保存：{stats_path}")

    # 绘制眼睛 AOI TFD 箱线图
    draw_boxplot(
        summary_df=summary_df,
        column="TFD_eyes",
        output_path=os.path.join(
            OUTPUT_DIR,
            "boxplot_TFD_eyes.png"
        ),
        title="TD 与 ASD 组眼睛 AOI 总注视时长",
        ylabel="总注视时长（毫秒）",
    )

    # 绘制嘴巴 AOI TFD 箱线图
    draw_boxplot(
        summary_df=summary_df,
        column="TFD_mouth",
        output_path=os.path.join(
            OUTPUT_DIR,
            "boxplot_TFD_mouth.png"
        ),
        title="TD 与 ASD 组嘴巴 AOI 总注视时长",
        ylabel="总注视时长（毫秒）",
    )

    print("\n" + "=" * 60)
    print("全部分析完成")
    print("=" * 60)
    print(f"结果目录：{OUTPUT_DIR}")
    print("主要结果文件：")
    print("1. all_aoi_metrics.csv")
    print("2. statistical_results.csv")
    print("3. group_heatmap_td.png")
    print("4. group_heatmap_asd.png")
    print("5. boxplot_TFD_eyes.png")
    print("6. boxplot_TFD_mouth.png")


if __name__ == "__main__":
    # 避免部分 scipy / matplotlib 版本产生不必要的警告
    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning
    )

    main()

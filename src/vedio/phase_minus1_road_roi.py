# -*- coding: utf-8 -*-
"""
Phase -1: 道路 ROI 掩膜生成
在 phase0_preprocess 之前运行，基于 LSD 线段检测生成道路 ROI 掩膜，
用于遮盖视频帧中的无效区域（建筑、停车场、植被等）。

处理流程:
  1. 正射图 LSD → 长度加权角度直方图 → θ_ortho (道路主方向)
  2. θ_video = θ_ortho - coarse_rotation_deg
  3. 视频帧 LSD → 三重过滤（长度+角度+横向） → 道路线段
  4. 画线 + 大核膨胀 + 最大连通域 → ROI 掩膜
  5. 覆盖率校验 + HSV 回退 → 最终掩膜

用法:
    python src/vedio/phase_minus1_road_roi.py \\
        --config configs/video_pipeline.yaml \\
        [--video data/vedio/DJI_0980.MP4]
"""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

# ---- 项目内依赖 ----
# 添加项目根目录到 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

if True:
    _VEDIO_DIR = Path(__file__).resolve().parent
    if str(_VEDIO_DIR) not in sys.path:
        sys.path.insert(0, str(_VEDIO_DIR))

from phase0_preprocess import scan_video_dir
from preload_utils import preload_geotiff

try:
    import rasterio
except ImportError:
    rasterio = None
    print("[phase_roi] 警告: rasterio 未安装，正射图读取将不可用")


# =====================================================================
#  Step 1: 从正射图检测道路主方向
# =====================================================================

def detect_road_direction_ortho(ortho_path, downsample_factor=4):
    """从正射图有效区域做 LSD，通过长度加权角度直方图确定道路主方向。

    Parameters
    ----------
    ortho_path : str or Path
        正射图 GeoTIFF 路径。
    downsample_factor : int
        降采样倍数（提升 LSD 速度，道路方向是全局属性）。

    Returns
    -------
    theta_ortho : float
        道路主方向角度 (度, [0, 180))。
    """
    if rasterio is None:
        raise ImportError("需要 rasterio 来读取 GeoTIFF 正射图")

    ortho_path = Path(ortho_path)
    print(f"[detect_ortho] 读取正射图: {ortho_path}")

    # 预加载整个 GeoTIFF 到内存
    ortho_info = preload_geotiff(ortho_path)
    ortho_img = ortho_info['img']
    n_bands = ortho_info['count']

    h, w = ortho_img.shape[:2]
    print(f"[detect_ortho] 正射图尺寸: {w} x {h}, 波段: {n_bands}")

    # ---- 有效区域掩膜（排除 Pix4D 黑边） ----
    valid_mask = np.all(ortho_img > 0, axis=2)

    # ---- 降采样 ----
    if downsample_factor > 1:
        new_w, new_h = w // downsample_factor, h // downsample_factor
        ortho_small = cv2.resize(ortho_img, (new_w, new_h),
                                 interpolation=cv2.INTER_LINEAR)
        valid_small = cv2.resize(valid_mask.astype(np.uint8), (new_w, new_h),
                                 interpolation=cv2.INTER_NEAREST)
        valid_small = valid_small > 0
    else:
        ortho_small = ortho_img
        valid_small = valid_mask

    # ---- 灰度 + LSD ----
    gray = cv2.cvtColor(ortho_small, cv2.COLOR_BGR2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines_raw, _, _, _ = lsd.detect(gray)

    if lines_raw is None or len(lines_raw) == 0:
        raise RuntimeError("[detect_ortho] LSD 未检测到任何线段")

    lines = lines_raw.reshape(-1, 4)
    print(f"[detect_ortho] LSD 检测到 {len(lines)} 条线段 (降采样后)")

    # ---- 过滤：只保留中点在有效区域内的线段 ----
    mid_x = ((lines[:, 0] + lines[:, 2]) / 2).astype(int)
    mid_y = ((lines[:, 1] + lines[:, 3]) / 2).astype(int)
    sh, sw = ortho_small.shape[:2]
    mid_x = np.clip(mid_x, 0, sw - 1)
    mid_y = np.clip(mid_y, 0, sh - 1)
    valid_idx = valid_small[mid_y, mid_x]
    lines = lines[valid_idx]
    print(f"[detect_ortho] 有效区域内线段: {len(lines)}")

    if len(lines) == 0:
        raise RuntimeError("[detect_ortho] 有效区域内无线段")

    # ---- 长度加权角度直方图 ----
    dx = lines[:, 2] - lines[:, 0]
    dy = lines[:, 3] - lines[:, 1]
    lengths = np.sqrt(dx**2 + dy**2)
    angles = np.arctan2(dy, dx) * 180.0 / np.pi  # [-180, 180]
    angles = angles % 180  # 归一化到 [0, 180)

    # 1° bin, 0-180
    n_bins = 180
    histogram = np.zeros(n_bins)
    bins = np.clip(angles.astype(int), 0, n_bins - 1)
    for i, (b, l) in enumerate(zip(bins, lengths)):
        histogram[b] += l

    # ---- 峰值检测 + 抛物线插值 ----
    peak_bin = np.argmax(histogram)

    # 抛物线插值 (处理 0/179 边界)
    left = histogram[(peak_bin - 1) % n_bins]
    center = histogram[peak_bin]
    right = histogram[(peak_bin + 1) % n_bins]

    if center > 0:
        delta = (left - right) / (2 * (left - 2 * center + right))
        delta = np.clip(delta, -0.5, 0.5)
    else:
        delta = 0

    theta_ortho = (peak_bin + delta) % 180

    # 峰值强度检查
    peak_to_median = center / (np.median(histogram[histogram > 0]) if np.any(histogram > 0) else 1)
    print(f"[detect_ortho] θ_ortho = {theta_ortho:.1f}°, "
          f"峰值/中位数 = {peak_to_median:.1f}")

    if peak_to_median < 2.0:
        print(f"[detect_ortho] 警告: 峰值不够明显 ({peak_to_median:.1f}x), "
              f"道路方向可能不准确")

    return theta_ortho


# =====================================================================
#  Step 2: 从视频提取样本帧
# =====================================================================

def extract_sample_frames(video_path, sample_positions=None, expected_resolution=None):
    """从视频中提取多个样本帧。

    Parameters
    ----------
    video_path : str or Path
        视频文件路径。
    sample_positions : list of float
        采样位置 (0-1 之间, 表示视频进度百分比)。
    expected_resolution : str or None
        期望分辨率标识 ("4K", "5.1K")。

    Returns
    -------
    samples : list of (int, ndarray)
        (帧号, BGR 图像) 列表。
    """
    if sample_positions is None:
        sample_positions = [0.1, 0.25, 0.5, 0.75, 0.9]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[extract_frames] 视频总帧数: {total_frames}, FPS: {fps:.1f}")

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"无法获取视频帧数: {video_path}")

    # 预加载所有需要的帧到内存
    target_indices = set()
    for pos in sample_positions:
        frame_idx = max(0, min(int(total_frames * pos), total_frames - 1))
        target_indices.add(frame_idx)

    print(f"[extract_frames] 预加载 {len(target_indices)} 个目标帧到内存...")
    all_frames = {}
    for i in range(total_frames):
        ret, frame = cap.read()
        if ret and frame is not None:
            if i in target_indices:
                all_frames[i] = frame
        if len(all_frames) == len(target_indices):
            break
    cap.release()

    samples = []
    for pos in sample_positions:
        frame_idx = max(0, min(int(total_frames * pos), total_frames - 1))
        if frame_idx in all_frames:
            frame = all_frames[frame_idx]
            samples.append((frame_idx, frame))
            h, w = frame.shape[:2]
            print(f"  帧 #{frame_idx}: {w}x{h}")
        else:
            print(f"  帧 #{frame_idx}: 读取失败 (pos={pos})")
    del all_frames  # 释放预加载内存

    if not samples:
        raise RuntimeError(f"无法从视频中提取任何帧: {video_path}")

    return samples


# =====================================================================
#  Step 3: LSD 线段检测
# =====================================================================

def detect_lines_lsd(frame_gray):
    """对灰度图做 LSD 线段检测。

    Parameters
    ----------
    frame_gray : ndarray (H, W)
        灰度图像。

    Returns
    -------
    lines : ndarray (N, 4)
        线段端点 [x1, y1, x2, y2]。
    """
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines_raw, _, _, _ = lsd.detect(frame_gray)

    if lines_raw is None or len(lines_raw) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    return lines_raw.reshape(-1, 4)


# =====================================================================
#  Step 2.5: 从视频帧直接检测道路方向 (交叉验证)
# =====================================================================

def detect_road_direction_video(frame_gray, min_length=30):
    """从单个视频帧的 LSD 线段中检测道路主方向。

    用作正射图角度估计的交叉验证: coarse_rotation_deg 是粗近似值，
    直接从视频帧检测可以修正偏差。

    Parameters
    ----------
    frame_gray : ndarray (H, W)
        灰度图像。
    min_length : float
        参与统计的最小线段长度。

    Returns
    -------
    theta_video : float
        检测到的道路主方向 (度, [0, 180))。
    confidence : float
        峰值/中位数比 (越高越可靠)。
    """
    lines = detect_lines_lsd(frame_gray)
    if lines is None or len(lines) == 0:
        return None, 0.0

    dx = lines[:, 2] - lines[:, 0]
    dy = lines[:, 3] - lines[:, 1]
    lengths = np.sqrt(dx**2 + dy**2)
    angles = np.arctan2(dy, dx) * 180.0 / np.pi
    angles = angles % 180

    # 长度过滤
    mask = lengths >= min_length
    if mask.sum() == 0:
        return None, 0.0
    angles_f = angles[mask]
    lengths_f = lengths[mask]

    # 长度加权角度直方图
    n_bins = 180
    histogram = np.zeros(n_bins)
    bins = np.clip(angles_f.astype(int), 0, n_bins - 1)
    for b, l in zip(bins, lengths_f):
        histogram[b] += l

    # 平滑直方图 (3° 窗口) 减少噪声
    kernel = np.ones(3) / 3
    histogram_smooth = np.convolve(histogram, kernel, mode='same')

    peak_bin = np.argmax(histogram_smooth)

    # 抛物线插值
    left = histogram_smooth[(peak_bin - 1) % n_bins]
    center = histogram_smooth[peak_bin]
    right = histogram_smooth[(peak_bin + 1) % n_bins]

    if center > 0:
        denom = left - 2 * center + right
        delta = (left - right) / (2 * denom) if abs(denom) > 1e-10 else 0
        delta = np.clip(delta, -0.5, 0.5)
    else:
        delta = 0

    theta = (peak_bin + delta) % 180

    nonzero = histogram_smooth[histogram_smooth > 0]
    confidence = float(center / np.median(nonzero)) if len(nonzero) > 0 else 0.0

    return float(theta), confidence


# =====================================================================
#  Step 4: 线段三重过滤
# =====================================================================

def filter_road_lines(lines, road_angle_deg, min_length=30, angle_tol=15,
                      keep_cross=False, cross_tol=10):
    """三重过滤: 长度 + 角度 + (可选)横向标线。

    Parameters
    ----------
    lines : ndarray (N, 4)
        线段端点 [x1, y1, x2, y2]。
    road_angle_deg : float
        道路方向角度 (度, [0, 180))。
    min_length : float
        最小线段长度 (像素)。
    angle_tol : float
        道路方向角度容差 (度)。
    keep_cross : bool
        是否保留垂直于道路方向的线段 (人行横道等)。
    cross_tol : float
        横向线段角度容差 (度)。

    Returns
    -------
    filtered : ndarray (M, 4)
        过滤后的线段。
    """
    if len(lines) == 0:
        return lines

    dx = lines[:, 2] - lines[:, 0]
    dy = lines[:, 3] - lines[:, 1]
    lengths = np.sqrt(dx**2 + dy**2)

    # ---- (a) 长度过滤 ----
    mask_len = lengths >= min_length

    # ---- (b) 角度过滤 ----
    angles = np.arctan2(dy, dx) * 180.0 / np.pi
    angles = angles % 180  # 归一化到 [0, 180)

    diff = np.abs(angles - road_angle_deg)
    diff = np.minimum(diff, 180 - diff)  # 处理 0/180 边界
    mask_angle = diff <= angle_tol

    # ---- (c) 可选: 横向线段 ----
    if keep_cross:
        cross_angle = (road_angle_deg + 90) % 180
        cross_diff = np.abs(angles - cross_angle)
        cross_diff = np.minimum(cross_diff, 180 - cross_diff)
        mask_cross = cross_diff <= cross_tol
        mask_angle = mask_angle | mask_cross

    # ---- 综合过滤 ----
    mask = mask_len & mask_angle
    filtered = lines[mask]

    n_total = len(lines)
    n_len = mask_len.sum()
    n_angle = (mask_len & mask_angle).sum()
    print(f"[filter] {n_total} → 长度≥{min_length}: {n_len} "
          f"→ 角度±{angle_tol}°: {n_angle}")

    return filtered


# =====================================================================
#  Step 5: 从筛选后线段生成 ROI 掩膜
# =====================================================================

def generate_roi_mask(lines, frame_shape, line_thickness=8, dilate_factor=0.10):
    """从过滤后线段生成 ROI 掩膜。

    Parameters
    ----------
    lines : ndarray (N, 4)
        过滤后的线段。
    frame_shape : tuple (H, W)
        帧尺寸。
    line_thickness : int
        线段绘制厚度。
    dilate_factor : float
        膨胀半径 = min(H, W) * dilate_factor。

    Returns
    -------
    mask : ndarray (H, W) uint8
        ROI 掩膜 (255=道路, 0=非道路)。
    """
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    # 1. 画出线段
    for x1, y1, x2, y2 in lines:
        cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)),
                 color=255, thickness=line_thickness)

    # 2. 大核膨胀
    dilate_r = int(min(h, w) * dilate_factor)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * dilate_r + 1, 2 * dilate_r + 1))
    mask = cv2.dilate(mask, kernel, iterations=1)

    # 3. 只保留最大连通域
    n_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(mask)
    if n_labels > 2:
        areas = stats_cc[1:, cv2.CC_STAT_AREA]
        largest = 1 + np.argmax(areas)
        mask = ((labels == largest) * 255).astype(np.uint8)

    roi_ratio = (mask > 0).sum() / mask.size
    print(f"[generate_mask] 膨胀半径: {dilate_r}px, "
          f"连通域: {n_labels - 1}, ROI 覆盖: {roi_ratio:.1%}")

    return mask


# =====================================================================
#  Step 6: 掩膜校验与回退
# =====================================================================

def validate_and_fix_roi_mask(mask, frame_bgr, road_angle, lines_gray,
                              frame_shape, min_coverage=0.05, max_coverage=0.60,
                              line_thickness=8, dilate_factor=0.10,
                              angle_tol=15, min_length=30):
    """校验 ROI 掩膜覆盖率，执行回退策略。

    Parameters
    ----------
    mask : ndarray (H, W) uint8
        生成的 ROI 掩膜。
    frame_bgr : ndarray (H, W, 3)
        原始帧 (用于 HSV 回退)。
    road_angle : float
        道路方向角度。
    lines_gray : ndarray
        帧灰度图 (用于重试)。
    frame_shape : tuple
        帧尺寸。
    min_coverage : float
        最小覆盖率。
    max_coverage : float
        最大覆盖率。
    (其余参数传递给 filter_road_lines / generate_roi_mask)

    Returns
    -------
    mask : ndarray (H, W) uint8
        校验后的掩膜。
    status : str
        "valid" / "fallback_wider" / "fallback_full" / "fallback_hsv"
    """
    h, w = frame_shape[:2]
    roi_ratio = (mask > 0).sum() / mask.size

    # ---- 覆盖率过小 ----
    if roi_ratio < min_coverage:
        print(f"[validate] ROI 过小 ({roi_ratio:.1%}), 以 2x 容差重试")
        # 用 2x angle_tol 重试
        lines_retry = filter_road_lines(
            detect_lines_lsd(lines_gray), road_angle,
            min_length=max(min_length // 2, 15),
            angle_tol=angle_tol * 2,
        )
        if len(lines_retry) > 0:
            mask = generate_roi_mask(lines_retry, frame_shape,
                                     line_thickness, dilate_factor)
            roi_ratio = (mask > 0).sum() / mask.size

        if roi_ratio < min_coverage:
            print(f"[validate] 重试仍过小 ({roi_ratio:.1%}), 回退全图")
            mask = np.full((h, w), 255, dtype=np.uint8)
            return mask, "fallback_full"

        return mask, "fallback_wider"

    # ---- 覆盖率过大 ----
    if roi_ratio > max_coverage:
        print(f"[validate] ROI 过大 ({roi_ratio:.1%}), 叠加 HSV 掩膜")
        hsv_mask = create_road_mask_hsv_local(frame_bgr)
        if hsv_mask is not None:
            # HSV 掩膜可能尺寸不同，需要缩放
            if hsv_mask.shape[:2] != (h, w):
                hsv_mask = cv2.resize(hsv_mask, (w, h),
                                      interpolation=cv2.INTER_NEAREST)
            mask = cv2.bitwise_and(mask, hsv_mask)
            roi_ratio = (mask > 0).sum() / mask.size
            print(f"[validate] HSV 交集后: {roi_ratio:.1%}")
        return mask, "fallback_hsv"

    # ---- 正常 ----
    print(f"[validate] ROI 有效: {roi_ratio:.1%}")
    return mask, "valid"


def create_road_mask_hsv_local(image):
    """本地 HSV 道路掩膜 (回退用)，复用 phase1_level2_match 的逻辑。

    Parameters
    ----------
    image : ndarray (H, W, 3)
        BGR 图像。

    Returns
    -------
    mask : ndarray (H, W) uint8
        道路掩膜。
    """
    # 尝试导入项目内的 create_road_mask_hsv
    try:
        from phase1_level2_match import create_road_mask_hsv
        return create_road_mask_hsv(image, downsample_factor=1)
    except ImportError:
        pass

    # 本地实现 (独立版本，不依赖 phase1_level2_match)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # 排除植被
    vegetation = ((h_ch >= 30) & (h_ch <= 90) & (s_ch > 50)).astype(np.uint8) * 255
    veg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    vegetation = cv2.dilate(vegetation, veg_kernel, iterations=1)

    # 非植被区域中的路面
    non_veg = (vegetation == 0)
    road_mask = (non_veg & (v_ch >= 60) & (v_ch <= 220)).astype(np.uint8) * 255

    # 形态学清理
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, clean_kernel)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, close_kernel)

    # 连通域过滤
    n_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(
        road_mask, connectivity=8)
    min_area = image.shape[0] * image.shape[1] * 0.005
    filtered = np.zeros_like(road_mask)
    for i in range(1, n_labels):
        if stats_cc[i, cv2.CC_STAT_AREA] >= min_area:
            filtered[labels == i] = 255

    return filtered


# =====================================================================
#  多帧聚合
# =====================================================================

def aggregate_masks_from_samples(masks_list):
    """多帧掩膜聚合（像素中位数）。

    Parameters
    ----------
    masks_list : list of ndarray (H, W)
        各帧的 ROI 掩膜。

    Returns
    -------
    aggregated : ndarray (H, W) uint8
        聚合后的掩膜。
    """
    if len(masks_list) == 0:
        raise ValueError("masks_list 为空")
    if len(masks_list) == 1:
        return masks_list[0].copy()

    # 统一尺寸（取第一个为基准）
    ref_shape = masks_list[0].shape
    resized = []
    for m in masks_list:
        if m.shape != ref_shape:
            m = cv2.resize(m, (ref_shape[1], ref_shape[0]),
                           interpolation=cv2.INTER_NEAREST)
        resized.append(m)

    stack = np.stack(resized, axis=0)  # (N, H, W)
    # 中位数 → 二值化
    median_mask = np.median(stack.astype(np.float32), axis=0)
    result = ((median_mask > 127) * 255).astype(np.uint8)

    # 最大连通域
    n_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(result)
    if n_labels > 2:
        areas = stats_cc[1:, cv2.CC_STAT_AREA]
        largest = 1 + np.argmax(areas)
        result = ((labels == largest) * 255).astype(np.uint8)

    ratio = (result > 0).sum() / result.size
    print(f"[aggregate] {len(masks_list)} 帧聚合 → 覆盖率 {ratio:.1%}")

    return result


# =====================================================================
#  密度剖面裁剪 (区分道路与建筑)
# =====================================================================

def find_road_yband_by_density(filtered_lines, frame_h,
                                bin_height=20,
                                peak_ratio=0.15,
                                margin_ratio=0.05,
                                merge_gap_ratio=0.03):
    """通过线段密度的 y 轴剖面定位道路的垂直范围。

    y 轴切成若干条 → 统计每条内线段总长度 → 找到所有高密度区域并合并
    近邻区域（支持匝道等与主路在 y 轴上空间分离的道路分量）。

    Parameters
    ----------
    filtered_lines : ndarray (N, 4)
        角度过滤后的线段 [x1,y1,x2,y2]。
    frame_h : int
        帧高度。
    bin_height : int
        y 轴分箱高度 (像素)。
    peak_ratio : float
        密度低于峰值 * peak_ratio 的区域视为非道路。
        默认 0.15（从 0.25 降低，以适应 4K 下更高的密度峰值）。
    margin_ratio : float
        上下额外扩展 (占帧高比例)。
    merge_gap_ratio : float
        允许合并的两个区域之间的最大间隔 (占帧高比例)。
        用于跨越匝道与主路之间的低密度间隔带。

    Returns
    -------
    y_lo, y_hi : int
        道路的上下 y 边界。
    density_profile : ndarray
        每个 bin 的线段总长度 (用于调试)。
    """
    if len(filtered_lines) == 0:
        return 0, frame_h - 1, np.zeros(1)

    n_bins = frame_h // bin_height + 1
    density = np.zeros(n_bins, dtype=np.float64)

    for x1, y1, x2, y2 in filtered_lines:
        seg_len = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        mid_y = (y1 + y2) / 2
        b = int(mid_y / bin_height)
        b = max(0, min(b, n_bins - 1))
        density[b] += seg_len

    # 平滑 (3-bin 窗口)
    kernel = np.ones(3) / 3
    density_smooth = np.convolve(density, kernel, mode='same')

    # 找峰值
    peak_val = density_smooth.max()
    if peak_val <= 0:
        return 0, frame_h - 1, density

    peak_bin = np.argmax(density_smooth)

    # 使用自适应阈值：峰值比例 与 非零 bin 中位数的较小值
    # 防止 4K 下峰值过高导致阈值把匝道排除
    nonzero_vals = density_smooth[density_smooth > 0]
    if len(nonzero_vals) > 0:
        median_val = np.median(nonzero_vals)
        threshold = min(peak_val * peak_ratio, median_val * 2.0)
    else:
        threshold = peak_val * peak_ratio
    threshold = max(threshold, peak_val * 0.05)  # 下限保护

    above = density_smooth >= threshold

    # 找到所有高于阈值的连续区域
    runs = []
    in_run = False
    run_start = 0
    for b in range(n_bins):
        if above[b] and not in_run:
            run_start = b
            in_run = True
        elif not above[b] and in_run:
            runs.append((run_start, b - 1))
            in_run = False
    if in_run:
        runs.append((run_start, n_bins - 1))

    if not runs:
        # 回退：使用 peak_bin 周围的单区域
        runs = [(peak_bin, peak_bin)]

    # 合并间隔 <= merge_gap 的相邻区域
    merge_gap_bins = max(1, int(frame_h * merge_gap_ratio / bin_height))
    merged = [list(runs[0])]
    for run in runs[1:]:
        if run[0] - merged[-1][1] <= merge_gap_bins:
            merged[-1][1] = run[1]  # 合并
        else:
            merged.append(list(run))

    # 最终 y_lo/y_hi 取合并后所有区域的最小/最大值
    lo_bin = min(r[0] for r in merged)
    hi_bin = max(r[1] for r in merged)

    # 转回像素坐标
    y_lo = lo_bin * bin_height
    y_hi = min((hi_bin + 1) * bin_height, frame_h - 1)

    # 加 margin
    margin = int(frame_h * margin_ratio)
    y_lo = max(0, y_lo - margin)
    y_hi = min(frame_h - 1, y_hi + margin)

    road_height = y_hi - y_lo
    print(f"[density] 峰值 bin={peak_bin}, 阈值={threshold:.0f} "
          f"(peak×{peak_ratio}={peak_val*peak_ratio:.0f}), "
          f"检测到 {len(runs)} 个区域, 合并为 {len(merged)} 个, "
          f"道路 y=[{y_lo}, {y_hi}] "
          f"({road_height}px, {road_height/frame_h:.1%} of frame)")

    return y_lo, y_hi, density_smooth


def clip_mask_by_density(mask, filtered_lines, margin_ratio=0.05,
                         peak_ratio=0.15, merge_gap_ratio=0.03):
    """用线段密度剖面裁剪 mask。

    Parameters
    ----------
    mask : ndarray (H, W) uint8
        输入掩膜。
    filtered_lines : ndarray (N, 4)
        过滤后的线段。
    margin_ratio : float
        上下 margin (占帧高比例)。
    peak_ratio : float
        密度阈值比例 (峰值 * peak_ratio)。
    merge_gap_ratio : float
        允许合并的区域间隔 (占帧高比例)。

    Returns
    -------
    result : ndarray (H, W) uint8
        裁剪后的掩膜。
    density_profile : ndarray
        密度剖面 (用于调试)。
    """
    h = mask.shape[0]

    y_lo, y_hi, density_profile = find_road_yband_by_density(
        filtered_lines, h,
        bin_height=20,
        peak_ratio=peak_ratio,
        margin_ratio=margin_ratio,
        merge_gap_ratio=merge_gap_ratio
    )

    # 带状掩膜
    band = np.zeros_like(mask)
    band[y_lo:y_hi + 1, :] = 255

    result = cv2.bitwise_and(mask, band)

    ratio = (result > 0).sum() / mask.size
    print(f"[clip] 裁剪后覆盖率: {ratio:.1%}")

    return result, density_profile, (y_lo, y_hi)


def save_density_profile(profile, y_lo, y_hi, bin_height, frame_h, output_path):
    """画密度剖面图，辅助调参。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[density] matplotlib 不可用, 跳过密度剖面图")
        return

    y_positions = np.arange(len(profile)) * bin_height + bin_height / 2

    fig, ax = plt.subplots(figsize=(4, 8))
    ax.barh(y_positions, profile, height=bin_height * 0.8, color='steelblue')
    ax.axhline(y=y_lo, color='red', linestyle='--', label=f'y_lo={y_lo}')
    ax.axhline(y=y_hi, color='red', linestyle='--', label=f'y_hi={y_hi}')
    ax.set_ylim(frame_h, 0)  # y 轴反转，与图像一致
    ax.set_xlabel('Line density (total length)')
    ax.set_ylabel('y (pixels)')
    ax.legend()
    fig.savefig(str(output_path), dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f"[density] 已保存密度剖面图: {output_path}")


# =====================================================================
#  调试可视化
# =====================================================================

def save_debug_images(output_dir, ortho_img_small, lines_ortho, theta_ortho,
                      histogram, samples_data, save_debug=True):
    """保存调试可视化图像。

    Parameters
    ----------
    output_dir : Path
        输出目录。
    ortho_img_small : ndarray
        降采样后的正射图。
    lines_ortho : ndarray
        正射图 LSD 线段。
    theta_ortho : float
        检测到的道路方向。
    histogram : ndarray
        角度直方图。
    samples_data : list of dict
        每个样本帧的数据 {"idx", "frame", "filtered_lines", "roi_mask"}。
    save_debug : bool
        是否保存调试图像。
    """
    if not save_debug:
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- 正射图 LSD 叠加 ----
    if ortho_img_small is not None and lines_ortho is not None:
        vis = ortho_img_small.copy()
        if len(vis.shape) == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
        for x1, y1, x2, y2 in lines_ortho:
            cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)),
                     (0, 255, 0), 1)
        cv2.imwrite(str(output_dir / "debug_ortho_lsd.png"), vis)
        print(f"[debug] 已保存: debug_ortho_lsd.png")

    # ---- 角度直方图 ----
    if histogram is not None:
        hist_vis = np.zeros((300, 400, 3), dtype=np.uint8)
        hist_vis[:] = (30, 30, 30)
        max_val = max(histogram.max(), 1)
        bar_w = max(400 // 180, 2)
        for i in range(180):
            bar_h = int(histogram[i] / max_val * 250)
            x = i * bar_w
            color = (0, 200, 255) if abs(i - int(theta_ortho)) < 3 else (100, 100, 100)
            cv2.rectangle(hist_vis, (x, 290 - bar_h), (x + bar_w - 1, 290),
                          color, -1)
        # 标注峰值
        cv2.putText(hist_vis, f"peak: {theta_ortho:.1f} deg",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 1)
        cv2.imwrite(str(output_dir / "debug_ortho_histogram.png"), hist_vis)
        print(f"[debug] 已保存: debug_ortho_histogram.png")

    # ---- 样本帧叠加 ----
    for sdata in samples_data:
        idx = sdata["idx"]
        frame = sdata["frame"]
        filtered_lines = sdata["filtered_lines"]
        roi_mask = sdata["roi_mask"]

        # 线段叠加
        vis_lines = frame.copy()
        if filtered_lines is not None and len(filtered_lines) > 0:
            for x1, y1, x2, y2 in filtered_lines:
                cv2.line(vis_lines, (int(x1), int(y1)), (int(x2), int(y2)),
                         (0, 255, 0), 2)
        cv2.imwrite(str(output_dir / f"debug_frame_lsd_{idx:06d}.png"), vis_lines)

        # ROI 掩膜叠加
        vis_mask = frame.copy()
        if roi_mask is not None:
            red_overlay = vis_mask.copy()
            red_overlay[roi_mask == 0] = [0, 0, 180]  # 非道路区域标红
            vis_mask = cv2.addWeighted(vis_mask, 0.6, red_overlay, 0.4, 0)
        cv2.imwrite(str(output_dir / f"debug_roi_mask_{idx:06d}.png"), vis_mask)

    print(f"[debug] 调试图像已保存到: {output_dir}")


# =====================================================================
#  单视频处理
# =====================================================================

def process_single_video(video_path, stem, ortho_path, theta_ortho,
                         coarse_rotation_deg, config):
    """处理单个视频: 提取帧 → LSD → 过滤 → 掩膜 → 保存。

    Parameters
    ----------
    video_path : str or Path
        视频文件路径。
    stem : str
        视频文件名 (无扩展名)。
    ortho_path : str or Path
        正射图路径。
    theta_ortho : float
        从正射图检测到的道路方向 (度)。
    coarse_rotation_deg : float
        粗旋转角度 (度)。
    config : dict
        phase_roi 配置段。

    Returns
    -------
    result : dict
        处理结果 {"stem", "mask_path", "road_angle", "roi_ratio", "status"}。
    """
    video_path = Path(video_path)
    output_dir = Path(config.get("output_dir", "outputs/vedio")) / stem / "roi_masks"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- 计算视频帧中的道路方向 ----
    theta_video = (theta_ortho - coarse_rotation_deg) % 180
    print(f"\n[process] {stem}: θ_ortho={theta_ortho:.1f}°, "
          f"coarse_rot={coarse_rotation_deg:.1f}°, "
          f"θ_video={theta_video:.1f}°")

    # ---- 参数 ----
    min_length = config.get("min_line_length", 30)
    angle_tol = config.get("angle_tolerance", 15.0)
    keep_cross = config.get("keep_cross_lines", False)
    cross_tol = config.get("cross_angle_tolerance", 10.0)
    line_thickness = config.get("line_draw_thickness", 8)
    dilate_factor = config.get("dilate_radius_factor", 0.10)
    min_coverage = config.get("min_coverage", 0.05)
    max_coverage = config.get("max_coverage", 0.60)
    save_debug = config.get("save_debug_images", True)
    sample_positions = config.get("sample_positions",
                                  [0.1, 0.25, 0.5, 0.75, 0.9])

    # ---- 提取样本帧 ----
    samples = extract_sample_frames(video_path, sample_positions)

    # ---- 交叉验证: 从视频帧直接检测道路方向 ----
    # coarse_rotation_deg 是粗近似值, 可能与实际偏差较大
    # 用中间帧的 LSD 直方图做交叉验证
    mid_frame_idx = len(samples) // 2
    mid_gray = cv2.cvtColor(samples[mid_frame_idx][1], cv2.COLOR_BGR2GRAY)
    theta_from_video, video_conf = detect_road_direction_video(mid_gray)

    if theta_from_video is not None and video_conf > 3.0:
        angle_diff = abs(theta_from_video - theta_video)
        angle_diff = min(angle_diff, 180 - angle_diff)
        if angle_diff > 20:
            print(f"[process] {stem}: 正射图角度 θ_video={theta_video:.1f}° "
                  f"与视频帧检测 θ_frame={theta_from_video:.1f}° 偏差 {angle_diff:.1f}°, "
                  f"采用视频帧角度")
            theta_video = theta_from_video
        else:
            print(f"[process] {stem}: 正射图角度 θ_video={theta_video:.1f}° "
                  f"与视频帧 θ_frame={theta_from_video:.1f}° 一致 (偏差 {angle_diff:.1f}°)")
    elif theta_from_video is not None:
        print(f"[process] {stem}: 视频帧角度检测置信度低 ({video_conf:.1f}), "
              f"使用正射图角度 θ_video={theta_video:.1f}°")

    # ---- 每帧 LSD + 过滤 + 掩膜 ----
    per_frame_masks = []
    samples_data = []

    for frame_idx, frame_bgr in samples:
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # LSD
        lines = detect_lines_lsd(gray)
        if lines is None:
            lines = np.zeros((0, 4), dtype=np.float32)
        print(f"  帧 #{frame_idx}: LSD 检测 {len(lines)} 条线段")

        # 三重过滤
        filtered = filter_road_lines(lines, theta_video, min_length,
                                     angle_tol, keep_cross, cross_tol)

        # 生成掩膜
        if len(filtered) > 0:
            mask = generate_roi_mask(filtered, (h, w),
                                     line_thickness, dilate_factor)
        else:
            print(f"  帧 #{frame_idx}: 过滤后无线段, 使用全图")
            mask = np.full((h, w), 255, dtype=np.uint8)

        # 校验
        mask, status = validate_and_fix_roi_mask(
            mask, frame_bgr, theta_video, gray, (h, w),
            min_coverage, max_coverage,
            line_thickness, dilate_factor, angle_tol, min_length)

        per_frame_masks.append(mask)
        samples_data.append({
            "idx": frame_idx,
            "frame": frame_bgr,
            "filtered_lines": filtered,
            "roi_mask": mask,
        })
        print(f"  帧 #{frame_idx}: {status}, "
              f"覆盖 {(mask>0).sum()/mask.size:.1%}")

    # ---- 多帧聚合 ----
    if len(per_frame_masks) == 1:
        final_mask = per_frame_masks[0]
    else:
        final_mask = aggregate_masks_from_samples(per_frame_masks)

    roi_ratio = (final_mask > 0).sum() / final_mask.size

    # ---- 密度剖面裁剪: 用线段密度 y 轴剖面区分道路与建筑 ----
    all_filtered_lines = [s["filtered_lines"] for s in samples_data
                          if len(s["filtered_lines"]) > 0]
    density_profile = None
    density_yband = None
    if all_filtered_lines:
        all_filtered = np.vstack(all_filtered_lines)
        final_mask, density_profile, density_yband = clip_mask_by_density(
            final_mask, all_filtered, margin_ratio=0.05)
        roi_ratio = (final_mask > 0).sum() / final_mask.size

    # ---- 保存密度剖面调试图 ----
    if save_debug and density_profile is not None and density_yband is not None:
        save_density_profile(
            density_profile,
            density_yband[0], density_yband[1],
            bin_height=20,
            frame_h=final_mask.shape[0],
            output_path=output_dir / "debug_density_profile.png")

    # ---- 去除小连通域: 只保留第一大连通域 ----
    n_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(
        final_mask, connectivity=8)
    if n_labels > 2:
        areas = stats_cc[1:, cv2.CC_STAT_AREA]
        largest = 1 + np.argmax(areas)
        removed = n_labels - 2  # 减去背景 + 最大连通域
        print(f"[cleanup] 去除 {removed} 个小连通域, 保留最大连通域 "
              f"({areas.max():.0f} px)")
        final_mask = ((labels == largest) * 255).astype(np.uint8)

    # ---- 形态学平滑: 开运算去边缘毛刺 ----
    r = int(min(final_mask.shape) * 0.01)  # 短边的 1%
    if r >= 1:
        smooth_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, smooth_k)

    # ---- 最后一步: 填充所有内部孔洞 (开运算可能产生新孔洞, 所以放最后) ----
    inv = (final_mask == 0).astype(np.uint8)
    n_bg, bg_labels, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    h, w = inv.shape
    border_set = set()
    border_set.update(bg_labels[0, :].tolist())
    border_set.update(bg_labels[-1, :].tolist())
    border_set.update(bg_labels[:, 0].tolist())
    border_set.update(bg_labels[:, -1].tolist())
    border_set.discard(0)  # 0 是反转后的背景(即前景), 不处理

    n_holes = 0
    for i in range(1, n_bg):
        if i not in border_set:
            # 这是一个内部孔洞, 填充为白色
            final_mask[bg_labels == i] = 255
            n_holes += 1
    if n_holes > 0:
        print(f"[cleanup] 填充 {n_holes} 个内部孔洞")

    roi_ratio = (final_mask > 0).sum() / final_mask.size

    # ---- 加 2px 黑色边框, 使边缘白色碎片变成独立小连通域 ----
    final_mask[:2, :] = 0
    final_mask[-2:, :] = 0
    final_mask[:, :2] = 0
    final_mask[:, -2:] = 0

    # ---- 再做一次: 只保留最大连通域 + 填孔 ----
    n_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(
        final_mask, connectivity=8)
    if n_labels > 1:
        areas = stats_cc[1:, cv2.CC_STAT_AREA]
        largest = 1 + np.argmax(areas)
        print(f"[final] 白色连通域共 {n_labels - 1} 个, "
              f"最大 {areas.max():.0f} px, "
              f"去除 {n_labels - 2} 个边缘碎片")
        final_mask = ((labels == largest) * 255).astype(np.uint8)

    # 填充内部孔洞
    inv = (final_mask == 0).astype(np.uint8)
    n_bg, bg_labels, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    h, w = inv.shape
    border_set = set()
    border_set.update(bg_labels[0, :].tolist())
    border_set.update(bg_labels[-1, :].tolist())
    border_set.update(bg_labels[:, 0].tolist())
    border_set.update(bg_labels[:, -1].tolist())
    border_set.discard(0)
    n_holes = 0
    for i in range(1, n_bg):
        if i not in border_set:
            final_mask[bg_labels == i] = 255
            n_holes += 1
    if n_holes > 0:
        print(f"[final] 填充 {n_holes} 个内部孔洞")

    roi_ratio = (final_mask > 0).sum() / final_mask.size

    # ---- 保存 ----
    mask_path = output_dir / "roi_mask.npy"
    np.save(str(mask_path), final_mask)
    cv2.imwrite(str(output_dir / "roi_mask.png"), final_mask)

    # 保存角度信息
    angle_info = {
        "theta_ortho": round(float(theta_ortho), 2),
        "theta_video": round(float(theta_video), 2),
        "coarse_rotation_deg": round(float(coarse_rotation_deg), 2),
    }
    with open(output_dir / "road_angle.json", "w", encoding="utf-8") as f:
        json.dump(angle_info, f, indent=2, ensure_ascii=False)

    # ---- 调试图像 ----
    save_debug_images(output_dir, None, None, theta_video, None,
                      samples_data, save_debug)

    print(f"\n[process] {stem} 完成:")
    print(f"  掩膜: {mask_path}")
    print(f"  覆盖率: {roi_ratio:.1%}")
    print(f"  角度: θ_video={theta_video:.1f}°")

    return {
        "stem": stem,
        "mask_path": str(mask_path),
        "road_angle": angle_info,
        "roi_ratio": roi_ratio,
        "status": "done",
    }


# =====================================================================
#  CLI 入口
# =====================================================================

def load_config(config_path):
    """加载 YAML 配置文件。

    Parameters
    ----------
    config_path : str or Path

    Returns
    -------
    config : dict
    """
    import yaml
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Phase -1: 道路 ROI 掩膜生成 (phase0 之前运行)"
    )
    parser.add_argument(
        "--config", type=str, default="configs/video_pipeline.yaml",
        help="管线配置文件路径"
    )
    parser.add_argument(
        "--video", type=str, default=None,
        help="单个视频路径 (覆盖配置文件)"
    )
    parser.add_argument(
        "--ortho", type=str, default=None,
        help="正射图路径 (覆盖配置文件)"
    )
    parser.add_argument(
        "--coarse-rotation", type=float, default=None,
        help="粗旋转角度 (度, 覆盖配置文件)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="输出目录 (覆盖配置文件)"
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help="并行处理视频数 (默认: CPU 核心数)"
    )
    args = parser.parse_args()

    # ---- 加载配置 ----
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"[error] 配置文件不存在: {config_path}")
        sys.exit(1)

    cfg = load_config(config_path)

    # ---- 提取参数 ----
    ortho_path = args.ortho or cfg.get("data", {}).get("ortho_path",
                                                        "data/orthomosaic_utm.tif")
    coarse_rotation_deg = args.coarse_rotation
    if coarse_rotation_deg is None:
        coarse_rotation_deg = (cfg.get("phase1", {}).get("level1", {})
                               .get("coarse_rotation_deg", 0.0))

    roi_cfg = cfg.get("phase_roi", {})
    if args.output_dir:
        roi_cfg["output_dir"] = args.output_dir
    elif "output_dir" not in roi_cfg:
        global_out = cfg.get("data", {}).get("output_dir", "outputs/vedio")
        roi_cfg["output_dir"] = global_out

    downsample_factor = roi_cfg.get("ortho_downsample_factor", 4)

    # ---- Step 1: 从正射图检测道路方向 ----
    print(f"\n{'=' * 60}")
    print(f"Step 1: 从正射图检测道路方向")
    print(f"{'=' * 60}")

    theta_ortho = detect_road_direction_ortho(ortho_path, downsample_factor)

    # ---- 确定要处理的视频列表 ----
    print(f"\n{'=' * 60}")
    print(f"Step 2-6: 视频帧 ROI 掩膜生成")
    print(f"{'=' * 60}")

    if args.video:
        # 单视频模式
        video_path = Path(args.video)
        stem = video_path.stem
        result = process_single_video(
            video_path, stem, ortho_path, theta_ortho,
            coarse_rotation_deg, roi_cfg)
        results = [result]
    else:
        # 配置文件模式: 单视频 或 批量扫描
        data_cfg = cfg.get("data", {})
        single_video = data_cfg.get("video_path", "")
        video_dir = data_cfg.get("video_dir", "")

        if single_video and Path(single_video).exists():
            video_path = Path(single_video)
            stem = video_path.stem
            result = process_single_video(
                video_path, stem, ortho_path, theta_ortho,
                coarse_rotation_deg, roi_cfg)
            results = [result]
        elif video_dir and Path(video_dir).exists():
            # 批量扫描
            video_list = scan_video_dir(video_dir)
            if not video_list:
                print(f"[error] 目录中未找到 MP4+SRT 对: {video_dir}")
                sys.exit(1)

            workers = args.workers or os.cpu_count() or 1
            print(f"[main] 找到 {len(video_list)} 个视频, 并行 workers={workers}")
            results = []
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {}
                for i, vinfo in enumerate(video_list):
                    stem = vinfo["stem"]
                    future = executor.submit(
                        process_single_video,
                        vinfo["video"], stem, ortho_path, theta_ortho,
                        coarse_rotation_deg, roi_cfg,
                    )
                    futures[future] = (i, stem)

                for future in as_completed(futures):
                    i, stem = futures[future]
                    try:
                        result = future.result()
                        results.append(result)
                        print(f"[done] ({i+1}/{len(video_list)}) "
                              f"{stem} ROI={result['roi_ratio']:.1%}")
                    except Exception as e:
                        print(f"[error] ({i+1}/{len(video_list)}) "
                              f"{stem} 失败: {e}")
        else:
            print("[error] 未指定视频路径, 请使用 --video 或在配置文件中设置 data.video_path/data.video_dir")
            sys.exit(1)

    # ---- 汇总 ----
    print(f"\n{'=' * 60}")
    print(f"完成: {len(results)} 个视频已处理")
    for r in results:
        print(f"  {r['stem']}: ROI {r['roi_ratio']:.1%}, "
              f"θ_video={r['road_angle']['theta_video']:.1f}°")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

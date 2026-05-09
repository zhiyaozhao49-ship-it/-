# -*- coding: utf-8 -*-
"""
phase2_eval_ncc.py
==================
Phase 2 NCC 逐帧匹配精度评价模块。

在正射图裁剪区块 (ortho_crop) 上自动选取高纹理 patch，
对每帧 warp 到 ortho_crop 空间后计算 NCC，得到亚像素级偏移量。

使用:
  python phase2_eval_ncc.py --video-name DJI_0980 --sample-step 30 --save-debug
"""

import argparse
import json
import os

import cv2
import numpy as np
import yaml
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed


# ---------------------------------------------------------------------------
# 1. Patch 自动选取
# ---------------------------------------------------------------------------

def select_patches(ortho_crop, grid=(5, 5), patch_size=64, min_std=15.0,
                   margin=10):
    """在 ortho_crop 上按网格自动选取高纹理 patch。

    Parameters
    ----------
    ortho_crop : ndarray (H, W, 3) or (H, W)
        正射图裁剪区块。
    grid : tuple (rows, cols)
        采样网格。
    patch_size : int
        patch 边长（像素）。
    min_std : float
        patch 灰度标准差下限，低于此值视为纹理不足而丢弃。
    margin : int
        距图像边缘的最小距离。

    Returns
    -------
    list of dict
        每个 dict: {patch_img, center_x, center_y, std}
    """
    if ortho_crop.ndim == 3:
        gray = cv2.cvtColor(ortho_crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = ortho_crop

    h, w = gray.shape[:2]
    rows, cols = grid
    half = patch_size // 2

    patches = []
    for r in range(rows):
        for c in range(cols):
            cx = int(w * (c + 0.5) / cols)
            cy = int(h * (r + 0.5) / rows)

            x0 = cx - half
            y0 = cy - half
            x1 = cx + half
            y1 = cy + half

            if (x0 < margin or y0 < margin
                    or x1 > w - margin or y1 > h - margin):
                continue

            tile = gray[y0:y1, x0:x1]
            std = float(tile.std())

            if std < min_std:
                continue

            patches.append({
                'patch_img': tile.astype(np.float32),
                'center_x': cx,
                'center_y': cy,
                'std': std,
            })

    print(f"[select_patches] grid={grid}, 候选={rows*cols}, "
          f"选中={len(patches)} (min_std={min_std})")
    return patches


# ---------------------------------------------------------------------------
# 2. NCC 偏移计算（含亚像素精化）
# ---------------------------------------------------------------------------

def compute_ncc_offset(warped_gray, patch_img, expected_x, expected_y,
                       search_radius=10):
    """在 warp 后图像上计算 NCC 偏移量。

    Parameters
    ----------
    warped_gray : ndarray (H, W), float32 or uint8
        warp 到 ortho_crop 空间的帧灰度图。
    patch_img : ndarray (ps, ps), float32
        目标 patch（从 ortho_crop 提取）。
    expected_x, expected_y : float
        patch 中心在 warped_gray 中的期望位置。
    search_radius : int
        搜索半径（像素）。

    Returns
    -------
    dict or None
        {offset_x, offset_y, ncc_peak} 亚像素偏移量和 NCC 峰值。
        None 表示搜索区域无效（超出图像或全黑）。
    """
    if warped_gray.dtype != np.float32:
        warped_gray = warped_gray.astype(np.float32)

    ps = patch_img.shape[0]
    half = ps // 2
    sr = search_radius

    # 搜索区域边界
    roi_x0 = int(expected_x) - half - sr
    roi_y0 = int(expected_y) - half - sr
    roi_x1 = int(expected_x) + half + sr
    roi_y1 = int(expected_y) + half + sr

    img_h, img_w = warped_gray.shape[:2]
    if (roi_x0 < 0 or roi_y0 < 0
            or roi_x1 > img_w or roi_y1 > img_h):
        return None

    roi = warped_gray[roi_y0:roi_y1, roi_x0:roi_x1]

    # 检查 ROI 是否有效（非全黑）
    if roi.mean() < 5:
        return None

    # 用 cv2.matchTemplate 计算 NCC 曲面
    # TM_CCOEFF_NORMED 对光照变化鲁棒
    ncc_map = cv2.matchTemplate(
        roi, patch_img, cv2.TM_CCOEFF_NORMED
    )
    # ncc_map 尺寸: (2*sr+1, 2*sr+1)

    # 找峰值
    _, max_val, _, max_loc = cv2.minMaxLoc(ncc_map)

    if max_val < 0.3:
        return None

    # 亚像素精化：在峰值周围 3x3 拟合抛物面
    peak_x, peak_y = max_loc  # (col, row) in ncc_map
    sub_x, sub_y = _subpixel_refine(ncc_map, peak_x, peak_y)

    # 偏移量 = (实际位置 - 期望位置)
    # ncc_map 中 (0,0) 对应偏移 (-sr, -sr)
    actual_x = roi_x0 + half + peak_x + sub_x
    actual_y = roi_y0 + half + peak_y + sub_y

    offset_x = actual_x - expected_x
    offset_y = actual_y - expected_y

    return {
        'offset_x': float(offset_x),
        'offset_y': float(offset_y),
        'ncc_peak': float(max_val),
    }


def _subpixel_refine(ncc_map, peak_x, peak_y):
    """在 NCC 峰值周围 3x3 邻域拟合二次曲面，返回亚像素偏移。"""
    h, w = ncc_map.shape

    if (peak_x <= 0 or peak_x >= w - 1
            or peak_y <= 0 or peak_y >= h - 1):
        return 0.0, 0.0

    # x 方向：f(x-1), f(x), f(x+1) 拟合 f = ax^2 + bx + c
    f_xm = ncc_map[peak_y, peak_x - 1]
    f_x0 = ncc_map[peak_y, peak_x]
    f_xp = ncc_map[peak_y, peak_x + 1]

    denom_x = 2.0 * (f_xm - 2.0 * f_x0 + f_xp)
    dx = 0.0
    if abs(denom_x) > 1e-10:
        dx = (f_xm - f_xp) / denom_x
        dx = np.clip(dx, -0.5, 0.5)

    # y 方向
    f_ym = ncc_map[peak_y - 1, peak_x]
    f_y0 = ncc_map[peak_y, peak_x]
    f_yp = ncc_map[peak_y + 1, peak_x]

    denom_y = 2.0 * (f_ym - 2.0 * f_y0 + f_yp)
    dy = 0.0
    if abs(denom_y) > 1e-10:
        dy = (f_ym - f_yp) / denom_y
        dy = np.clip(dy, -0.5, 0.5)

    return dx, dy


# ---------------------------------------------------------------------------
# 3. 单帧评价
# ---------------------------------------------------------------------------

def evaluate_frame(frame_gray, H_frame_to_crop, ortho_crop_gray,
                   patches, search_radius=10):
    """评价单帧的 NCC 对齐精度。

    Parameters
    ----------
    frame_gray : ndarray (H, W)
        帧灰度图。
    H_frame_to_crop : ndarray (3, 3)
        帧像素 → ortho_crop 像素的单应矩阵。
    ortho_crop_gray : ndarray
        ortho_crop 灰度图（用于确定 warp 目标尺寸）。
    patches : list of dict
        select_patches 的输出。
    search_radius : int
        NCC 搜索半径。

    Returns
    -------
    dict
        {mean_offset, median_offset, max_offset, n_valid, total,
         patch_offsets: [{offset_x, offset_y, ncc_peak}, ...]}
    """
    crop_h, crop_w = ortho_crop_gray.shape[:2]

    # warp 帧到 ortho_crop 空间
    warped = cv2.warpPerspective(
        frame_gray, H_frame_to_crop, (crop_w, crop_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    patch_offsets = []
    for p in patches:
        result = compute_ncc_offset(
            warped, p['patch_img'],
            p['center_x'], p['center_y'],
            search_radius=search_radius,
        )
        if result is not None:
            patch_offsets.append(result)

    offsets = np.array(
        [[o['offset_x'], o['offset_y']] for o in patch_offsets]
    ) if patch_offsets else np.empty((0, 2))

    if len(offsets) == 0:
        return {
            'mean_offset': float('nan'),
            'median_offset': float('nan'),
            'max_offset': float('nan'),
            'n_valid': 0,
            'total': len(patches),
            'patch_offsets': patch_offsets,
        }

    distances = np.linalg.norm(offsets, axis=1)

    return {
        'mean_offset': float(distances.mean()),
        'median_offset': float(np.median(distances)),
        'max_offset': float(distances.max()),
        'n_valid': len(offsets),
        'total': len(patches),
        'patch_offsets': patch_offsets,
    }


# ---------------------------------------------------------------------------
# 4. 多进程 Worker
# ---------------------------------------------------------------------------

# Worker 全局变量（子进程初始化时赋值，避免重复传参）
_pool_ortho_crop_gray = None
_pool_patches = None
_pool_search_radius = 10
_pool_crop_h = 0
_pool_crop_w = 0


def _init_pool_worker(ortho_crop_gray, patches, search_radius):
    """初始化子进程：缓存 ortho_crop 灰度和 patch 数据。"""
    global _pool_ortho_crop_gray, _pool_patches, _pool_search_radius
    global _pool_crop_h, _pool_crop_w
    _pool_ortho_crop_gray = ortho_crop_gray
    _pool_patches = patches
    _pool_search_radius = search_radius
    _pool_crop_h, _pool_crop_w = ortho_crop_gray.shape[:2]


def _eval_frame_worker(frame_path, frame_idx, H_frame_to_crop, quality):
    """Worker：读取帧 → warp → NCC 逐 patch → 返回评价结果。"""
    frame_gray = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
    if frame_gray is None:
        return {
            'frame_idx': frame_idx,
            'mean_offset': float('nan'),
            'median_offset': float('nan'),
            'max_offset': float('nan'),
            'n_valid': 0,
            'total': len(_pool_patches),
            'quality': quality,
        }

    warped = cv2.warpPerspective(
        frame_gray, H_frame_to_crop, (_pool_crop_w, _pool_crop_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    patch_offsets = []
    for p in _pool_patches:
        res = compute_ncc_offset(
            warped, p['patch_img'],
            p['center_x'], p['center_y'],
            search_radius=_pool_search_radius,
        )
        if res is not None:
            patch_offsets.append(res)

    if not patch_offsets:
        return {
            'frame_idx': frame_idx,
            'mean_offset': float('nan'),
            'median_offset': float('nan'),
            'max_offset': float('nan'),
            'n_valid': 0,
            'total': len(_pool_patches),
            'quality': quality,
        }

    offsets = np.array([[o['offset_x'], o['offset_y']] for o in patch_offsets])
    distances = np.linalg.norm(offsets, axis=1)
    mean_dx = float(offsets[:, 0].mean())
    mean_dy = float(offsets[:, 1].mean())

    return {
        'frame_idx': frame_idx,
        'mean_offset': float(distances.mean()),
        'median_offset': float(np.median(distances)),
        'max_offset': float(distances.max()),
        'mean_dx': mean_dx,
        'mean_dy': mean_dy,
        'n_valid': len(offsets),
        'total': len(_pool_patches),
        'quality': quality,
    }


# ---------------------------------------------------------------------------
# 5. 系统性偏移检测与补偿
# ---------------------------------------------------------------------------

def detect_systematic_bias(frame_results, threshold=2.0):
    """从帧评价结果中检测系统性偏移。

    如果所有帧的偏移方向高度一致（标准差小）且均值超过阈值，
    则判定为系统性偏移（来自 H_ref_to_ortho），而非随机误差。

    Parameters
    ----------
    frame_results : list of dict
        evaluate_all_frames 返回的 frames 列表。
    threshold : float
        判定为系统性偏移的最小均值偏移量（像素，ortho_crop 坐标系）。

    Returns
    -------
    dict
        {detected, bias_dx, bias_dy, bias_magnitude, bias_std,
         n_frames_used, threshold}
    """
    valid = [(f['mean_dx'], f['mean_dy'])
             for f in frame_results
             if f.get('mean_dx') is not None and not np.isnan(f.get('mean_dx', float('nan')))]
    if len(valid) < 10:
        return {
            'detected': False, 'bias_dx': 0.0, 'bias_dy': 0.0,
            'bias_magnitude': 0.0, 'bias_std': 0.0,
            'n_frames_used': len(valid), 'threshold': threshold,
            'reason': 'insufficient_frames',
        }

    arr = np.array(valid)
    mean_dx = float(arr[:, 0].mean())
    mean_dy = float(arr[:, 1].mean())
    std_dx = float(arr[:, 0].std())
    std_dy = float(arr[:, 1].std())
    magnitude = float(np.sqrt(mean_dx**2 + mean_dy**2))
    std_combined = float(np.sqrt(std_dx**2 + std_dy**2))

    # 判定条件：均值偏移 > 阈值 且 方向一致性高（std < 均值的 50%）
    detected = (magnitude > threshold) and (std_combined < magnitude * 0.5)

    reason = None
    if not detected:
        if magnitude <= threshold:
            reason = f'magnitude {magnitude:.2f} <= threshold {threshold}'
        else:
            reason = f'high variance: std={std_combined:.2f} > {magnitude:.2f}*0.5'

    status = 'DETECTED' if detected else 'not detected'
    print(f"[bias] 系统性偏移 {status}")
    print(f"  均值偏移: ({mean_dx:.2f}, {mean_dy:.2f}) px, "
          f"magnitude={magnitude:.2f} px")
    print(f"  方差:     std_dx={std_dx:.2f}, std_dy={std_dy:.2f}")
    if reason:
        print(f"  原因: {reason}")

    return {
        'detected': detected,
        'bias_dx': mean_dx,
        'bias_dy': mean_dy,
        'bias_magnitude': magnitude,
        'bias_std': std_combined,
        'n_frames_used': len(valid),
        'threshold': threshold,
        'reason': reason,
    }


def compensate_and_reevaluate(frames_dir, transforms, ortho_crop,
                              crop_offset, crop_scale, bias_result,
                              sample_step=1, patch_size=64, grid=(5, 5),
                              min_std=15.0, search_radius=10,
                              quality_flags=None):
    """用检测到的系统性偏移补偿 transforms，然后重新评价。

    补偿原理:
      NCC 测量到的偏移 (bias_dx, bias_dy) 在 ortho_crop 坐标系下。
      要在 H_frame_to_ortho（全图正射坐标系）上补偿:
        T_correction = [[1, 0, -bias_dx/crop_scale],
                        [0, 1, -bias_dy/crop_scale],
                        [0, 0, 1]]
        H_corrected = T_correction @ H_original

    Parameters
    ----------
    frames_dir : str or Path
    transforms : ndarray (N, 3, 3)
    ortho_crop : ndarray
    crop_offset, crop_scale : 裁剪参数
    bias_result : dict
        detect_systematic_bias 的返回值。

    Returns
    -------
    dict
        {transforms_corrected, frame_results_after, summary_after}
    """
    bias_dx = bias_result['bias_dx']
    bias_dy = bias_result['bias_dy']
    s = float(crop_scale)

    # 在全图正射坐标系下的补偿平移
    T_correction = np.array([
        [1.0, 0.0, -bias_dx / s],
        [0.0, 1.0, -bias_dy / s],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # 对所有帧补偿
    transforms_corrected = np.array([
        T_correction @ transforms[i] for i in range(transforms.shape[0])
    ], dtype=np.float64)

    print(f"\n[compensate] 补偿平移: crop_space=({-bias_dx:.2f}, {-bias_dy:.2f}), "
          f"full_ortho_space=({-bias_dx/s:.2f}, {-bias_dy/s:.2f})")

    # 重新评价
    result = evaluate_all_frames(
        frames_dir=frames_dir,
        transforms=transforms_corrected,
        ortho_crop=ortho_crop,
        crop_offset=crop_offset,
        crop_scale=crop_scale,
        sample_step=sample_step,
        patch_size=patch_size,
        grid=grid,
        min_std=min_std,
        search_radius=search_radius,
        quality_flags=quality_flags,
    )

    return {
        'transforms_corrected': transforms_corrected,
        'T_correction': T_correction,
        'frame_results_after': result['frames'],
        'summary_after': result['summary'],
        'patches_after': result.get('patches', []),
    }


# ---------------------------------------------------------------------------
# 6. 批量评价
# ---------------------------------------------------------------------------

def evaluate_all_frames(frames_dir, transforms, ortho_crop,
                        crop_offset, crop_scale, sample_step=1,
                        patch_size=64, grid=(5, 5), min_std=15.0,
                        search_radius=10, quality_flags=None):
    """批量评价所有帧的 NCC 对齐精度。

    Parameters
    ----------
    frames_dir : str or Path
        帧序列目录。
    transforms : ndarray (N, 3, 3)
        H_frame_to_ortho 数组。
    ortho_crop : ndarray
        正射图裁剪区块。
    crop_offset : tuple (dx, dy)
        裁剪区域在原始正射图中的偏移。
    crop_scale : float
        降采样缩放因子。
    sample_step : int
        帧抽样步长（1=全部评价）。
    quality_flags : list of str or None
        Phase 2 产出的每帧质量标志。

    Returns
    -------
    dict
        {patches_info, frames, summary}
    """
    frames_dir = Path(frames_dir)
    frame_files = sorted(frames_dir.glob('*.png'))
    if not frame_files:
        frame_files = sorted(frames_dir.glob('*.jpg'))
    if not frame_files:
        raise FileNotFoundError(
            f"[eval_ncc] 目录 {frames_dir} 中未找到帧"
        )

    n_frames = len(frame_files)
    print(f"[eval_ncc] 共 {n_frames} 帧，抽样步长 {sample_step}")

    # ortho_crop 灰度
    if ortho_crop.ndim == 3:
        ortho_crop_gray = cv2.cvtColor(ortho_crop, cv2.COLOR_BGR2GRAY)
    else:
        ortho_crop_gray = ortho_crop

    # 选取 patch
    patches = select_patches(
        ortho_crop, grid=grid, patch_size=patch_size, min_std=min_std
    )
    if not patches:
        print("[eval_ncc] 错误：未选中任何 patch，尝试降低 min_std")
        return {'patches_info': [], 'frames': [], 'summary': {}}

    # 构建坐标映射 T_full_to_crop
    dx, dy = crop_offset
    s = float(crop_scale)
    T_full_to_crop = np.array([
        [s, 0.0, -dx * s],
        [0.0, s, -dy * s],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    patches_info = [
        {'center': [p['center_x'], p['center_y']], 'std': p['std']}
        for p in patches
    ]

    # 逐帧评价（并行）
    frame_results = []
    eval_indices = list(range(0, n_frames, sample_step))
    # 截断到 transforms 长度
    eval_indices = [i for i in eval_indices if i < transforms.shape[0]]
    total_eval = len(eval_indices)

    n_workers = min(os.cpu_count() or 4, total_eval)
    n_workers = max(1, min(n_workers, total_eval))

    if n_workers > 1 and total_eval > 1:
        print(f"[eval_ncc] 并行模式: {n_workers} 进程, {total_eval} 帧")

        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_pool_worker,
            initargs=(ortho_crop_gray, patches, search_radius),
        ) as executor:
            futures = {}
            for i in eval_indices:
                H_frame_to_crop = T_full_to_crop @ transforms[i]
                quality = quality_flags[i] if quality_flags else 'unknown'
                fut = executor.submit(
                    _eval_frame_worker,
                    str(frame_files[i]), i, H_frame_to_crop, quality,
                )
                futures[fut] = i

            done_count = 0
            for fut in as_completed(futures):
                frame_results.append(fut.result())
                done_count += 1
                if done_count % max(1, total_eval // 20) == 0:
                    print(f"[eval_ncc] {done_count}/{total_eval} "
                          f"({done_count * 100.0 / total_eval:.1f}%)")

        # 按帧序排列
        frame_results.sort(key=lambda f: f['frame_idx'])
    else:
        print(f"[eval_ncc] 串行模式: {total_eval} 帧")
        for count, i in enumerate(eval_indices):
            H_frame_to_crop = T_full_to_crop @ transforms[i]
            quality = quality_flags[i] if quality_flags else 'unknown'

            frame_gray = cv2.imread(
                str(frame_files[i]), cv2.IMREAD_GRAYSCALE
            )
            if frame_gray is None:
                frame_results.append({
                    'frame_idx': i,
                    'mean_offset': float('nan'),
                    'median_offset': float('nan'),
                    'max_offset': float('nan'),
                    'n_valid': 0,
                    'total': len(patches),
                    'quality': quality,
                })
                continue

            result = _eval_frame_worker(
                str(frame_files[i]), i, H_frame_to_crop, quality,
            )
            frame_results.append(result)

            if (count + 1) % max(1, total_eval // 20) == 0:
                print(f"[eval_ncc] {count + 1}/{total_eval} "
                      f"({(count + 1) * 100.0 / total_eval:.1f}%)")

    # 汇总统计
    valid_means = [f['mean_offset'] for f in frame_results
                   if not np.isnan(f['mean_offset'])]

    summary = {}
    if valid_means:
        arr = np.array(valid_means)
        summary = {
            'total_frames_evaluated': len(frame_results),
            'overall_mean': float(arr.mean()),
            'overall_median': float(np.median(arr)),
            'overall_std': float(arr.std()),
            'overall_p95': float(np.percentile(arr, 95)),
            'overall_max': float(arr.max()),
            'frames_below_2px': int((arr < 2.0).sum()),
            'frames_below_5px': int((arr < 5.0).sum()),
            'frames_above_5px': int((arr >= 5.0).sum()),
        }

    print(f"[eval_ncc] 完成: {len(frame_results)} 帧已评价")
    if valid_means:
        print(f"  全局均值: {summary['overall_mean']:.2f} px, "
              f"中位数: {summary['overall_median']:.2f} px, "
              f"P95: {summary['overall_p95']:.2f} px")
        print(f"  < 2px: {summary['frames_below_2px']}/{len(frame_results)}, "
              f"< 5px: {summary['frames_below_5px']}/{len(frame_results)}, "
              f">= 5px: {summary['frames_above_5px']}/{len(frame_results)}")

    return {
        'patches': patches,
        'patches_info': patches_info,
        'frames': frame_results,
        'summary': summary,
    }


# ---------------------------------------------------------------------------
# 5. 报告保存
# ---------------------------------------------------------------------------

def save_report(results, output_path):
    """保存 NCC 评价报告为 JSON。

    Parameters
    ----------
    results : dict
        evaluate_all_frames 的返回值。
    output_path : str or Path
        输出文件路径。
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 将 nan 转为 None 以便 JSON 序列化
    def sanitize(obj):
        if isinstance(obj, float) and np.isnan(obj):
            return None
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        return obj

    with open(str(output_path), 'w', encoding='utf-8') as f:
        json.dump(sanitize(results), f, ensure_ascii=False, indent=2)
    print(f"[save] NCC 报告已保存: {output_path}")


# ---------------------------------------------------------------------------
# 6. Debug 可视化
# ---------------------------------------------------------------------------

def save_debug_image(ortho_crop, patches, frame_results, output_path,
                     sample_step=1):
    """在 ortho_crop 上标注 patch 位置 + 生成偏移时间线图。

    Parameters
    ----------
    ortho_crop : ndarray
        正射图裁剪区块。
    patches : list of dict
        select_patches 的输出。
    frame_results : list of dict
        每帧评价结果。
    output_path : str or Path
        输出图像路径（用于推导配套文件名）。
    sample_step : int
        帧抽样步长。
    """
    output_path = Path(output_path)

    # ---- 图 1: ortho_crop + patch 位置标注 ----
    vis = ortho_crop.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    half = 32  # patch_size // 2
    for i, p in enumerate(patches):
        cx, cy = p['center_x'], p['center_y']
        color = (0, 255, 0)
        cv2.circle(vis, (cx, cy), 4, color, -1)
        cv2.rectangle(vis, (cx - half, cy - half), (cx + half, cy + half),
                       color, 1)
        cv2.putText(vis, str(i), (cx + 5, cy - 5),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    patch_vis_path = output_path.with_name('ncc_eval_patches.png')
    patch_vis_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(patch_vis_path), vis)
    print(f"[save] patch 位置图已保存: {patch_vis_path}")

    # ---- 图 2: 偏移时间线 ----
    valid = [(f['frame_idx'], f['mean_offset'])
             for f in frame_results
             if f.get('mean_offset') is not None and not np.isnan(f.get('mean_offset', float('nan')))]
    if not valid:
        return

    indices = [v[0] for v in valid]
    offsets = [v[1] for v in valid]

    # 画布尺寸
    plot_w = max(800, len(valid) * 3)
    plot_h = 300
    margin_l, margin_b, margin_t = 60, 40, 30
    chart_w = plot_w - margin_l - 20
    chart_h = plot_h - margin_b - margin_t

    canvas = np.ones((plot_h, plot_w, 3), dtype=np.uint8) * 255

    # 坐标轴
    cv2.line(canvas, (margin_l, margin_t), (margin_l, plot_h - margin_b),
             (0, 0, 0), 1)
    cv2.line(canvas, (margin_l, plot_h - margin_b),
             (plot_w - 20, plot_h - margin_b), (0, 0, 0), 1)

    # 数据范围
    max_offset = max(offsets) if offsets else 1.0
    y_max = max(max_offset * 1.2, 2.0)

    def to_px(idx, val):
        n = len(valid)
        x = margin_l + int((idx - indices[0]) / max(indices[-1] - indices[0], 1) * chart_w) if n > 1 else margin_l + chart_w // 2
        y = int(plot_h - margin_b - (val / y_max) * chart_h)
        return (x, max(margin_t, min(plot_h - margin_b, y)))

    # 画阈值线
    for thresh, color in [(2.0, (0, 200, 0)), (5.0, (0, 165, 255))]:
        _, ty = to_px(indices[0], thresh)
        cv2.line(canvas, (margin_l, ty), (plot_w - 20, ty), color, 1)
        cv2.putText(canvas, f'{thresh:.0f}px', (5, ty + 4),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # 画数据
    for i in range(len(valid)):
        px, py = to_px(indices[i], offsets[i])
        color = (0, 0, 255) if offsets[i] >= 5.0 else (
            (0, 165, 255) if offsets[i] >= 2.0 else (0, 200, 0))
        cv2.circle(canvas, (px, py), 2, color, -1)

    # 标题
    mean_val = np.mean(offsets)
    cv2.putText(canvas, f'NCC offset per frame (mean={mean_val:.2f}px, step={sample_step})',
                 (margin_l, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    timeline_path = output_path.with_name('ncc_eval_timeline.png')
    cv2.imwrite(str(timeline_path), canvas)
    print(f"[save] 偏移时间线已保存: {timeline_path}")


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Phase 2 NCC 逐帧匹配精度评价',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python phase2_eval_ncc.py --video-name DJI_0980
  python phase2_eval_ncc.py --video-name DJI_0980 --sample-step 30 --save-debug

前置条件:
  1. phase2_stabilize.py 产出:
     - frame_transforms.npy
     - frame_transforms_meta.json
  2. phase1_level1 产出:
     - ortho_crop.png
     - crop_params.npz
        """,
    )
    parser.add_argument(
        '--video-name', type=str, default='DJI_0980',
        help='视频名称（用于推导路径）'
    )
    parser.add_argument(
        '--frames-dir', type=str, default=None,
        help='帧序列目录（默认从配置推导）'
    )
    parser.add_argument(
        '--transforms', type=str, default=None,
        help='frame_transforms.npy 路径'
    )
    parser.add_argument(
        '--ortho-crop', type=str, default=None,
        help='ortho_crop.png 路径'
    )
    parser.add_argument(
        '--crop-params', type=str, default=None,
        help='crop_params.npz 路径'
    )
    parser.add_argument(
        '--sample-step', type=int, default=1,
        help='帧抽样步长（1=全部，10=每10帧取1帧）'
    )
    parser.add_argument(
        '--patch-size', type=int, default=64,
        help='NCC patch 边长（像素）'
    )
    parser.add_argument(
        '--search-radius', type=int, default=10,
        help='NCC 搜索半径（像素）'
    )
    parser.add_argument(
        '--grid', type=str, default='5x5',
        help='patch 采样网格，如 5x5'
    )
    parser.add_argument(
        '--min-std', type=float, default=15.0,
        help='patch 灰度标准差下限'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='输出报告路径'
    )
    parser.add_argument(
        '--save-debug', action='store_true',
        help='保存 debug 可视化'
    )
    parser.add_argument(
        '--compensate', action='store_true',
        help='检测到系统性偏移时自动补偿并保存修正后的 transforms'
    )
    parser.add_argument(
        '--bias-threshold', type=float, default=2.0,
        help='判定系统性偏移的最小均值偏移量（像素，默认 2.0）'
    )

    args = parser.parse_args()

    # ---- 从 YAML 读取配置 ----
    yaml_path = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'
    data_cfg = {}
    if yaml_path.exists():
        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg_yaml = yaml.safe_load(f)
        data_cfg = cfg_yaml.get('data', {})
        print(f"[main] 从 {yaml_path} 读取配置")

    # ---- 推导默认路径 ----
    video_name = args.video_name
    base_dir = Path(data_cfg.get('output_dir', 'outputs/vedio'))

    # frames_dir
    if args.frames_dir is not None:
        frames_dir = Path(args.frames_dir)
    else:
        undistorted_dir = data_cfg.get('undistorted_dir', 'outputs/vedio/undistorted')
        frames_dir = Path(undistorted_dir) / video_name

    # transforms
    if args.transforms is not None:
        transforms_path = Path(args.transforms)
    else:
        transforms_path = base_dir / video_name / 'frame_transforms.npy'

    # ortho_crop
    if args.ortho_crop is not None:
        ortho_crop_path = Path(args.ortho_crop)
    else:
        ortho_crop_path = base_dir / video_name / 'ortho_crop.png'

    # crop_params
    if args.crop_params is not None:
        crop_params_path = Path(args.crop_params)
    else:
        crop_params_path = base_dir / video_name / 'crop_params.npz'

    # output
    if args.output is not None:
        output_path = Path(args.output)
    else:
        output_path = base_dir / video_name / 'ncc_eval_report.json'

    # 解析 grid
    grid_parts = args.grid.lower().split('x')
    grid = (int(grid_parts[1]), int(grid_parts[0]))  # rows x cols

    print(f"[main] 视频名称: {video_name}")
    print(f"[main] 帧目录:   {frames_dir}")
    print(f"[main] 变换矩阵: {transforms_path}")
    print(f"[main] 正射图:   {ortho_crop_path}")
    print(f"[main] 裁剪参数: {crop_params_path}")
    print(f"[main] 输出:     {output_path}")

    # ---- 加载输入 ----
    if not transforms_path.exists():
        print(f"[main] 错误: 变换矩阵不存在: {transforms_path}")
        exit(1)
    transforms = np.load(str(transforms_path))
    print(f"[main] transforms: shape={transforms.shape}")

    if not ortho_crop_path.exists():
        print(f"[main] 错误: ortho_crop 不存在: {ortho_crop_path}")
        exit(1)
    ortho_crop = cv2.imread(str(ortho_crop_path))
    if ortho_crop is None:
        print(f"[main] 错误: 无法读取 ortho_crop: {ortho_crop_path}")
        exit(1)
    print(f"[main] ortho_crop: {ortho_crop.shape[1]}x{ortho_crop.shape[0]}")

    if not crop_params_path.exists():
        print(f"[main] 错误: crop_params 不存在: {crop_params_path}")
        exit(1)
    crop_params = np.load(str(crop_params_path))
    crop_dx = float(crop_params['crop_offset'][0])
    crop_dy = float(crop_params['crop_offset'][1])
    crop_scale = float(crop_params['crop_scale'])
    print(f"[main] crop: dx={crop_dx}, dy={crop_dy}, scale={crop_scale}")

    # 加载 quality flags（可选）
    meta_path = transforms_path.with_name(transforms_path.stem + '_meta.json')
    quality_flags = None
    if meta_path.exists():
        with open(str(meta_path), 'r', encoding='utf-8') as f:
            meta = json.load(f)
        quality_flags = meta.get('quality_flags', None)
        print(f"[main] 已加载 quality_flags: {len(quality_flags)} 条")
    else:
        print(f"[main] 未找到 meta 文件: {meta_path}，跳过 quality flags")

    # ---- Step 1: 初始 NCC 评价 ----
    results = evaluate_all_frames(
        frames_dir=frames_dir,
        transforms=transforms,
        ortho_crop=ortho_crop,
        crop_offset=(crop_dx, crop_dy),
        crop_scale=crop_scale,
        sample_step=args.sample_step,
        patch_size=args.patch_size,
        grid=grid,
        min_std=args.min_std,
        search_radius=args.search_radius,
        quality_flags=quality_flags,
    )

    # ---- Step 2: 系统性偏移检测 ----
    bias_result = detect_systematic_bias(
        results['frames'], threshold=args.bias_threshold
    )

    compensation_result = None
    if bias_result['detected'] and args.compensate:
        print("\n[main] ===== 检测到系统性偏移，开始补偿 =====")
        compensation_result = compensate_and_reevaluate(
            frames_dir=frames_dir,
            transforms=transforms,
            ortho_crop=ortho_crop,
            crop_offset=(crop_dx, crop_dy),
            crop_scale=crop_scale,
            bias_result=bias_result,
            sample_step=args.sample_step,
            patch_size=args.patch_size,
            grid=grid,
            min_std=args.min_std,
            search_radius=args.search_radius,
            quality_flags=quality_flags,
        )

        # 保存修正后的 transforms
        transforms_corrected = compensation_result['transforms_corrected']
        corrected_path = transforms_path.with_name(
            transforms_path.stem + '_corrected.npy'
        )
        np.save(str(corrected_path), transforms_corrected)
        print(f"[main] 修正后的 transforms 已保存: {corrected_path}")

        # 保存修正后的 H_ref_to_ortho（第一帧即参考帧的变换）
        H_ref_to_ortho_path = base_dir / video_name / 'H_ref_to_ortho.npy'
        if H_ref_to_ortho_path.exists():
            H_ref = np.load(str(H_ref_to_ortho_path))
            T_corr = compensation_result['T_correction']
            H_ref_corrected = T_corr @ H_ref
            H_ref_corrected_path = H_ref_to_ortho_path.with_name(
                'H_ref_to_ortho_corrected.npy'
            )
            np.save(str(H_ref_corrected_path), H_ref_corrected)
            print(f"[main] 修正后的 H_ref_to_ortho 已保存: {H_ref_corrected_path}")

        # 打印补偿前后对比
        before = results.get('summary', {})
        after = compensation_result['summary_after']
        print(f"\n[main] ===== 补偿前后对比 =====")
        print(f"  均值偏移:   {before.get('overall_mean', float('nan')):.2f} → "
              f"{after.get('overall_mean', float('nan')):.2f} px")
        print(f"  中位数偏移: {before.get('overall_median', float('nan')):.2f} → "
              f"{after.get('overall_median', float('nan')):.2f} px")
        print(f"  P95:        {before.get('overall_p95', float('nan')):.2f} → "
              f"{after.get('overall_p95', float('nan')):.2f} px")
        print(f"  < 2px:      {before.get('frames_below_2px', 0)}/{before.get('total_frames_evaluated', 0)} → "
              f"{after.get('frames_below_2px', 0)}/{after.get('total_frames_evaluated', 0)}")
        print(f"  < 5px:      {before.get('frames_below_5px', 0)}/{before.get('total_frames_evaluated', 0)} → "
              f"{after.get('frames_below_5px', 0)}/{after.get('total_frames_evaluated', 0)}")
    elif bias_result['detected'] and not args.compensate:
        print(f"\n[main] 检测到系统性偏移 ({bias_result['bias_magnitude']:.2f} px)，"
              f"但未启用 --compensate，跳过补偿")
    else:
        print(f"\n[main] 未检测到系统性偏移，无需补偿")

    # 添加配置信息
    results['config'] = {
        'grid': list(grid),
        'patch_size': args.patch_size,
        'search_radius': args.search_radius,
        'sample_step': args.sample_step,
        'min_std': args.min_std,
    }
    results['bias_detection'] = bias_result
    if compensation_result is not None:
        results['compensation'] = {
            'bias_corrected': True,
            'T_correction': compensation_result['T_correction'].tolist(),
            'summary_after': compensation_result['summary_after'],
        }

    # ---- 保存报告 ----
    report = {k: v for k, v in results.items() if k not in ('patches',)}
    save_report(report, str(output_path))

    # ---- 可选: debug 可视化 ----
    if args.save_debug:
        save_debug_image(
            ortho_crop, results['patches'], results['frames'],
            str(output_path), sample_step=args.sample_step,
        )
        # 补偿后也画一张时间线
        if compensation_result is not None:
            save_debug_image(
                ortho_crop, compensation_result['patches_after'],
                compensation_result['frame_results_after'],
                str(output_path).replace('.json', '_after_compensate.json'),
                sample_step=args.sample_step,
            )

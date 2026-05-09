# -*- coding: utf-8 -*-
"""
Phase 2: AKAZE 逐帧稳定 + 锚帧链

将视频每一帧精确对齐到参考帧坐标系，再通过链式变换映射到正射图坐标系。

策略:
  - 双向锚帧链: 向前向后各每隔 N 帧设锚帧
  - 锚帧间用 LoFTR + MAGSAC++ 链式匹配
  - 普通帧用 AKAZE 匹配最近锚帧
  - 失败帧复用上一帧成功的 H（interpolated）

输出:
  frame_transforms.npy — shape (N_frames, 3, 3)
  每个 H_frame_to_ortho 将该帧像素坐标映射到正射图像素坐标
"""

import argparse
import json
import sys

import cv2
import numpy as np
import yaml
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# 同目录模块导入
_phase_dir = str(Path(__file__).resolve().parent)
if _phase_dir not in sys.path:
    sys.path.insert(0, _phase_dir)

from phase1_level2_match import (
    prepare_loftr_input,
    run_loftr,
    estimate_homography_magsac,
    check_spatial_distribution,
    _get_loftr_model,
)
from preload_utils import preload_frames_raw, decode_frame


def extract_akaze_features(frame_gray, downsample_factor=2):
    """
    从灰度帧中提取 AKAZE 特征点和描述子.

    如果 downsample_factor > 1，先降采样再提取，以提升速度。
    降采样后特征定位精度约 ±1 px（原始坐标系），RANSAC 多点拟合可抵消。

    Parameters
    ----------
    frame_gray : np.ndarray
        灰度图像 (H, W)，uint8
    downsample_factor : int
        降采样因子。2 表示长宽各缩小 2 倍（面积缩小 4 倍）。
        设为 1 则在原始分辨率提取。

    Returns
    -------
    dict
        kp  : list of cv2.KeyPoint  — 特征点（坐标为降采样后坐标系）
        des : np.ndarray             — 描述子 (N, 61) uint8
        scale : float                — 降采样因子（用于后续 H 还原）
    """
    akaze = cv2.AKAZE_create()

    if downsample_factor > 1:
        h, w = frame_gray.shape[:2]
        new_w = w // downsample_factor
        new_h = h // downsample_factor
        img_ds = cv2.resize(frame_gray, (new_w, new_h),
                            interpolation=cv2.INTER_LINEAR)
    else:
        img_ds = frame_gray
        downsample_factor = 1

    kp, des = akaze.detectAndCompute(img_ds, None)

    return {
        'kp': kp if kp is not None else [],
        'des': des if des is not None else np.empty((0, 61), dtype=np.uint8),
        'scale': float(downsample_factor),
    }


def align_frame_to_ref(frame_gray, ref_feats, downsample_factor=2,
                       ransac_thresh=2.0, max_iters=3000, confidence=0.999,
                       min_good_matches=20, min_inlier_ratio=0.4):
    """
    将当前帧对齐到参考帧，返回帧到参考帧的单应矩阵及质量评估.

    流程:
      1. 提取当前帧 AKAZE 特征
      2. BFMatcher (NORM_HAMMING2) + knnMatch (k=2)
      3. Lowe ratio test (阈值 0.75)
      4. cv2.findHomography (RANSAC)
      5. 如使用降采样，将 H 还原到原始分辨率: H_full = S @ H_ds @ S_inv

    Parameters
    ----------
    frame_gray : np.ndarray
        当前帧灰度图 (H, W) uint8
    ref_feats : dict
        参考帧特征（extract_akaze_features 的返回值）
    downsample_factor : int
        当前帧降采样因子
    ransac_thresh : float
        RANSAC 重投影阈值（像素，在降采样坐标系下）
    max_iters : int
        RANSAC 最大迭代次数
    confidence : float
        RANSAC 置信度
    min_good_matches : int
        Lowe ratio test 通过的最少匹配对数
    min_inlier_ratio : float
        最少内点比例

    Returns
    -------
    dict
        H            : np.ndarray (3, 3) 或 None — 帧到参考帧的单应矩阵（原始分辨率坐标系）
        quality      : str — 'good' / 'medium' / 'low' / 'failed'
        inlier_count : int — RANSAC 内点数
        inlier_ratio : float — RANSAC 内点比例
    """
    # 提取当前帧特征
    frame_feats = extract_akaze_features(frame_gray, downsample_factor)

    frame_kp = frame_feats['kp']
    frame_des = frame_feats['des']
    frame_scale = frame_feats['scale']

    ref_kp = ref_feats['kp']
    ref_des = ref_feats['des']
    ref_scale = ref_feats['scale']

    # 检查特征点数量是否足够
    if len(frame_kp) < 10 or len(ref_kp) < 10:
        return {
            'H': None,
            'quality': 'failed',
            'inlier_count': 0,
            'inlier_ratio': 0.0,
        }

    # BFMatcher — AKAZE MLDB 描述子需要用 NORM_HAMMING2
    bf = cv2.BFMatcher(cv2.NORM_HAMMING2, crossCheck=False)
    matches = bf.knnMatch(frame_des, ref_des, k=2)

    # Lowe ratio test (阈值 0.75)
    good = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

    if len(good) < min_good_matches:
        return {
            'H': None,
            'quality': 'failed',
            'inlier_count': 0,
            'inlier_ratio': 0.0,
        }

    # 提取匹配点坐标（降采样坐标系）
    pts_frame = np.float32([frame_kp[m.queryIdx].pt for m in good])
    pts_ref = np.float32([ref_kp[m.trainIdx].pt for m in good])

    # RANSAC 估计 Homography
    H_ds, mask = cv2.findHomography(
        pts_frame, pts_ref,
        cv2.RANSAC,
        ransacReprojThreshold=ransac_thresh,
        maxIters=max_iters,
        confidence=confidence,
    )

    if H_ds is None or mask is None:
        return {
            'H': None,
            'quality': 'failed',
            'inlier_count': 0,
            'inlier_ratio': 0.0,
        }

    inlier_count = int(mask.sum())
    inlier_ratio = inlier_count / len(mask)

    # 将 H 从降采样坐标系还原到原始分辨率
    # H_full = S @ H_ds @ S_inv
    # 其中 S = [[scale, 0, 0], [0, scale, 0], [0, 0, 1]]
    # 但需要考虑 frame_scale 和 ref_scale 可能不同
    s_frame = frame_scale
    s_ref = ref_scale

    S_frame = np.diag([s_frame, s_frame, 1.0])
    S_ref = np.diag([s_ref, s_ref, 1.0])
    S_ref_inv = np.linalg.inv(S_ref)

    H_full = S_ref_inv @ H_ds @ S_frame

    # 质量分级
    if inlier_count > 100 and inlier_ratio > 0.6:
        quality = 'good'
    elif inlier_count > 50 and inlier_ratio > 0.5:
        quality = 'medium'
    elif inlier_count > 20 and inlier_ratio > 0.4:
        quality = 'low'
    else:
        quality = 'failed'
        H_full = None

    return {
        'H': H_full,
        'quality': quality,
        'inlier_count': inlier_count,
        'inlier_ratio': inlier_ratio,
    }


def match_frames_loftr(frame_a_bgr, frame_b_bgr, loftr_config=None):
    """
    用 LoFTR + MAGSAC++ 匹配两帧视频帧，返回 frame_a → frame_b 的单应矩阵.

    两个输入都是同分辨率视频帧，无 GSD 归一化、无裁剪偏移、无旋转搜索。

    Parameters
    ----------
    frame_a_bgr : np.ndarray (H, W, 3), uint8, BGR
        "源"帧（将被变换的帧）
    frame_b_bgr : np.ndarray (H, W, 3), uint8, BGR
        "目标"帧（参考锚帧）
    loftr_config : dict or None
        LoFTR 参数覆盖，支持:
          max_dim, appearance_mode, clahe_clip_limit, clahe_tile_grid_size,
          gaussian_blur_ksize, loftr_confidence_threshold,
          magsac_reproj_threshold, magsac_max_iters, magsac_confidence,
          spatial_grid, min_grid_coverage, min_inlier_count, device

    Returns
    -------
    dict
        H             : np.ndarray (3, 3) 或 None — frame_a → frame_b
        quality       : str — 'good' / 'medium' / 'low' / 'failed'
        inlier_count  : int
        inlier_ratio  : float
        spatial_pass  : bool
    """
    # 默认参数（与 phase1_level2 一致）
    cfg = {
        'max_dim': 1200,
        'appearance_mode': 'clahe',
        'clahe_clip_limit': 3.0,
        'clahe_tile_grid_size': (8, 8),
        'gaussian_blur_ksize': 3,
        'loftr_confidence_threshold': 0.2,
        'magsac_reproj_threshold': 5.0,
        'magsac_max_iters': 10000,
        'magsac_confidence': 0.9999,
        'spatial_grid': (3, 3),
        'min_grid_coverage': 6,
        'min_inlier_count': 30,
        'device': 'cuda',
    }
    if loftr_config is not None:
        cfg.update(loftr_config)

    # ===== 4K 自适应参数（与 phase1_level2_match.py run_level2_gps 一致）=====
    h, w = frame_a_bgr.shape[:2]
    is_4k = max(h, w) > 2500
    if is_4k:
        if cfg.get('max_dim') == 1200:
            cfg['max_dim'] = 1600
        if cfg.get('loftr_confidence_threshold') == 0.2:
            cfg['loftr_confidence_threshold'] = 0.15
        if cfg.get('magsac_reproj_threshold') == 5.0:
            cfg['magsac_reproj_threshold'] = 8.0
        print(f"[anchor_loftr] 4K 自适应: max_dim={cfg['max_dim']}, "
              f"loftr_conf={cfg['loftr_confidence_threshold']}, "
              f"magsac_thresh={cfg['magsac_reproj_threshold']}")

    # 准备 LoFTR 输入
    tensor_a, (sx_a, sy_a), mask_a = prepare_loftr_input(
        frame_a_bgr, max_dim=cfg['max_dim'],
        mode=cfg['appearance_mode'],
        clahe_clip_limit=cfg['clahe_clip_limit'],
        clahe_tile_grid_size=cfg['clahe_tile_grid_size'],
        blur_ksize=cfg['gaussian_blur_ksize'],
    )
    tensor_b, (sx_b, sy_b), mask_b = prepare_loftr_input(
        frame_b_bgr, max_dim=cfg['max_dim'],
        mode=cfg['appearance_mode'],
        clahe_clip_limit=cfg['clahe_clip_limit'],
        clahe_tile_grid_size=cfg['clahe_tile_grid_size'],
        blur_ksize=cfg['gaussian_blur_ksize'],
    )

    # LoFTR 稠密匹配
    pts_a_raw, pts_b_raw, _ = run_loftr(
        tensor_a, tensor_b,
        confidence_threshold=cfg['loftr_confidence_threshold'],
        mask0=mask_a, mask1=mask_b,
        device=cfg['device'],
    )

    if len(pts_a_raw) < 10:
        return {
            'H': None, 'quality': 'failed',
            'inlier_count': 0, 'inlier_ratio': 0.0,
            'spatial_pass': False,
        }

    # 坐标还原到原始分辨率
    pts_a = pts_a_raw * np.array([sx_a, sy_a])
    pts_b = pts_b_raw * np.array([sx_b, sy_b])

    # MAGSAC++ 估计单应矩阵
    result = estimate_homography_magsac(
        pts_a, pts_b,
        reproj_thresh=cfg['magsac_reproj_threshold'],
        max_iters=cfg['magsac_max_iters'],
        confidence=cfg['magsac_confidence'],
    )

    H = result['H']
    mask = result['mask']
    inlier_count = result['inlier_count']
    inlier_ratio = result['inlier_ratio']

    if H is None or mask is None:
        return {
            'H': None, 'quality': 'failed',
            'inlier_count': 0, 'inlier_ratio': 0.0,
            'spatial_pass': False,
        }

    # 空间分布检查
    inlier_pts = pts_a[mask.ravel().astype(bool)]
    h, w = frame_a_bgr.shape[:2]
    spatial_result = check_spatial_distribution(
        inlier_pts, image_size=(w, h),
        grid=cfg['spatial_grid'],
        min_points_per_cell=3,
    )
    spatial_pass = spatial_result['coverage'] >= cfg['min_grid_coverage']

    # 质量分级
    if inlier_count >= 100 and inlier_ratio >= 0.5 and spatial_pass:
        quality = 'good'
    elif inlier_count >= 50 and inlier_ratio >= 0.3 and spatial_pass:
        quality = 'medium'
    elif inlier_count >= cfg['min_inlier_count']:
        quality = 'low'
    else:
        quality = 'failed'
        H = None

    return {
        'H': H,
        'quality': quality,
        'inlier_count': inlier_count,
        'inlier_ratio': inlier_ratio,
        'spatial_pass': spatial_pass,
    }


# ---- 多进程 Worker 序列化辅助 ----
# cv2.KeyPoint 无法在 Windows spawn 模式下 pickle，
# 因此将特征转为纯 numpy/Python 类型后再传给子进程。


def _feats_to_picklable(feats):
    """将 AKAZE 特征转为可 pickle 的纯 numpy 格式."""
    kp = feats['kp']
    if kp:
        kp_array = np.array([
            (k.pt[0], k.pt[1], k.size, k.angle,
             k.response, k.octave, k.class_id)
            for k in kp
        ], dtype=np.float64)
    else:
        kp_array = np.empty((0, 7), dtype=np.float64)
    return {
        'kp_array': kp_array,
        'des': feats['des'],
        'scale': feats['scale'],
    }


def _feats_from_picklable(feats_p):
    """从 pickle 格式重建 AKAZE 特征 (含 cv2.KeyPoint)."""
    kp_array = feats_p['kp_array']
    kp = [
        cv2.KeyPoint(
            x=r[0], y=r[1], size=r[2], angle=r[3],
            response=r[4], octave=int(r[5]), class_id=int(r[6]),
        )
        for r in kp_array
    ]
    return {
        'kp': kp,
        'des': feats_p['des'],
        'scale': feats_p['scale'],
    }


# ---- 多进程 Worker 全局变量 ----
_pool_anchor_feats = None
_pool_align_kwargs = None
_pool_frame_cache = None


def _init_pool_worker(anchor_feats_picklable, align_kwargs, frame_cache=None):
    """初始化子进程: 从 pickle 格式重建锚帧特征."""
    global _pool_anchor_feats, _pool_align_kwargs, _pool_frame_cache
    _pool_anchor_feats = {
        idx: _feats_from_picklable(f) for idx, f in anchor_feats_picklable.items()
    }
    _pool_align_kwargs = align_kwargs
    _pool_frame_cache = frame_cache


def _match_frame_worker(args):
    """Worker: 读取帧 → AKAZE 匹配最近锚帧."""
    frame_path, anchor_idx = args
    frame_gray = decode_frame(_pool_frame_cache, frame_path, cv2.IMREAD_GRAYSCALE)
    if frame_gray is None:
        return {'H': None, 'quality': 'read_error',
                'inlier_count': 0, 'inlier_ratio': 0.0}
    return align_frame_to_ref(
        frame_gray, _pool_anchor_feats[anchor_idx],
        **_pool_align_kwargs
    )


def build_anchor_chain(frames_dir, ref_frame_idx, interval=300):
    """
    构建双向锚帧链.

    参考帧为链的中心锚帧，向前向后各每隔 interval 帧设一个锚帧。

    Parameters
    ----------
    frames_dir : str or Path
        帧序列目录
    ref_frame_idx : int
        参考帧在排序后帧列表中的索引（0-based）
    interval : int
        锚帧间隔（帧数）。300 帧 = 10 秒 @ 30fps。

    Returns
    -------
    list of dict
        每个 dict: {frame_idx: int, is_ref: bool, direction: str}
        direction: 'ref' / 'forward' / 'backward'
        按 frame_idx 排序
    """
    frames_dir = Path(frames_dir)
    frame_files = sorted(frames_dir.glob('*.png'))
    if not frame_files:
        frame_files = sorted(frames_dir.glob('*.jpg'))
    if not frame_files:
        raise FileNotFoundError(
            f"[anchor] 目录 {frames_dir} 中未找到 PNG/JPG 帧"
        )

    n_frames = len(frame_files)
    print(f"[anchor] 共 {n_frames} 帧，锚帧间隔 {interval}")

    # 参考帧本身
    anchors = [{'frame_idx': ref_frame_idx, 'is_ref': True, 'direction': 'ref'}]

    # 向后（参考帧之后）
    idx = ref_frame_idx + interval
    while idx < n_frames:
        anchors.append({'frame_idx': idx, 'is_ref': False, 'direction': 'forward'})
        idx += interval

    # 向前（参考帧之前）
    idx = ref_frame_idx - interval
    while idx >= 0:
        anchors.append({'frame_idx': idx, 'is_ref': False, 'direction': 'backward'})
        idx -= interval

    # 按 frame_idx 排序
    anchors.sort(key=lambda a: a['frame_idx'])

    print(f"[anchor] 锚帧链长度: {len(anchors)}，"
          f"覆盖帧 {anchors[0]['frame_idx']}..{anchors[-1]['frame_idx']}")

    return anchors


def build_anchor_chain_homographies(anchors, frame_files, H_ref_to_ortho,
                                     loftr_config=None, frame_cache=None):
    """
    用 LoFTR + MAGSAC++ 链式匹配锚帧，计算每个锚帧的 H_to_ortho.

    从参考帧出发，分别向前和向后链接。

    Parameters
    ----------
    anchors : list of dict
        build_anchor_chain 的返回值（已按 frame_idx 排序）
    frame_files : list of Path
        排序后的帧文件路径列表
    H_ref_to_ortho : np.ndarray (3, 3)
        参考帧到正射图的单应矩阵
    loftr_config : dict or None
        传递给 match_frames_loftr 的配置

    Returns
    -------
    dict
        anchor_H_to_ortho : {frame_idx: np.ndarray (3, 3)}
        anchor_quality    : {frame_idx: str}
        chain_stats       : dict
    """
    # 找到参考锚帧在排序列表中的位置
    ref_pos = next(i for i, a in enumerate(anchors) if a['is_ref'])
    ref_idx = anchors[ref_pos]['frame_idx']

    anchor_H_to_ortho = {}
    anchor_quality = {}

    # 参考帧
    anchor_H_to_ortho[ref_idx] = H_ref_to_ortho.copy()
    anchor_quality[ref_idx] = 'good'

    n_forward_ok = 0
    n_forward_fail = 0
    n_backward_ok = 0
    n_backward_fail = 0

    # ---- 前向链（ref → 末尾） ----
    for i in range(ref_pos + 1, len(anchors)):
        curr_idx = anchors[i]['frame_idx']

        # 尝试匹配到最近的已成功锚帧
        matched = False
        for j in range(i - 1, ref_pos - 1, -1):
            prev_idx = anchors[j]['frame_idx']
            if prev_idx not in anchor_H_to_ortho:
                continue

            img_curr = decode_frame(frame_cache, frame_files[curr_idx])
            img_prev = decode_frame(frame_cache, frame_files[prev_idx])
            if img_curr is None or img_prev is None:
                continue

            result = match_frames_loftr(img_curr, img_prev, loftr_config)

            if result['H'] is not None:
                # H_curr_to_ortho = H_prev_to_ortho @ H_curr_to_prev
                anchor_H_to_ortho[curr_idx] = (
                    anchor_H_to_ortho[prev_idx] @ result['H']
                )
                anchor_quality[curr_idx] = result['quality']
                n_forward_ok += 1
                matched = True
                break

        if not matched:
            anchor_quality[curr_idx] = 'failed'
            n_forward_fail += 1
            print(f"[anchor-chain] 前向锚帧 {curr_idx} 匹配失败")

    # ---- 反向链（ref → 开头） ----
    for i in range(ref_pos - 1, -1, -1):
        curr_idx = anchors[i]['frame_idx']

        # 尝试匹配到最近的已成功锚帧（向 ref 方向搜索）
        matched = False
        for j in range(i + 1, ref_pos + 1):
            next_idx = anchors[j]['frame_idx']
            if next_idx not in anchor_H_to_ortho:
                continue

            img_curr = decode_frame(frame_cache, frame_files[curr_idx])
            img_next = decode_frame(frame_cache, frame_files[next_idx])
            if img_curr is None or img_next is None:
                continue

            result = match_frames_loftr(img_curr, img_next, loftr_config)

            if result['H'] is not None:
                # H_curr_to_ortho = H_next_to_ortho @ H_curr_to_next
                anchor_H_to_ortho[curr_idx] = (
                    anchor_H_to_ortho[next_idx] @ result['H']
                )
                anchor_quality[curr_idx] = result['quality']
                n_backward_ok += 1
                matched = True
                break

        if not matched:
            anchor_quality[curr_idx] = 'failed'
            n_backward_fail += 1
            print(f"[anchor-chain] 反向锚帧 {curr_idx} 匹配失败")

    print(f"[anchor-chain] 链式匹配完成: "
          f"前向 ok={n_forward_ok} fail={n_forward_fail}, "
          f"反向 ok={n_backward_ok} fail={n_backward_fail}")

    return {
        'anchor_H_to_ortho': anchor_H_to_ortho,
        'anchor_quality': anchor_quality,
        'chain_stats': {
            'n_anchors': len(anchors),
            'n_forward_ok': n_forward_ok,
            'n_forward_fail': n_forward_fail,
            'n_backward_ok': n_backward_ok,
            'n_backward_fail': n_backward_fail,
        },
    }


def stabilize_all_frames(frames_dir, ref_frame_idx, H_ref_to_ortho,
                         anchor_interval=300, config=None, n_workers=None):
    """
    完整的逐帧稳定流水线（纯锚帧链方案）.

    流程:
      1. 构建双向锚帧链（向前 + 向后）
      2. LoFTR + MAGSAC++ 链式匹配锚帧
      3. 为锚帧预提取 AKAZE 特征
      4. 逐帧处理: AKAZE 匹配最近锚帧 → 合成 H_frame_to_ortho
      5. 失败帧插值 + 连续失败标记

    Parameters
    ----------
    frames_dir : str or Path
        帧序列目录（去畸变后的 PNG/JPG 帧）
    ref_frame_idx : int
        参考帧索引（0-based）
    H_ref_to_ortho : np.ndarray
        参考帧到正射图的单应矩阵 (3, 3)
    anchor_interval : int
        锚帧间隔（帧数）
    config : dict or None
        可选参数覆盖，支持:
          downsample_factor : int   (默认 2)
          ransac_thresh     : float (默认 2.0)
          max_iters         : int   (默认 3000)
          confidence        : float (默认 0.999)
          min_good_matches  : int   (默认 20)
          min_inlier_ratio  : float (默认 0.4)
          以及 loftr_ 前缀的 LoFTR 参数

    Returns
    -------
    dict
        transforms     : np.ndarray (N, 3, 3) — H_frame_to_ortho
        quality_flags  : list of str — 每帧质量标志
        stats          : dict — 统计信息
    """
    frames_dir = Path(frames_dir)

    # 合并默认参数和用户配置
    cfg = {
        'downsample_factor': 2,
        'ransac_thresh': 2.0,
        'max_iters': 3000,
        'confidence': 0.999,
        'min_good_matches': 20,
        'min_inlier_ratio': 0.4,
        'max_consecutive_fail': 10,
    }
    if config is not None:
        cfg.update(config)

    # 提取 LoFTR 配置（loftr_ 前缀的键）
    loftr_keys = [k for k in cfg if k.startswith('loftr_')]
    loftr_config = {k[len('loftr_'):]: cfg[k] for k in loftr_keys}

    # 获取排序后的帧列表
    frame_files = sorted(frames_dir.glob('*.png'))
    if not frame_files:
        frame_files = sorted(frames_dir.glob('*.jpg'))
    if not frame_files:
        raise FileNotFoundError(
            f"[stabilize] 目录 {frames_dir} 中未找到 PNG/JPG 帧"
        )
    n_frames = len(frame_files)
    print(f"[stabilize] 共 {n_frames} 帧，参考帧索引 {ref_frame_idx}")

    # 预加载所有帧到内存
    frame_cache = preload_frames_raw(frames_dir)

    # 加载参考帧
    ref_path = frame_files[ref_frame_idx]
    ref_img = decode_frame(frame_cache, ref_path, cv2.IMREAD_GRAYSCALE)
    if ref_img is None:
        raise IOError(f"[stabilize] 无法读取参考帧: {ref_path}")
    print(f"[stabilize] 参考帧尺寸: {ref_img.shape[1]}x{ref_img.shape[0]}")

    # ================================================================
    # Step 1: 构建双向锚帧链
    # ================================================================
    anchors = build_anchor_chain(frames_dir, ref_frame_idx, anchor_interval)

    # ================================================================
    # Step 2: LoFTR 链式匹配锚帧
    # ================================================================
    chain_result = build_anchor_chain_homographies(
        anchors, frame_files, H_ref_to_ortho, loftr_config, frame_cache
    )
    anchor_H_to_ortho = chain_result['anchor_H_to_ortho']
    anchor_quality = chain_result['anchor_quality']

    failed_anchors = [a['frame_idx'] for a in anchors
                      if anchor_quality.get(a['frame_idx']) == 'failed']
    if failed_anchors:
        print(f"[stabilize] 警告: {len(failed_anchors)} 个锚帧 LoFTR 匹配失败: "
              f"{failed_anchors}")

    # ================================================================
    # Step 3: 为锚帧预提取 AKAZE 特征（用于普通帧匹配）
    # ================================================================
    ref_feats = extract_akaze_features(ref_img, cfg['downsample_factor'])
    print(f"[stabilize] 参考帧 AKAZE 特征点: {len(ref_feats['kp'])}")

    anchor_feats = {}
    for anchor in anchors:
        aidx = anchor['frame_idx']
        if anchor['is_ref']:
            anchor_feats[aidx] = ref_feats
        else:
            aimg = decode_frame(frame_cache, frame_files[aidx], cv2.IMREAD_GRAYSCALE)
            if aimg is not None:
                anchor_feats[aidx] = extract_akaze_features(
                    aimg, cfg['downsample_factor']
                )

    # ================================================================
    # Step 4: 逐帧处理 — AKAZE 匹配最近锚帧
    # ================================================================
    transforms = np.zeros((n_frames, 3, 3), dtype=np.float64)
    quality_flags = ['pending'] * n_frames

    # 参考帧自身
    transforms[ref_frame_idx] = H_ref_to_ortho.copy()
    quality_flags[ref_frame_idx] = 'good'

    align_kwargs = {
        'downsample_factor': cfg['downsample_factor'],
        'ransac_thresh': cfg['ransac_thresh'],
        'max_iters': cfg['max_iters'],
        'confidence': cfg['confidence'],
        'min_good_matches': cfg['min_good_matches'],
        'min_inlier_ratio': cfg['min_inlier_ratio'],
    }
    max_consec_fail = cfg['max_consecutive_fail']

    # 预计算每帧的最近锚帧映射
    nearest_anchor = {}
    for i in range(n_frames):
        if i == ref_frame_idx:
            continue
        best_anchor_idx = None
        best_dist = float('inf')
        for anchor in anchors:
            aidx = anchor['frame_idx']
            dist = abs(i - aidx)
            if (dist < best_dist
                    and aidx in anchor_feats
                    and aidx in anchor_H_to_ortho):
                best_dist = dist
                best_anchor_idx = aidx
        if best_anchor_idx is not None:
            nearest_anchor[i] = best_anchor_idx

    # ================================================================
    # Phase 1: 并行 — AKAZE 匹配每帧到最近锚帧
    # ================================================================
    frame_indices = sorted(nearest_anchor.keys())
    akaze_results = {}

    if n_workers is None:
        n_workers = min(os.cpu_count() or 4, len(frame_indices))
    n_workers = max(1, min(n_workers, len(frame_indices)))

    if n_workers > 1 and len(frame_indices) > 1:
        print(f"[stabilize] Phase 1 并行 AKAZE: {n_workers} 进程, "
              f"{len(frame_indices)} 帧")
        done_count = 0
        total_count = len(frame_indices)

        anchor_feats_p = {
            idx: _feats_to_picklable(f) for idx, f in anchor_feats.items()
        }

        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_pool_worker,
            initargs=(anchor_feats_p, align_kwargs, frame_cache),
        ) as executor:
            futures = {}
            for idx in frame_indices:
                fut = executor.submit(
                    _match_frame_worker,
                    (str(frame_files[idx]), nearest_anchor[idx]),
                )
                futures[fut] = idx

            for fut in as_completed(futures):
                idx = futures[fut]
                akaze_results[idx] = fut.result()
                done_count += 1
                if done_count % max(1, total_count // 20) == 0:
                    print(f"[stabilize] Phase 1: {done_count}/{total_count} "
                          f"({done_count * 100.0 / total_count:.1f}%)")

        print(f"[stabilize] Phase 1 完成")
    else:
        print(f"[stabilize] 串行 AKAZE 模式")
        for idx in frame_indices:
            frame_gray = decode_frame(
                frame_cache, frame_files[idx], cv2.IMREAD_GRAYSCALE
            )
            if frame_gray is None:
                akaze_results[idx] = {
                    'H': None, 'quality': 'read_error',
                    'inlier_count': 0, 'inlier_ratio': 0.0,
                }
            else:
                akaze_results[idx] = align_frame_to_ref(
                    frame_gray, anchor_feats[nearest_anchor[idx]],
                    **align_kwargs
                )
            if (idx + 1) % 100 == 0:
                print(f"[stabilize] 已处理 {idx + 1}/{n_frames} 帧 "
                      f"({(idx + 1) * 100.0 / n_frames:.1f}%)")

    # ================================================================
    # Phase 2: 串行 — 合成变换 + 插值 + 连续失败标记
    # ================================================================
    last_good_H_to_ortho = H_ref_to_ortho.copy()
    consecutive_failures = 0

    for i in range(n_frames):
        if i == ref_frame_idx:
            consecutive_failures = 0
            continue

        H_frame_to_ortho = None
        quality = 'failed'

        if i in akaze_results and nearest_anchor.get(i) is not None:
            result = akaze_results[i]
            anchor_idx = nearest_anchor[i]

            if result['quality'] not in ('read_error', 'failed'):
                if result['H'] is not None:
                    H_frame_to_ortho = (
                        anchor_H_to_ortho[anchor_idx] @ result['H']
                    )
                    quality = result['quality']

        # 失败帧: 复用上一帧成功的 H
        if H_frame_to_ortho is None:
            H_frame_to_ortho = last_good_H_to_ortho.copy()
            quality = 'interpolated'
            consecutive_failures += 1
        else:
            last_good_H_to_ortho = H_frame_to_ortho.copy()
            consecutive_failures = 0

        if consecutive_failures > max_consec_fail:
            quality = 'unreliable'

        transforms[i] = H_frame_to_ortho
        quality_flags[i] = quality

    # 统计信息
    stats = {
        'total': n_frames,
        'good': quality_flags.count('good'),
        'medium': quality_flags.count('medium'),
        'low': quality_flags.count('low'),
        'failed': quality_flags.count('failed'),
        'interpolated': quality_flags.count('interpolated'),
        'unreliable': quality_flags.count('unreliable'),
    }
    print(f"[stabilize] 处理完成: "
          f"good={stats['good']}, medium={stats['medium']}, "
          f"low={stats['low']}, failed={stats['failed']}, "
          f"interpolated={stats['interpolated']}, "
          f"unreliable={stats['unreliable']}")

    return {
        'transforms': transforms,
        'quality_flags': quality_flags,
        'stats': stats,
    }


def save_transforms(transforms_data, output_path):
    """
    保存逐帧变换矩阵和质量报告.

    保存两个文件:
      - <output_path>.npy: 变换矩阵数组 (N, 3, 3)
      - <output_path>_meta.json: quality_flags 和 stats

    Parameters
    ----------
    transforms_data : dict
        stabilize_all_frames 的返回值
    output_path : str or Path
        输出文件路径前缀（不含扩展名）
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存 npy
    npy_path = output_path.with_suffix('.npy')
    np.save(str(npy_path), transforms_data['transforms'])
    print(f"[save] 变换矩阵已保存: {npy_path} "
          f"shape={transforms_data['transforms'].shape}")

    # 保存 json 元数据
    json_path = output_path.with_name(output_path.stem + '_meta.json')
    meta = {
        'quality_flags': transforms_data['quality_flags'],
        'stats': transforms_data['stats'],
    }
    with open(str(json_path), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[save] 质量报告已保存: {json_path}")


def load_transforms(output_path):
    """
    加载之前保存的逐帧变换矩阵.

    Parameters
    ----------
    output_path : str or Path
        .npy 文件路径（save_transforms 保存的）

    Returns
    -------
    np.ndarray
        变换矩阵数组 (N, 3, 3)
    """
    output_path = Path(output_path)
    transforms = np.load(str(output_path))
    print(f"[load] 变换矩阵已加载: {output_path} "
          f"shape={transforms.shape}")
    return transforms


def _process_single_video(video_name, args, phase2_cfg, data_cfg):
    """处理单个视频的 Phase 2 逐帧稳定。

    Returns
    -------
    bool : True 表示成功
    """
    base_dir = Path(data_cfg.get('output_dir', 'outputs/vedio'))

    # frames_dir
    if args.frames_dir is not None:
        frames_dir = Path(args.frames_dir)
    else:
        undistorted_dir = data_cfg.get('undistorted_dir', None)
        if undistorted_dir:
            frames_dir = Path(undistorted_dir) / video_name
        else:
            frames_dir = base_dir / video_name / 'undistorted'

    # ortho_h_path
    if args.ortho_h_path is not None:
        ortho_h_path = Path(args.ortho_h_path)
    else:
        ortho_h_path = base_dir / video_name / 'H_ref_to_ortho.npy'

    # ref_idx
    if args.ref_idx is not None:
        ref_idx = args.ref_idx
    else:
        ref_range = phase2_cfg.get('ref_frame_range', [100, 300])
        ref_idx = (ref_range[0] + ref_range[1]) // 2

    # output
    if args.output is not None:
        output_path = Path(args.output)
    else:
        output_path = base_dir / video_name / 'frame_transforms'

    # 检查必要文件
    if not ortho_h_path.exists():
        print(f"[batch] 跳过 {video_name}: H_ref_to_ortho 不存在 ({ortho_h_path})")
        return False
    if not frames_dir.exists():
        print(f"[batch] 跳过 {video_name}: 帧目录不存在 ({frames_dir})")
        return False

    print(f"[batch] 视频名称: {video_name}")
    print(f"[batch] 帧目录:   {frames_dir}")
    print(f"[batch] H矩阵:    {ortho_h_path}")
    print(f"[batch] 参考帧:   {ref_idx}")
    print(f"[batch] 输出前缀: {output_path}")

    H_ref_to_ortho = np.load(str(ortho_h_path))
    print(f"[batch] H_ref_to_ortho 加载完成: shape={H_ref_to_ortho.shape}")

    # 构建 stabilize 配置
    match_res = phase2_cfg.get('match_resolution', 'half')
    ds_factor = 2 if match_res == 'half' else 1

    config = {
        'downsample_factor': ds_factor,
        'ransac_thresh': float(phase2_cfg.get('ransac_reproj_threshold', 2.0)),
        'max_iters': int(phase2_cfg.get('ransac_max_iters', 3000)),
        'confidence': float(phase2_cfg.get('ransac_confidence', 0.999)),
        'min_good_matches': int(phase2_cfg.get('min_good_matches', 20)),
        'min_inlier_ratio': float(phase2_cfg.get('min_inlier_ratio', 0.4)),
    }

    loftr_cfg_yaml = phase2_cfg.get('anchor_loftr', {})
    if loftr_cfg_yaml:
        loftr_config = {
            'loftr_max_dim': int(loftr_cfg_yaml.get('max_dim', 1200)),
            'loftr_appearance_mode': loftr_cfg_yaml.get('appearance_mode', 'clahe'),
            'loftr_clahe_clip_limit': float(loftr_cfg_yaml.get('clahe_clip_limit', 3.0)),
            'loftr_clahe_tile_grid_size': tuple(loftr_cfg_yaml.get('clahe_tile_grid_size', [8, 8])),
            'loftr_gaussian_blur_ksize': int(loftr_cfg_yaml.get('gaussian_blur_ksize', 3)),
            'loftr_loftr_confidence_threshold': float(loftr_cfg_yaml.get('confidence_threshold', 0.2)),
            'loftr_magsac_reproj_threshold': float(loftr_cfg_yaml.get('magsac_reproj_threshold', 5.0)),
            'loftr_magsac_max_iters': int(loftr_cfg_yaml.get('magsac_max_iters', 10000)),
            'loftr_magsac_confidence': float(loftr_cfg_yaml.get('magsac_confidence', 0.9999)),
            'loftr_spatial_grid': tuple(loftr_cfg_yaml.get('spatial_grid', [3, 3])),
            'loftr_min_grid_coverage': int(loftr_cfg_yaml.get('min_grid_coverage', 6)),
            'loftr_min_inlier_count': int(loftr_cfg_yaml.get('min_inlier_count', 30)),
            'loftr_device': loftr_cfg_yaml.get('device', 'cuda'),
        }
        config.update(loftr_config)

    print(f"[batch] 稳定配置: downsample={ds_factor}, "
          f"ransac_thresh={config['ransac_thresh']}, "
          f"min_matches={config['min_good_matches']}, "
          f"loftr_device={config.get('loftr_device', 'cuda')}")

    anchor_interval = int(phase2_cfg.get('anchor_interval', 300))

    result = stabilize_all_frames(
        frames_dir=frames_dir,
        ref_frame_idx=ref_idx,
        H_ref_to_ortho=H_ref_to_ortho,
        anchor_interval=anchor_interval,
        config=config,
        n_workers=args.n_workers,
    )

    save_transforms(result, str(output_path))
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Phase 2: 锚帧链逐帧稳定',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 批量处理所有已配准的视频
  python phase2_stabilize.py

  # 处理单个视频
  python phase2_stabilize.py --video-name DJI_0026
  python phase2_stabilize.py --video-name DJI_0026 --ref-idx 200

前置条件:
  1. phase0_preprocess.py 产出: outputs/vedio/<video>/undistorted/
  2. phase1_level2_match.py 产出: outputs/vedio/<video>/H_ref_to_ortho.npy

流水线:
  Phase1 Level2: LoFTR精调 → H_ref_to_ortho.npy (参考帧→正射图)
  Phase2: LoFTR锚帧链 + AKAZE逐帧匹配 → frame_transforms.npy (每帧→正射图)
        """,
    )
    parser.add_argument(
        '--video-name', type=str, default=None,
        help='视频名称; 省略则批量处理 outputs/vedio/ 下所有视频'
    )
    parser.add_argument(
        '--frames-dir', type=str, default=None,
        help='去畸变后的帧序列目录（默认从配置推导）'
    )
    parser.add_argument(
        '--ref-idx', type=int, default=None,
        help='参考帧索引（0-based），默认取 ref_frame_range 中值'
    )
    parser.add_argument(
        '--ortho-h-path', type=str, default=None,
        help='H_ref_to_ortho 矩阵文件路径（默认从配置推导）'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='输出文件路径前缀（默认 outputs/vedio/<video>/frame_transforms）'
    )
    parser.add_argument(
        '--n-workers', type=int, default=None,
        help='并行工作进程数（默认 CPU 核心数，设 1 则串行）'
    )

    args = parser.parse_args()

    # ---- 从 YAML 读取全局配置 ----
    yaml_path = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'
    phase2_cfg = {}
    data_cfg = {}
    if yaml_path.exists():
        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg_yaml = yaml.safe_load(f)
        phase2_cfg = cfg_yaml.get('phase2', {})
        data_cfg = cfg_yaml.get('data', {})
        print(f"[main] 从 {yaml_path} 读取 phase2 配置")
    else:
        print(f"[main] 未找到配置文件 {yaml_path}，使用默认参数")

    # ---- 确定要处理的视频列表 ----
    if args.video_name:
        video_names = [args.video_name]
    elif args.frames_dir and args.ortho_h_path:
        video_names = [None]
    else:
        base_dir = Path(data_cfg.get('output_dir', 'outputs/vedio'))
        if not base_dir.exists():
            print(f"[main] 错误: 输出目录不存在: {base_dir}")
            exit(1)
        video_names = sorted([
            d.name for d in base_dir.iterdir()
            if d.is_dir() and (d / 'H_ref_to_ortho.npy').exists()
        ])
        if not video_names:
            print(f"[main] 错误: 在 {base_dir} 下未找到含 H_ref_to_ortho.npy 的视频目录")
            exit(1)
        print(f"[main] 批量模式: 找到 {len(video_names)} 个视频: {video_names}")

    # ---- 逐个处理 ----
    results = {}
    for idx, vname in enumerate(video_names, 1):
        if vname is not None:
            print(f"\n{'=' * 60}")
            print(f"[batch] ({idx}/{len(video_names)}) 处理: {vname}")
            print(f"{'=' * 60}")
        ok = _process_single_video(vname, args, phase2_cfg, data_cfg)
        results[vname or 'manual'] = ok

    # ---- 汇总 ----
    n_ok = sum(1 for v in results.values() if v)
    n_fail = len(results) - n_ok
    print(f"\n{'=' * 60}")
    print(f"[batch] 全部完成: {n_ok}/{len(results)} 成功"
          + (f", {n_fail} 失败" if n_fail else ""))
    print(f"{'=' * 60}")

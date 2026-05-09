# -*- coding: utf-8 -*-
"""
并行视频段处理可行性测试

将视频帧序列分为 N 段, 使用 ProcessPoolExecutor 并行运行检测+跟踪流水线,
验证并行处理的可行性和加速效果。

使用示例:
  python test_parallel_video.py --max-frames 2000 --n-segments 4
  python test_parallel_video.py --max-frames 2000 --n-segments 4 --overlap 30
  python test_parallel_video.py --skip-sequential --max-frames 5000
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

try:
    from .phase3_detect_track import (
        extract_foreground_blobs,
        fuse_detections,
        _apply_lateral_damping,
        _collect_video_frames,
        init_tracker,
        _resolve_yolo_model,
    )
except ImportError:
    from phase3_detect_track import (
        extract_foreground_blobs,
        fuse_detections,
        _apply_lateral_damping,
        _collect_video_frames,
        init_tracker,
        _resolve_yolo_model,
    )

try:
    from .track_smoothing import EMABBoxSmoother, install_vehicle_kalman_filter
except ImportError:
    from track_smoothing import EMABBoxSmoother, install_vehicle_kalman_filter


# =====================================================================
#  Unicode 安全图像读取 (Windows 中文路径)
# =====================================================================

def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread 的 Unicode 安全替代."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, flags)


# =====================================================================
#  Track ID 偏移量 (避免段间 ID 冲突)
# =====================================================================
TRACK_ID_OFFSET = 10000


# =====================================================================
#  解析 BYTETracker 输出
# =====================================================================

def parse_tracks(tracks, model_names):
    """将 BYTETracker 输出解析为检测字典列表.

    tracks: (M, 8) array — [x1, y1, x2, y2, track_id, score, cls, det_idx]
    """
    detections = []
    for row in tracks:
        x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        track_id = int(row[4])
        conf = float(row[5])
        cls_id = int(row[6])
        cls_name = model_names.get(cls_id, f"class_{cls_id}")
        detections.append({
            'bbox': [x1, y1, x2, y2],
            'class_id': cls_id,
            'class_name': cls_name,
            'confidence': conf,
            'track_id': track_id,
        })
    return detections


# =====================================================================
#  Unicode 安全背景建模
# =====================================================================

def build_background_unicode(frames_dir, sample_interval=30, n_blocks=4):
    """Block-wise median background model with Unicode path support."""
    from concurrent.futures import ThreadPoolExecutor

    frames_dir = Path(frames_dir)
    frame_list = sorted(
        [p for p in frames_dir.iterdir()
         if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp') and p.stem.isdigit()],
        key=lambda p: int(p.stem),
    )

    sample_paths = frame_list[::sample_interval]
    n_samples = len(sample_paths)
    print(f"[bg_model] 总帧数: {len(frame_list)}, 采样: {n_samples} 帧 (间隔={sample_interval})")

    if n_samples == 0:
        raise RuntimeError(f"[bg_model] 帧目录中无图像文件: {frames_dir}")

    # 读取首帧获取尺寸
    first = imread_unicode(sample_paths[0])
    if first is None:
        raise RuntimeError(f"[bg_model] 无法读取帧: {sample_paths[0]}")
    H, W = first.shape[:2]
    print(f"[bg_model] 帧尺寸: {W}x{H}")

    bh = H // n_blocks
    bw = W // n_blocks

    block_stacks = {}
    for by in range(n_blocks):
        for bx in range(n_blocks):
            block_stacks[(by, bx)] = []

    def _read_frame(path):
        return imread_unicode(path)

    n_workers = min(4, n_samples)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for frame in pool.map(_read_frame, sample_paths):
            if frame is None:
                continue
            for by in range(n_blocks):
                for bx in range(n_blocks):
                    y0 = by * bh
                    x0 = bx * bw
                    y1 = min(y0 + bh, H)
                    x1 = min(x0 + bw, W)
                    block_stacks[(by, bx)].append(frame[y0:y1, x0:x1].copy())

    background = np.zeros((H, W, 3), dtype=np.uint8)
    for by in range(n_blocks):
        for bx in range(n_blocks):
            y0 = by * bh
            x0 = bx * bw
            y1 = min(y0 + bh, H)
            x1 = min(x0 + bw, W)
            stack = block_stacks.get((by, bx), [])
            if stack:
                median_block = np.median(np.stack(stack, axis=0), axis=0).astype(np.uint8)
                background[y0:y1, x0:x1] = median_block
                block_stacks[(by, bx)] = None  # 释放内存

    return background


# =====================================================================
#  段分割
# =====================================================================

def split_frames_into_segments(frame_list, n_segments, overlap=30):
    """将帧列表均分为 N 段.

    Returns list of (segment_id, frame_paths, global_start, global_end)
    """
    n = len(frame_list)
    seg_len = n // n_segments
    segments = []
    for i in range(n_segments):
        start = i * seg_len
        end = start + seg_len if i < n_segments - 1 else n

        seg_start = max(0, start - overlap) if i > 0 else start
        seg_end = min(n, end + overlap) if i < n_segments - 1 else end

        segments.append((i, frame_list[seg_start:seg_end], seg_start, seg_end))
    return segments


# =====================================================================
#  Worker: 在子进程中处理一个帧段
# =====================================================================

def process_segment(
    segment_id,
    frame_paths,
    global_start_idx,
    background,
    model_path,
    config,
    tracker_config,
    transforms_slice,
    quality_flags_slice,
    device=0,
    half=True,
):
    """在子进程中运行检测+跟踪流水线 (单段).

    使用 model.predict() + 显式 BYTETracker.update() 模式,
    而非 model.track(persist=True), 以控制 tracker 实例生命周期。
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    # ---- 加载模型 ----
    model = YOLO(model_path)
    try:
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        model.predict(source=dummy, verbose=False,
                      imgsz=config.get('yolo', {}).get('imgsz', 1280),
                      device=device)
    except Exception:
        pass

    # ---- 安装 vehicle Kalman monkey-patch ----
    vehicle_kalman_cfg = config.get('vehicle_kalman', {})
    if vehicle_kalman_cfg.get('enabled', False):
        install_vehicle_kalman_filter(
            std_weight_position=vehicle_kalman_cfg.get('std_weight_position', 1 / 60),
            std_weight_velocity=vehicle_kalman_cfg.get('std_weight_velocity', 1 / 800),
            ar_process_noise=vehicle_kalman_cfg.get('ar_process_noise', 1e-4),
            ar_vel_noise=vehicle_kalman_cfg.get('ar_vel_noise', 1e-7),
            h_obs_noise=vehicle_kalman_cfg.get('h_obs_noise', 1e-2),
        )

    # ---- 初始化 BYTETracker ----
    args = IterableSimpleNamespace(
        tracker_type="bytetrack",
        track_high_thresh=tracker_config.get('track_high_thresh', 0.5),
        track_low_thresh=tracker_config.get('track_low_thresh', 0.1),
        new_track_thresh=tracker_config.get('new_track_thresh', 0.5),
        track_buffer=tracker_config.get('track_buffer', 30),
        match_thresh=tracker_config.get('match_thresh', 0.8),
        fuse_score=tracker_config.get('fuse_score', True),
    )
    tracker = BYTETracker(args=args, frame_rate=30)

    # ---- 局部状态 ----
    cfg = config
    yolo_cfg = cfg.get('yolo', {})
    blob_cfg = cfg.get('blob', {})
    fusion_cfg = cfg.get('fusion', {})
    damp_cfg = cfg.get('lateral_damping', {})
    bbox_ema_cfg = cfg.get('bbox_ema', {})
    min_box_area = tracker_config.get('min_box_area', 100)

    bbox_smoother = EMABBoxSmoother(
        alpha=bbox_ema_cfg.get('alpha', 0.15),
        warmup=bbox_ema_cfg.get('warmup', 3),
    )
    damping_factor = damp_cfg.get('factor', 0.3)
    damping_history = damp_cfg.get('history', 5)
    _track_damping_state = {}
    wbf_yolo_w = fusion_cfg.get('wbf_yolo_weight', 0.6)
    wbf_blob_w = fusion_cfg.get('wbf_blob_weight', 0.4)
    yolo_classes = yolo_cfg.get('classes', [1, 2, 3, 5, 7])
    imgsz = yolo_cfg.get('imgsz', 1280)
    conf_thresh = yolo_cfg.get('conf_thresh', 0.3)
    iou_thresh = yolo_cfg.get('iou_thresh', 0.45)

    # blob 降采样
    blob_downscale = blob_cfg.get('downscale', 2)
    if blob_downscale > 1:
        bg_small = cv2.resize(background, None,
                              fx=1.0 / blob_downscale,
                              fy=1.0 / blob_downscale,
                              interpolation=cv2.INTER_AREA)
        blob_min_area_small = max(1, blob_cfg.get('min_area', 100) // (blob_downscale ** 2))
    else:
        bg_small = background
        blob_min_area_small = blob_cfg.get('min_area', 100)

    trajectories = []
    n_local = len(frame_paths)

    for local_idx, frame_path in enumerate(frame_paths):
        global_idx = global_start_idx + local_idx

        if quality_flags_slice is not None and local_idx < len(quality_flags_slice):
            if quality_flags_slice[local_idx] == 'unreliable':
                continue

        frame = imread_unicode(frame_path)
        if frame is None:
            continue

        # ---- YOLO 检测 ----
        try:
            results = model.predict(
                source=frame, conf=conf_thresh, iou=iou_thresh,
                classes=yolo_classes, imgsz=imgsz,
                device=device, half=half, verbose=False,
            )
            det = results[0].boxes.cpu().numpy() if results else None
        except Exception:
            det = None

        # ---- ByteTrack 跟踪 ----
        try:
            tracks = tracker.update(det) if det is not None else np.empty((0, 8))
        except Exception:
            tracks = np.empty((0, 8))

        tracked_dets = parse_tracks(tracks, model.names)

        # ---- blob 提取 ----
        if blob_downscale > 1:
            frame_small = cv2.resize(frame, None,
                                     fx=1.0 / blob_downscale,
                                     fy=1.0 / blob_downscale,
                                     interpolation=cv2.INTER_AREA)
            blobs_small = extract_foreground_blobs(
                frame_small, bg_small,
                diff_thresh=blob_cfg.get('diff_thresh', 30),
                min_area=blob_min_area_small,
                morph_kernel=blob_cfg.get('morph_kernel', 5),
            )
            del frame_small
            ds = blob_downscale
            blobs = []
            for b in blobs_small:
                x, y, w, h = b['bbox']
                blobs.append({
                    'cx': b['cx'] * ds, 'cy': b['cy'] * ds,
                    'area': b['area'] * ds * ds,
                    'bbox': (x * ds, y * ds, w * ds, h * ds),
                })
        else:
            blobs = extract_foreground_blobs(
                frame, background,
                diff_thresh=blob_cfg.get('diff_thresh', 30),
                min_area=blob_cfg.get('min_area', 100),
                morph_kernel=blob_cfg.get('morph_kernel', 5),
            )

        # ---- 融合 ----
        fused = fuse_detections(
            blobs, tracked_dets,
            iou_thresh=fusion_cfg.get('iou_thresh', 0.3),
            wbf_yolo_weight=wbf_yolo_w,
            wbf_blob_weight=wbf_blob_w,
        )

        # ---- 收集轨迹 ----
        for fd in fused:
            track_id = fd.get('track_id', -1)
            if track_id == -1:
                continue

            if bbox_smoother is not None:
                fd['bbox'] = bbox_smoother.smooth(track_id, fd['bbox'])

            x1, y1, x2, y2 = fd['bbox']
            if (x2 - x1) * (y2 - y1) < min_box_area:
                continue

            remapped_id = segment_id * TRACK_ID_OFFSET + track_id

            record = {
                'frame_idx': global_idx,
                'track_id': remapped_id,
                'track_id_original': track_id,
                'segment_id': segment_id,
                'cx_px': fd['cx'],
                'cy_px': fd['cy'],
                'bbox': fd['bbox'],
                'class_id': fd.get('class_id', -1),
                'class_name': fd.get('class_name', 'unknown'),
                'confidence': fd.get('confidence', 0.0),
                'source': fd.get('source', 'tracked'),
            }

            if transforms_slice is not None and local_idx < transforms_slice.shape[0]:
                H_mat = transforms_slice[local_idx]
                pt = H_mat @ np.array([fd['cx'], fd['cy'], 1.0])
                if abs(pt[2]) > 1e-8:
                    record['cx_ortho'] = float(pt[0] / pt[2])
                    record['cy_ortho'] = float(pt[1] / pt[2])

            if 'cx_ortho' in record and damping_factor < 1.0:
                damped_cx, damped_cy = _apply_lateral_damping(
                    _track_damping_state, remapped_id,
                    record['cx_ortho'], record['cy_ortho'], global_idx,
                    damping_factor, damping_history,
                    confidence=fd.get('confidence', 1.0),
                )
                record['cx_ortho_raw'] = record['cx_ortho']
                record['cy_ortho_raw'] = record['cy_ortho']
                record['cx_ortho'] = damped_cx
                record['cy_ortho'] = damped_cy

            trajectories.append(record)

        if (local_idx + 1) % 200 == 0:
            print(f"  [seg-{segment_id}] {local_idx + 1}/{n_local} "
                  f"({(local_idx + 1) / n_local * 100:.1f}%)")

    print(f"  [seg-{segment_id}] 完成: {n_local} 帧, {len(trajectories)} 条记录")
    return trajectories


# =====================================================================
#  顺序基准
# =====================================================================

def run_sequential_baseline(
    frame_list, background, model_path, config,
    tracker_config, transforms, quality_flags,
    max_frames=2000, device=0, half=True,
):
    """对前 max_frames 帧运行相同的检测+跟踪流水线 (单进程)."""
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    subset = frame_list[:max_frames]
    n_frames = len(subset)
    print(f"[baseline] 顺序基准: {n_frames} 帧")

    model = YOLO(model_path)
    try:
        dummy = np.zeros((64, 64, 3), dtype=np.uint8)
        model.predict(source=dummy, verbose=False,
                      imgsz=config.get('yolo', {}).get('imgsz', 1280),
                      device=device)
    except Exception:
        pass

    vehicle_kalman_cfg = config.get('vehicle_kalman', {})
    if vehicle_kalman_cfg.get('enabled', False):
        install_vehicle_kalman_filter(
            std_weight_position=vehicle_kalman_cfg.get('std_weight_position', 1 / 60),
            std_weight_velocity=vehicle_kalman_cfg.get('std_weight_velocity', 1 / 800),
            ar_process_noise=vehicle_kalman_cfg.get('ar_process_noise', 1e-4),
            ar_vel_noise=vehicle_kalman_cfg.get('ar_vel_noise', 1e-7),
            h_obs_noise=vehicle_kalman_cfg.get('h_obs_noise', 1e-2),
        )

    args = IterableSimpleNamespace(
        tracker_type="bytetrack",
        track_high_thresh=tracker_config.get('track_high_thresh', 0.5),
        track_low_thresh=tracker_config.get('track_low_thresh', 0.1),
        new_track_thresh=tracker_config.get('new_track_thresh', 0.5),
        track_buffer=tracker_config.get('track_buffer', 30),
        match_thresh=tracker_config.get('match_thresh', 0.8),
        fuse_score=tracker_config.get('fuse_score', True),
    )
    tracker = BYTETracker(args=args, frame_rate=30)

    yolo_cfg = config.get('yolo', {})
    blob_cfg = config.get('blob', {})
    fusion_cfg = config.get('fusion', {})
    damp_cfg = config.get('lateral_damping', {})
    bbox_ema_cfg = config.get('bbox_ema', {})
    min_box_area = tracker_config.get('min_box_area', 100)

    bbox_smoother = EMABBoxSmoother(
        alpha=bbox_ema_cfg.get('alpha', 0.15),
        warmup=bbox_ema_cfg.get('warmup', 3),
    )
    damping_factor = damp_cfg.get('factor', 0.3)
    damping_history = damp_cfg.get('history', 5)
    _track_damping_state = {}
    wbf_yolo_w = fusion_cfg.get('wbf_yolo_weight', 0.6)
    wbf_blob_w = fusion_cfg.get('wbf_blob_weight', 0.4)
    yolo_classes = yolo_cfg.get('classes', [1, 2, 3, 5, 7])
    imgsz = yolo_cfg.get('imgsz', 1280)
    conf_thresh = yolo_cfg.get('conf_thresh', 0.3)
    iou_thresh = yolo_cfg.get('iou_thresh', 0.45)

    blob_downscale = blob_cfg.get('downscale', 2)
    if blob_downscale > 1:
        bg_small = cv2.resize(background, None,
                              fx=1.0 / blob_downscale,
                              fy=1.0 / blob_downscale,
                              interpolation=cv2.INTER_AREA)
        blob_min_area_small = max(1, blob_cfg.get('min_area', 100) // (blob_downscale ** 2))
    else:
        bg_small = background
        blob_min_area_small = blob_cfg.get('min_area', 100)

    trajectories = []

    t0 = time.time()
    for i, frame_path in enumerate(subset):
        if quality_flags is not None and i < len(quality_flags):
            if quality_flags[i] == 'unreliable':
                continue

        frame = imread_unicode(frame_path)
        if frame is None:
            continue

        try:
            results = model.predict(
                source=frame, conf=conf_thresh, iou=iou_thresh,
                classes=yolo_classes, imgsz=imgsz,
                device=device, half=half, verbose=False,
            )
            det = results[0].boxes.cpu().numpy() if results else None
        except Exception:
            det = None

        try:
            tracks = tracker.update(det) if det is not None else np.empty((0, 8))
        except Exception:
            tracks = np.empty((0, 8))

        tracked_dets = parse_tracks(tracks, model.names)

        if blob_downscale > 1:
            frame_small = cv2.resize(frame, None,
                                     fx=1.0 / blob_downscale,
                                     fy=1.0 / blob_downscale,
                                     interpolation=cv2.INTER_AREA)
            blobs_small = extract_foreground_blobs(
                frame_small, bg_small,
                diff_thresh=blob_cfg.get('diff_thresh', 30),
                min_area=blob_min_area_small,
                morph_kernel=blob_cfg.get('morph_kernel', 5),
            )
            ds = blob_downscale
            blobs = [{'cx': b['cx'] * ds, 'cy': b['cy'] * ds,
                      'area': b['area'] * ds * ds,
                      'bbox': tuple(v * ds for v in b['bbox'])}
                     for b in blobs_small]
            del frame_small
        else:
            blobs = extract_foreground_blobs(
                frame, background,
                diff_thresh=blob_cfg.get('diff_thresh', 30),
                min_area=blob_cfg.get('min_area', 100),
                morph_kernel=blob_cfg.get('morph_kernel', 5),
            )

        fused = fuse_detections(
            blobs, tracked_dets,
            iou_thresh=fusion_cfg.get('iou_thresh', 0.3),
            wbf_yolo_weight=wbf_yolo_w,
            wbf_blob_weight=wbf_blob_w,
        )

        for fd in fused:
            track_id = fd.get('track_id', -1)
            if track_id == -1:
                continue

            if bbox_smoother is not None:
                fd['bbox'] = bbox_smoother.smooth(track_id, fd['bbox'])

            x1, y1, x2, y2 = fd['bbox']
            if (x2 - x1) * (y2 - y1) < min_box_area:
                continue

            record = {
                'frame_idx': i,
                'track_id': track_id,
                'cx_px': fd['cx'],
                'cy_px': fd['cy'],
                'bbox': fd['bbox'],
                'class_id': fd.get('class_id', -1),
                'class_name': fd.get('class_name', 'unknown'),
                'confidence': fd.get('confidence', 0.0),
                'source': fd.get('source', 'tracked'),
            }

            if transforms is not None and i < transforms.shape[0]:
                H_mat = transforms[i]
                pt = H_mat @ np.array([fd['cx'], fd['cy'], 1.0])
                if abs(pt[2]) > 1e-8:
                    record['cx_ortho'] = float(pt[0] / pt[2])
                    record['cy_ortho'] = float(pt[1] / pt[2])

            if 'cx_ortho' in record and damping_factor < 1.0:
                damped_cx, damped_cy = _apply_lateral_damping(
                    _track_damping_state, track_id,
                    record['cx_ortho'], record['cy_ortho'], i,
                    damping_factor, damping_history,
                    confidence=fd.get('confidence', 1.0),
                )
                record['cx_ortho_raw'] = record['cx_ortho']
                record['cy_ortho_raw'] = record['cy_ortho']
                record['cx_ortho'] = damped_cx
                record['cy_ortho'] = damped_cy

            trajectories.append(record)

        if (i + 1) % 200 == 0:
            print(f"  [baseline] {i + 1}/{n_frames} ({(i + 1) / n_frames * 100:.1f}%)")

    elapsed = time.time() - t0
    print(f"[baseline] 完成: {n_frames} 帧, {len(trajectories)} 条记录, {elapsed:.1f}s")
    return trajectories, elapsed


# =====================================================================
#  结果合并
# =====================================================================

def merge_segment_results(all_results, overlap=0, segment_boundaries=None):
    """合并各段结果.

    Phase 1 (overlap=0): 简单拼接 + 按 (frame_idx, track_id) 排序
    Phase 2 (overlap>0): 先缝合 track ID, 再去重重叠区重复记录
    """
    merged = []
    for seg_trajs in all_results:
        merged.extend(seg_trajs)

    merged.sort(key=lambda r: (r['frame_idx'], r['track_id']))

    if overlap > 0 and segment_boundaries is not None and len(segment_boundaries) > 1:
        merged = _stitch_and_dedup(merged, overlap, segment_boundaries)
    else:
        print(f"[merge] 无重叠, 简单合并: {len(merged)} 条记录")

    return merged


def _stitch_and_dedup(trajectories, _overlap, segment_boundaries):
    """三步合并: 1) 建立 ID 映射 2) 全局重映射 3) 去重重叠区."""
    n_segs = len(segment_boundaries)

    # 提取每个段的重叠帧范围
    # segment_boundaries: [(seg_id, frame_paths, global_start, global_end), ...]
    seg_ranges = {}
    for seg_id, _, g_start, g_end in segment_boundaries:
        seg_ranges[seg_id] = (g_start, g_end)

    # ---- Step 1: 在重叠区建立 track ID 映射表 ----
    # 对每对相邻段, 收集重叠帧中匹配的 track 对
    # match_votes: {(higher_tid, lower_tid): count}
    match_votes = {}

    # 按帧分组
    frame_map = {}
    for r in trajectories:
        fi = r['frame_idx']
        if fi not in frame_map:
            frame_map[fi] = []
        frame_map[fi].append(r)

    # 对每个段边界, 找重叠帧并匹配
    for i in range(n_segs - 1):
        seg_a = i
        seg_b = i + 1
        _, _, a_start, a_end = segment_boundaries[i]
        _, _, b_start, b_end = segment_boundaries[i + 1]

        # 重叠帧范围
        ov_start = max(a_start, b_start)
        ov_end = min(a_end, b_end)

        if ov_start >= ov_end:
            continue

        for fi in range(ov_start, ov_end):
            if fi not in frame_map:
                continue
            records = frame_map[fi]
            recs_a = [r for r in records if r['segment_id'] == seg_a]
            recs_b = [r for r in records if r['segment_id'] == seg_b]

            for ra in recs_a:
                for rb in recs_b:
                    if ra.get('class_id') != rb.get('class_id'):
                        continue
                    if 'cx_ortho' not in ra or 'cx_ortho' not in rb:
                        # 回退到像素坐标
                        if 'cx_px' not in ra or 'cx_px' not in rb:
                            continue
                        dist = ((ra['cx_px'] - rb['cx_px']) ** 2
                                + (ra['cy_px'] - rb['cy_px']) ** 2) ** 0.5
                    else:
                        dist = ((ra['cx_ortho'] - rb['cx_ortho']) ** 2
                                + (ra['cy_ortho'] - rb['cy_ortho']) ** 2) ** 0.5

                    if dist < 50:
                        key = (rb['track_id'], ra['track_id'])
                        match_votes[key] = match_votes.get(key, 0) + 1

    # 从投票中选取每个 higher_tid 的最佳匹配 (票数最多的 lower_tid)
    raw_remap = {}
    candidate_counts = {}
    for (higher_tid, lower_tid), count in match_votes.items():
        if higher_tid not in candidate_counts or count > candidate_counts[higher_tid][1]:
            candidate_counts[higher_tid] = (lower_tid, count)
            raw_remap[higher_tid] = lower_tid

    # 传递映射链: A→B, B→C => A→C (取链条头部)
    def resolve(tid, visited=None):
        if visited is None:
            visited = set()
        if tid in visited:
            return tid
        visited.add(tid)
        if tid in raw_remap:
            return resolve(raw_remap[tid], visited)
        return tid

    id_remap = {}
    for tid in raw_remap:
        target = resolve(tid)
        if target != tid:
            id_remap[tid] = target

    stitched_count = len(id_remap)
    print(f"[merge] ID 映射: {stitched_count} 个 track 被缝合")

    # ---- Step 2: 全局重映射 ----
    for r in trajectories:
        if r['track_id'] in id_remap:
            r['track_id'] = id_remap[r['track_id']]

    # ---- Step 3: 去重重叠区重复记录 ----
    # 重映射后, 同一帧同一 track_id 可能有两条记录 (来自两个段), 只保留前段
    deduped = []
    for fi in sorted(frame_map.keys()):
        records = frame_map[fi]
        if len(records) <= 1:
            deduped.extend(records)
            continue

        seen = set()
        for r in records:
            key = r['track_id']
            if key in seen:
                continue
            seen.add(key)
            deduped.append(r)

    print(f"[merge] 重叠去重: {len(trajectories)} → {len(deduped)} 条记录")
    return deduped


# =====================================================================
#  缝合质量验证
# =====================================================================

def verify_stitching(trajectories, segment_boundaries, overlap):
    """验证缝合质量: 检查跨段 track 在边界处的坐标连续性."""
    if overlap <= 0 or len(segment_boundaries) <= 1:
        return {}

    # 收集每个 track 的记录, 按 frame_idx 排序
    track_records = {}
    for r in trajectories:
        tid = r['track_id']
        if tid not in track_records:
            track_records[tid] = []
        track_records[tid].append(r)

    for tid in track_records:
        track_records[tid].sort(key=lambda r: r['frame_idx'])

    # 找段边界帧
    boundary_frames = set()
    for i in range(len(segment_boundaries) - 1):
        _, _, _, end_a = segment_boundaries[i]
        _, _, start_b, _ = segment_boundaries[i + 1]
        mid = (end_a + start_b) // 2
        boundary_frames.add(mid)

    # 检查每个 track: 如果跨越了段边界, 计算边界处的位置跳跃
    jumps = []
    stitched_tracks = 0
    cross_boundary_tracks = 0
    suspicious_tracks = []

    for tid, recs in track_records.items():
        seg_ids = set(r['segment_id'] for r in recs)
        if len(seg_ids) <= 1:
            continue
        stitched_tracks += 1

        # 检查是否跨越段边界 (frame 范围跨过 boundary_frame)
        min_fi = recs[0]['frame_idx']
        max_fi = recs[-1]['frame_idx']
        crosses = any(min_fi < bf < max_fi for bf in boundary_frames)
        if not crosses:
            continue
        cross_boundary_tracks += 1

        # 在边界帧附近找位置跳跃
        for bf in boundary_frames:
            if not (min_fi < bf < max_fi):
                continue

            # 找边界前后最近的记录
            before = None
            after = None
            for r in recs:
                if r['frame_idx'] <= bf:
                    before = r
                elif after is None:
                    after = r

            if before is None or after is None:
                continue

            # 计算位置差
            coord_key = 'cx_ortho' if 'cx_ortho' in before else 'cx_px'
            if coord_key not in after:
                continue
            dx = after[coord_key] - before[coord_key]
            dy_key = 'cy_ortho' if 'cy_ortho' in before else 'cy_px'
            dy = after[dy_key] - before[dy_key]
            dist = (dx ** 2 + dy ** 2) ** 0.5
            frame_gap = after['frame_idx'] - before['frame_idx']

            # 归一化跳跃: dist / frame_gap (每帧平均移动距离)
            if frame_gap > 0:
                per_frame_dist = dist / frame_gap
            else:
                per_frame_dist = 0

            jumps.append({
                'track_id': tid,
                'boundary_frame': bf,
                'seg_before': before['segment_id'],
                'seg_after': after['segment_id'],
                'dist_px': round(dist, 1),
                'frame_gap': frame_gap,
                'per_frame_dist': round(per_frame_dist, 1),
                'class_name': before.get('class_name', '?'),
            })

            # 可疑: 归一化跳跃 > 50px/帧 (正常车辆在正射图上每帧移动 ~5-20px)
            if per_frame_dist > 50:
                suspicious_tracks.append(jumps[-1])

    result = {
        'stitched_tracks': stitched_tracks,
        'cross_boundary_tracks': cross_boundary_tracks,
        'total_boundary_jumps': len(jumps),
    }

    if jumps:
        dists = [j['dist_px'] for j in jumps]
        per_frame_dists = [j['per_frame_dist'] for j in jumps]
        result['jump_dist_mean'] = round(float(np.mean(dists)), 1)
        result['jump_dist_median'] = round(float(np.median(dists)), 1)
        result['jump_dist_max'] = round(float(np.max(dists)), 1)
        result['per_frame_dist_mean'] = round(float(np.mean(per_frame_dists)), 1)
        result['per_frame_dist_p95'] = round(float(np.percentile(per_frame_dists, 95)), 1)
        result['suspicious_stitches'] = len(suspicious_tracks)
    else:
        result['jump_dist_mean'] = 0
        result['suspicious_stitches'] = 0

    return result, suspicious_tracks


# =====================================================================
#  验证与报告
# =====================================================================

def validate_results(parallel_trajs, sequential_trajs, segment_boundaries, overlap):
    """比较并行与顺序结果, 返回指标 dict."""
    metrics = {}

    # 基本统计
    par_ids = set(r['track_id'] for r in parallel_trajs)
    seq_ids = set(r['track_id'] for r in sequential_trajs)
    metrics['parallel_detection_count'] = len(parallel_trajs)
    metrics['sequential_detection_count'] = len(sequential_trajs)
    metrics['parallel_unique_tracks'] = len(par_ids)
    metrics['sequential_unique_tracks'] = len(seq_ids)

    # 帧范围
    if sequential_trajs:
        seq_frame_range = (min(r['frame_idx'] for r in sequential_trajs),
                           max(r['frame_idx'] for r in sequential_trajs))
        metrics['sequential_frame_range'] = seq_frame_range

    # 段边界分析
    if len(segment_boundaries) > 1:
        boundary_tracks = set()
        for (_, _, start, end) in segment_boundaries:
            for r in parallel_trajs:
                fi = r['frame_idx']
                if start - 50 <= fi <= end + 50:
                    boundary_tracks.add(r['track_id'])
        metrics['boundary_zone_tracks'] = len(boundary_tracks)

    # 逐帧检测数对比 (仅比较顺序基准覆盖的帧)
    if sequential_trajs:
        seq_max = max(r['frame_idx'] for r in sequential_trajs)
        par_by_frame = {}
        seq_by_frame = {}
        for r in parallel_trajs:
            if r['frame_idx'] <= seq_max:
                par_by_frame.setdefault(r['frame_idx'], []).append(r)
        for r in sequential_trajs:
            seq_by_frame.setdefault(r['frame_idx'], []).append(r)

        common_frames = sorted(set(par_by_frame.keys()) & set(seq_by_frame.keys()))
        if common_frames:
            diffs = [len(par_by_frame.get(f, [])) - len(seq_by_frame.get(f, []))
                     for f in common_frames]
            metrics['per_frame_det_diff_mean'] = float(np.mean(diffs))
            metrics['per_frame_det_diff_std'] = float(np.std(diffs))
            metrics['common_frames_compared'] = len(common_frames)

    return metrics


def print_report(metrics, parallel_time, sequential_time, output_path,
                  stitch_info=None):
    """打印格式化报告."""
    print(f"\n{'=' * 60}")
    print(f"[report] 并行视频段处理测试报告")
    print(f"{'=' * 60}")

    print(f"\n--- 性能 ---")
    print(f"  并行处理耗时: {parallel_time:.2f}s")
    if sequential_time is not None:
        print(f"  顺序基准耗时: {sequential_time:.2f}s")
        if sequential_time > 0:
            print(f"  加速比: {sequential_time / parallel_time:.2f}x")
        print(f"  (注意: 单 GPU 上 N 个 worker 共享 GPU, 加速比 < N)")

    print(f"\n--- 检测统计 ---")
    print(f"  并行检测记录数: {metrics.get('parallel_detection_count', 'N/A')}")
    print(f"  顺序检测记录数: {metrics.get('sequential_detection_count', 'N/A')}")
    print(f"  并行唯一 track: {metrics.get('parallel_unique_tracks', 'N/A')}")
    print(f"  顺序唯一 track: {metrics.get('sequential_unique_tracks', 'N/A')}")

    if 'per_frame_det_diff_mean' in metrics:
        print(f"\n--- 逐帧对比 ---")
        print(f"  对比帧数: {metrics['common_frames_compared']}")
        print(f"  每帧检测数差 (并行-顺序): "
              f"mean={metrics['per_frame_det_diff_mean']:.2f}, "
              f"std={metrics['per_frame_det_diff_std']:.2f}")

    if stitch_info:
        print(f"\n--- 缝合质量 ---")
        print(f"  被缝合的 track: {stitch_info['stitched_tracks']}")
        print(f"  跨越段边界的 track: {stitch_info['cross_boundary_tracks']}")
        print(f"  边界跳跃统计:")
        print(f"    平均跳跃距离: {stitch_info.get('jump_dist_mean', 0):.1f} px")
        print(f"    中位数跳跃距离: {stitch_info.get('jump_dist_median', 0):.1f} px")
        print(f"    最大跳跃距离: {stitch_info.get('jump_dist_max', 0):.1f} px")
        print(f"    每帧平均移动 (归一化): {stitch_info.get('per_frame_dist_mean', 0):.1f} px/帧")
        print(f"    每帧移动 P95: {stitch_info.get('per_frame_dist_p95', 0):.1f} px/帧")
        suspicious = stitch_info.get('suspicious_stitches', 0)
        print(f"    可疑缝合 (>50px/帧): {suspicious}")
        if suspicious > 0:
            print(f"    ⚠ 有 {suspicious} 个缝合点跳跃异常, 可能拼接错误")

    if 'boundary_zone_tracks' in metrics:
        print(f"\n--- 段边界 ---")
        print(f"  边界区域 (±50帧) 活跃 track: {metrics['boundary_zone_tracks']}")

    print(f"\n--- 输出 ---")
    print(f"  轨迹文件: {output_path}")
    metrics_path = output_path.parent / 'parallel_test_metrics.json'
    print(f"  指标文件: {metrics_path}")
    print(f"{'=' * 60}")


# =====================================================================
#  配置加载
# =====================================================================

def load_config(yaml_path=None):
    """读取 video_pipeline.yaml 中 phase3 相关配置."""
    import yaml
    if yaml_path is None:
        yaml_path = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'

    if not yaml_path.exists():
        print(f"[config] 未找到 {yaml_path}, 使用默认参数")
        return {}, {}

    with open(yaml_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    phase3_cfg = cfg.get('phase3', {})
    data_cfg = cfg.get('data', {})

    is_visdrone = 'visdrone' in phase3_cfg.get('yolo_model', 'visdrone').lower()
    if is_visdrone:
        default_classes = phase3_cfg.get('yolo_classes_visdrone', [3, 4, 5, 8])
    else:
        default_classes = phase3_cfg.get('yolo_classes_coco', [1, 2, 3, 5, 7])

    config = {
        'background': {
            'sample_interval': phase3_cfg.get('bg_sample_interval', 30),
            'n_blocks': phase3_cfg.get('bg_n_blocks', 4),
        },
        'yolo': {
            'conf_thresh': phase3_cfg.get('yolo_conf_thresh', 0.3),
            'iou_thresh': phase3_cfg.get('yolo_iou_thresh', 0.45),
            'classes': phase3_cfg.get('yolo_classes', default_classes),
            'imgsz': phase3_cfg.get('yolo_imgsz', 1280),
        },
        'blob': {
            'diff_thresh': phase3_cfg.get('bg_diff_thresh', 30),
            'min_area': phase3_cfg.get('blob_min_area', 100),
            'morph_kernel': 5,
            'downscale': phase3_cfg.get('blob_downscale', 2),
        },
        'tracker': {
            'track_thresh': phase3_cfg.get('track_thresh', 0.5),
            'match_thresh': phase3_cfg.get('match_thresh', 0.8),
            'track_buffer': phase3_cfg.get('track_buffer', 30),
            'min_box_area': phase3_cfg.get('min_box_area', 100),
        },
        'fusion': {
            'iou_thresh': phase3_cfg.get('fusion_iou_thresh', 0.3),
            'wbf_yolo_weight': phase3_cfg.get('fusion_wbf_yolo_weight', 0.6),
            'wbf_blob_weight': phase3_cfg.get('fusion_wbf_blob_weight', 0.4),
        },
        'lateral_damping': {
            'factor': phase3_cfg.get('lateral_damping_factor', 0.3),
            'history': phase3_cfg.get('lateral_damping_history', 5),
        },
        'vehicle_kalman': phase3_cfg.get('vehicle_kalman', {}),
        'bbox_ema': phase3_cfg.get('bbox_ema', {}),
    }

    return config, data_cfg


# =====================================================================
#  main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="并行视频段处理可行性测试",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python test_parallel_video.py --max-frames 2000 --n-segments 4
  python test_parallel_video.py --max-frames 2000 --n-segments 4 --overlap 30
  python test_parallel_video.py --skip-sequential --max-frames 5000
        """,
    )
    parser.add_argument('--video-name', type=str, default='DJI_0744 copy',
                        help='视频目录名 (默认 "DJI_0744 copy")')
    parser.add_argument('--n-segments', type=int, default=4,
                        help='分段数 (默认 4)')
    parser.add_argument('--overlap', type=int, default=10,
                        help='段间重叠帧数 (默认 0)')
    parser.add_argument('--max-frames', type=int, default=2000,
                        help='测试用最大帧数 (默认 2000)')
    parser.add_argument('--n-workers', type=int, default=4,
                        help='并发 worker 数 (默认 4)')
    parser.add_argument('--bg-mode', type=str, default='shared',
                        choices=['shared', 'per_segment'],
                        help='背景模型模式 (默认 shared)')
    parser.add_argument('--skip-sequential', action='store_true',
                        help='跳过顺序基准测试')
    parser.add_argument('--device', type=int, default=0,
                        help='GPU 设备 ID (默认 0)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出路径 (默认自动推导)')
    args = parser.parse_args()

    # ---- 配置 ----
    config, data_cfg = load_config()
    base_dir = Path(data_cfg.get('output_dir', 'outputs/vedio'))
    if not base_dir.is_absolute():
        base_dir = Path(__file__).resolve().parents[2] / base_dir

    video_name = args.video_name
    frames_dir = base_dir / video_name / 'undistorted_mask'
    transforms_path = base_dir / video_name / 'frame_transforms.npy'
    output_path = Path(args.output) if args.output else base_dir / video_name / 'parallel_test_results.npy'

    print(f"[main] 视频名称:   {video_name}")
    print(f"[main] 帧目录:     {frames_dir}")
    print(f"[main] transforms: {transforms_path}")
    print(f"[main] 分段数:     {args.n_segments}")
    print(f"[main] 重叠帧:     {args.overlap}")
    print(f"[main] 最大帧数:   {args.max_frames}")
    print(f"[main] worker数:   {args.n_workers}")
    print(f"[main] 输出:       {output_path}")

    # ---- 收集帧 ----
    frame_list = _collect_video_frames(frames_dir)
    if not frame_list:
        print(f"[main] 错误: 帧目录中无图像文件: {frames_dir}")
        return

    total_frames = len(frame_list)
    if args.max_frames < total_frames:
        frame_list = frame_list[:args.max_frames]
        print(f"[main] 截取前 {args.max_frames}/{total_frames} 帧用于测试")
    else:
        print(f"[main] 共 {total_frames} 帧")

    # ---- 加载 transforms ----
    transforms = None
    quality_flags = None
    if transforms_path.exists():
        transforms = np.load(str(transforms_path))
        print(f"[main] transforms: shape={transforms.shape}")

        corrected = transforms_path.with_name(transforms_path.stem + '_corrected.npy')
        if corrected.exists():
            print(f"[main] 使用 corrected transforms: {corrected}")
            transforms = np.load(str(corrected))

        meta_path = transforms_path.parent / 'frame_transforms_meta.json'
        if meta_path.exists():
            with open(str(meta_path), 'r', encoding='utf-8') as f:
                meta = json.load(f)
            quality_flags = meta.get('quality_flags', None)
            if quality_flags:
                print(f"[main] quality_flags: {len(quality_flags)} 条")
    else:
        print(f"[main] transforms 不存在, 仅输出帧像素坐标")

    # ---- 解析 YOLO 模型路径 ----
    import yaml
    yaml_path = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'
    if yaml_path.exists():
        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg_yaml = yaml.safe_load(f)
        phase3_cfg = cfg_yaml.get('phase3', {})
    else:
        phase3_cfg = {}

    yolo_model = phase3_cfg.get('yolo_model', 'yolov8s-visdrone')
    yolo_model = _resolve_yolo_model(yolo_model)
    print(f"[main] YOLO 模型: {yolo_model}")

    # ---- 构建背景 ----
    print("[main] 构建背景模型...")
    bg_cfg = config.get('background', {})
    background = build_background_unicode(
        frames_dir,
        sample_interval=bg_cfg.get('sample_interval', 30),
        n_blocks=bg_cfg.get('n_blocks', 4),
    )
    print(f"[main] 背景模型: {background.shape}")

    # ---- 初始化 tracker 配置 ----
    tracker_cfg = config.get('tracker', {})
    tracker_config = init_tracker(
        track_thresh=tracker_cfg.get('track_thresh', 0.5),
        track_buffer=tracker_cfg.get('track_buffer', 30),
        match_thresh=tracker_cfg.get('match_thresh', 0.8),
        min_box_area=tracker_cfg.get('min_box_area', 100),
    )

    # ---- 分段 ----
    segments = split_frames_into_segments(frame_list, args.n_segments, args.overlap)
    for seg_id, seg_frames, g_start, g_end in segments:
        print(f"  段 {seg_id}: 帧 {g_start}-{g_end} ({len(seg_frames)} 帧)")

    # ================================================================
    #  并行处理
    # ================================================================
    print(f"\n{'=' * 60}")
    print(f"[main] 开始并行处理 ({args.n_workers} workers)...")
    print(f"{'=' * 60}")

    t_parallel_start = time.time()
    all_results = [None] * args.n_segments

    with ProcessPoolExecutor(max_workers=args.n_workers) as executor:
        futures = {}
        for seg_id, seg_frames, g_start, g_end in segments:
            t_slice = transforms[g_start:g_end] if transforms is not None else None
            qf_slice = (quality_flags[g_start:g_end]
                        if quality_flags is not None else None)

            if args.bg_mode == 'per_segment':
                bg_arg = None  # worker 内部构建
            else:
                bg_arg = background

            future = executor.submit(
                process_segment,
                seg_id, seg_frames, g_start,
                bg_arg, yolo_model, config, tracker_config,
                t_slice, qf_slice,
                args.device,
            )
            futures[future] = seg_id

        for future in as_completed(futures):
            seg_id = futures[future]
            try:
                result = future.result()
                all_results[seg_id] = result
                print(f"[main] 段 {seg_id} 完成: {len(result)} 条记录")
            except Exception as e:
                print(f"[main] 段 {seg_id} 失败: {e}")
                import traceback
                traceback.print_exc()
                all_results[seg_id] = []

    t_parallel = time.time() - t_parallel_start

    # ---- 合并 ----
    segment_boundaries = [(seg_id, seg_frames, g_start, g_end) for seg_id, seg_frames, g_start, g_end in segments]
    merged = merge_segment_results(all_results, args.overlap, segment_boundaries)

    print(f"\n[main] 并行处理完成: {t_parallel:.2f}s, {len(merged)} 条记录")

    # ================================================================
    #  顺序基准
    # ================================================================
    sequential_trajs = []
    sequential_time = None

    if not args.skip_sequential:
        print(f"\n{'=' * 60}")
        print(f"[main] 开始顺序基准测试...")
        print(f"{'=' * 60}")

        sequential_trajs, sequential_time = run_sequential_baseline(
            frame_list, background, yolo_model, config,
            tracker_config, transforms, quality_flags,
            max_frames=args.max_frames, device=args.device,
        )
    else:
        print(f"[main] 跳过顺序基准测试 (--skip-sequential)")

    # ================================================================
    #  验证与报告
    # ================================================================
    stitch_info = None
    if args.overlap > 0:
        print(f"\n[main] 验证缝合质量...")
        stitch_result = verify_stitching(merged, segment_boundaries, args.overlap)
        if stitch_result and isinstance(stitch_result, tuple):
            stitch_info, suspicious = stitch_result
            metrics['stitch_quality'] = stitch_info
            if suspicious:
                print(f"  可疑缝合 ({len(suspicious)} 个):")
                for s in suspicious[:10]:
                    print(f"    track {s['track_id']} @ 帧{s['boundary_frame']}: "
                          f"跳跃 {s['dist_px']}px / {s['frame_gap']}帧 "
                          f"= {s['per_frame_dist']}px/帧 ({s['class_name']})")
                if len(suspicious) > 10:
                    print(f"    ... 共 {len(suspicious)} 个")

    metrics = validate_results(merged, sequential_trajs, segment_boundaries, args.overlap)
    metrics['parallel_time_sec'] = t_parallel
    if sequential_time is not None:
        metrics['sequential_time_sec'] = sequential_time
        if sequential_time > 0:
            metrics['speedup_ratio'] = sequential_time / t_parallel

    print_report(metrics, t_parallel, sequential_time, output_path,
                 stitch_info=stitch_info)

    # ---- 保存 ----
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(output_path), merged)
    print(f"\n[main] 轨迹已保存: {output_path} ({len(merged)} 条记录)")

    metrics_path = output_path.parent / 'parallel_test_metrics.json'
    with open(str(metrics_path), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"[main] 指标已保存: {metrics_path}")


if __name__ == '__main__':
    main()

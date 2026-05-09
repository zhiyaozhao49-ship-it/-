# -*- coding: utf-8 -*-
"""
phase3_detect_track.py
Phase 3: 车辆检测与跟踪模块
    背景建模 (分块中位数法)、YOLOv8 检测、前景 blob 提取、
    检测融合、ByteTrack 多目标跟踪

对应文档: src/vedio/VEDIO_README.md 第 12 节
"""

import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import json
from pathlib import Path

import numpy as np
import cv2
import yaml

try:
    from .track_smoothing import EMABBoxSmoother, install_vehicle_kalman_filter
except ImportError:
    from track_smoothing import EMABBoxSmoother, install_vehicle_kalman_filter


def _collect_video_frames(frames_dir):
    """收集帧目录中的视频帧，排除非数字命名的辅助图像（如掩膜、背景等）。

    仅保留文件名主干为纯数字的图像文件（如 000001.jpg, 008337.jpg）。
    """
    frames_dir = Path(frames_dir)
    result = []
    for ext in ('*.png', '*.jpg', '*.bmp'):
        for p in sorted(frames_dir.glob(ext)):
            if p.stem.isdigit():
                result.append(p)
    return sorted(result)


# =====================================================================
#  1. 背景建模 (分块中位数法)
# =====================================================================

def build_background_model(frames_dir, sample_interval=30, n_blocks=4,
                           max_frames=None, n_workers=4):
    """
    内存高效的分块中位数背景建模.

    优化策略:
      - 每帧只读取一次, 分发给所有块 (I/O 减少到 1/n_blocks^2)
      - 多线程并行读取帧 (cv2.imread 为 I/O bound, 线程池加速磁盘读取)

    Memory: ~n_samples * block_h * block_w * 3 * n_blocks^2 bytes
    For 4K (3840x2160), 4x4 blocks, 100 samples: ~2.4 GB

    Parameters
    ----------
    frames_dir      : str or Path    去畸变+对齐后的帧目录 (PNG 序列)
    sample_interval : int            采样间隔 (每隔多少帧取一帧, 默认 30)
    n_blocks        : int            分块数量 (每维, 默认 4, 即 4x4=16 块)
    max_frames      : int or None    最多处理的帧数 (None=全部)
    n_workers       : int            并行读取线程数 (默认 4, 设 1 禁用并行)

    Returns
    -------
    background : (H, W, 3) uint8    背景图像
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    frames_dir = Path(frames_dir)
    if not frames_dir.exists() or not frames_dir.is_dir():
        raise FileNotFoundError(f"[bg_model] 帧目录不存在: {frames_dir}")

    # 收集帧路径
    frame_list = _collect_video_frames(frames_dir)
    if not frame_list:
        raise RuntimeError(f"[bg_model] 帧目录中无图像文件: {frames_dir}")

    if max_frames is not None:
        frame_list = frame_list[:max_frames]

    # 均匀采样
    sample_indices = list(range(0, len(frame_list), sample_interval))
    sample_paths = [frame_list[i] for i in sample_indices]
    n_samples = len(sample_paths)

    print(f"[bg_model] 总帧数: {len(frame_list)}, 采样: {n_samples} 帧 "
          f"(间隔={sample_interval})")

    if n_samples < 3:
        raise RuntimeError(
            f"[bg_model] 采样帧数过少 ({n_samples}), 无法可靠估计背景. "
            f"请减小 sample_interval 或检查帧目录"
        )

    # 读取第一帧获取尺寸
    first_frame = cv2.imread(str(sample_paths[0]), cv2.IMREAD_COLOR)
    if first_frame is None:
        raise RuntimeError(f"[bg_model] 无法读取帧: {sample_paths[0]}")
    H, W = first_frame.shape[:2]
    del first_frame

    print(f"[bg_model] 帧尺寸: {W}x{H}, 分块: {n_blocks}x{n_blocks}, "
          f"线程: {n_workers}")

    # 预计算所有块的边界
    block_h = H // n_blocks
    block_w = W // n_blocks
    block_bounds = []
    for by in range(n_blocks):
        for bx in range(n_blocks):
            y0 = by * block_h
            y1 = (by + 1) * block_h if by < n_blocks - 1 else H
            x0 = bx * block_w
            x1 = (bx + 1) * block_w if bx < n_blocks - 1 else W
            block_bounds.append((by, bx, y0, y1, x0, x1))

    # 初始化每个块的累加器
    block_stacks = {key: [] for key in block_bounds}

    # ---- Step 1: 并行加载帧, 每帧只读一次 ----
    def _read_frame(path):
        return cv2.imread(str(path), cv2.IMREAD_COLOR)

    n_total_blocks = n_blocks * n_blocks
    report_interval = max(1, n_samples // 20)

    if n_workers > 1 and n_samples > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_read_frame, sp): idx
                       for idx, sp in enumerate(sample_paths)}
            done_count = 0
            for fut in as_completed(futures):
                frame = fut.result()
                if frame is not None:
                    for key in block_bounds:
                        _, _, y0, y1, x0, x1 = key
                        block_stacks[key].append(
                            frame[y0:y1, x0:x1].copy()
                        )
                    del frame
                done_count += 1
                if done_count % report_interval == 0:
                    print(f"[bg_model] 加载帧: {done_count}/{n_samples} "
                          f"({done_count * 100.0 / n_samples:.0f}%)")
    else:
        for count, sp in enumerate(sample_paths):
            frame = cv2.imread(str(sp), cv2.IMREAD_COLOR)
            if frame is not None:
                for key in block_bounds:
                    _, _, y0, y1, x0, x1 = key
                    block_stacks[key].append(
                        frame[y0:y1, x0:x1].copy()
                    )
                del frame
            if (count + 1) % report_interval == 0:
                print(f"[bg_model] 加载帧: {count + 1}/{n_samples} "
                      f"({(count + 1) * 100.0 / n_samples:.0f}%)")

    print(f"[bg_model] 帧加载完成, 开始计算中位数...")

    # ---- Step 2: 逐块计算中位数 ----
    background = np.zeros((H, W, 3), dtype=np.uint8)

    for block_idx, key in enumerate(block_bounds):
        by, bx, y0, y1, x0, x1 = key
        stack = block_stacks[key]

        if not stack:
            print(f"[bg_model] 警告: 块 ({by},{bx}) 无有效帧, 填零")
            continue

        arr = np.stack(stack, axis=0)  # (N, bh, bw, 3)
        background[y0:y1, x0:x1] = np.median(arr, axis=0).astype(np.uint8)
        block_stacks[key] = None  # 释放内存

        if (block_idx + 1) % max(1, n_total_blocks // 8) == 0:
            print(f"[bg_model] 中位数: {block_idx + 1}/{n_total_blocks} 块")

    print(f"[bg_model] 背景建模完成: {W}x{H}")
    assert background.shape == (H, W, 3)
    return background


# =====================================================================
#  2. 前景 blob 提取
# =====================================================================

def extract_foreground_blobs(frame, background, diff_thresh=30,
                             min_area=100, morph_kernel=5):
    """
    背景减除提取前景连通域 (blob).

    流程: 绝对差分 → 阈值化 → 形态学开/闭运算 → 连通域分析 → 面积滤波

    Parameters
    ----------
    frame       : (H, W, 3) uint8      当前帧
    background  : (H, W, 3) uint8      背景图
    diff_thresh : int                   差分阈值 (0-255, 默认 30)
    min_area    : int                   最小连通域面积 (像素^2, 默认 100)
    morph_kernel: int                   形态学核大小 (奇数, 默认 5)

    Returns
    -------
    blobs : list of dict
        每个元素: {'cx': float, 'cy': float, 'area': int,
                   'bbox': (x, y, w, h)}
    """
    assert frame.shape == background.shape, (
        f"[fg_blob] 帧和背景尺寸不匹配: {frame.shape} vs {background.shape}"
    )

    # 绝对差分 → 灰度
    diff = cv2.absdiff(frame, background)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # 阈值化
    _, mask = cv2.threshold(gray_diff, diff_thresh, 255, cv2.THRESH_BINARY)

    # 形态学核
    ksize = morph_kernel
    if ksize % 2 == 0:
        ksize += 1  # 确保奇数
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    # 开运算 (去噪点)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 闭运算 (填充空洞)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 连通域分析
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    # 收集 blob (跳过 label=0 背景)
    blobs = []
    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[i, 0])
        cy = float(centroids[i, 1])

        blobs.append({
            'cx': cx,
            'cy': cy,
            'area': area,
            'bbox': (x, y, w, h),
        })

    return blobs


# =====================================================================
#  3. YOLOv8 检测
# =====================================================================

def _resolve_yolo_model(model_path):
    """解析 YOLO 模型路径，支持 TensorRT 引擎透传与缓存。

    优化策略:
      - .engine 文件: 直接返回，绕过任何转换逻辑
      - .pt 文件: 检查同目录下是否存在同名 .engine，若存在则返回 .engine 路径
      - visdrone 关键字: 从 HuggingFace 下载 .pt，并检查缓存的 .engine
    """
    model_path = str(model_path)

    if model_path.lower().endswith('.engine'):
        return model_path

    if model_path.lower().endswith('.pt'):
        engine_path = model_path.replace('.pt', '.engine')
        if Path(engine_path).exists():
            print(f"[yolo] 检测到已有 TensorRT 引擎: {engine_path}")
            return engine_path
        return model_path

    if 'visdrone' not in model_path.lower():
        return model_path

    import os
    os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

    size_map = {
        'yolov8n-visdrone': 'mshamrai/yolov8n-visdrone',
        'yolov8s-visdrone': 'mshamrai/yolov8s-visdrone',
        'yolov8m-visdrone': 'mshamrai/yolov8m-visdrone',
        'yolov8l-visdrone': 'mshamrai/yolov8l-visdrone',
        'yolov8x-visdrone': 'mshamrai/yolov8x-visdrone',
    }
    key = model_path.lower().replace('.pt', '').replace('_', '-')
    repo = size_map.get(key, 'mshamrai/yolov8s-visdrone')

    from huggingface_hub import hf_hub_download
    pt_path = hf_hub_download(repo_id=repo, filename='best.pt')
    print(f"[yolo] VisDrone 模型已下载: {pt_path}")

    engine_path = pt_path.replace('.pt', '.engine')
    if Path(engine_path).exists():
        print(f"[yolo] 检测到已有 TensorRT 引擎: {engine_path}")
        return engine_path

    return pt_path


def run_yolo_detection(frame, model_path='yolov8n.pt', conf_thresh=0.3,
                       iou_thresh=0.45, classes=None):
    """
    使用 YOLOv8 进行目标检测.

    延迟导入 ultralytics, 首次调用时加载模型.

    Parameters
    ----------
    frame       : (H, W, 3) uint8      BGR 图像
    model_path  : str                   YOLO 模型权重路径 (默认 'yolov8n.pt')
                  支持 'yolov8s-visdrone' 等关键字自动下载 VisDrone 权重
    conf_thresh : float                 置信度阈值 (默认 0.3)
    iou_thresh  : float                 NMS IoU 阈值 (默认 0.45)
    classes     : list or None          过滤的类别 ID 列表
                  VisDrone 车辆: [3,4,5,8] (car, van, truck, bus)
                  COCO 车辆: [1,2,3,5,7]

    Returns
    -------
    detections : list of dict
        每个元素: {'bbox': [x1, y1, x2, y2], 'class_id': int,
                   'class_name': str, 'confidence': float}
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[yolo] 错误: ultralytics 未安装")
        print("[yolo] 请执行: pip install ultralytics")
        return []

    # 模型缓存 (挂到函数属性上, 避免重复加载)
    if not hasattr(run_yolo_detection, '_model_cache'):
        run_yolo_detection._model_cache = {}

    cache = run_yolo_detection._model_cache
    if model_path not in cache:
        resolved = _resolve_yolo_model(model_path)
        print(f"[yolo] 加载模型: {model_path} -> {resolved}")
        try:
            cache[model_path] = YOLO(resolved, device='cuda:0')
        except Exception as e:
            print(f"[yolo] 模型加载失败: {e}")
            return []

    model = cache[model_path]

    # 推理
    try:
        results = model.predict(
            source=frame,
            conf=conf_thresh,
            iou=iou_thresh,
            classes=classes,
            verbose=False,
        )
    except Exception as e:
        print(f"[yolo] 推理失败: {e}")
        return []

    # 解析结果
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            cls_name = model.names.get(cls_id, f"class_{cls_id}")

            detections.append({
                'bbox': [float(xyxy[0]), float(xyxy[1]),
                         float(xyxy[2]), float(xyxy[3])],
                'class_id': cls_id,
                'class_name': cls_name,
                'confidence': conf,
            })

    return detections


# =====================================================================
#  4. IoU 计算
# =====================================================================

def compute_iou(box1, box2):
    """
    计算两个边界框的 IoU (交并比).

    Parameters
    ----------
    box1 : [x1, y1, x2, y2]   格式: 左上角 + 右下角
    box2 : [x1, y1, x2, y2]

    Returns
    -------
    iou : float   交并比, 范围 [0.0, 1.0]
    """
    # 交集区域
    ix1 = max(box1[0], box2[0])
    iy1 = max(box1[1], box2[1])
    ix2 = min(box1[2], box2[2])
    iy2 = min(box1[3], box2[3])

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h

    # 各自面积
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union_area = area1 + area2 - inter_area
    if union_area <= 0:
        return 0.0

    return inter_area / union_area


# =====================================================================
#  5. 检测融合
# =====================================================================

def fuse_detections(blobs, yolo_dets, iou_thresh=0.3,
                    wbf_yolo_weight=0.6, wbf_blob_weight=0.4):
    """
    融合背景减除 blob 与 YOLO 检测结果 (WBF 加权融合).

    融合策略:
      - 位置 → blob 质心 (精度高)
      - bbox → WBF 加权平均 (YOLO + blob 各自权重, 减少框边缘跳动)
      - 类别 → YOLO 检测框 (能分类)
      - 互相校验 → 减少漏检和误检

    Parameters
    ----------
    blobs           : list of dict   前景 blob (extract_foreground_blobs 输出)
    yolo_dets       : list of dict   YOLO 检测 (run_yolo_detection 输出)
    iou_thresh      : float          IoU 匹配阈值 (默认 0.3)
    wbf_yolo_weight : float          WBF 中 YOLO bbox 的权重 (默认 0.6)
    wbf_blob_weight : float          WBF 中 blob bbox 的权重 (默认 0.4)

    Returns
    -------
    fused : list of dict
        每个元素: {'cx', 'cy', 'bbox', 'class_id', 'class_name',
                   'confidence', 'source'}
        source 取值: 'fused', 'yolo_only', 'bg_only'
    """
    fused = []
    matched_blob_indices = set()

    # 将 blob bbox 转为 [x1,y1,x2,y2] 格式
    blob_boxes = []
    for b in blobs:
        x, y, w, h = b['bbox']
        blob_boxes.append([x, y, x + w, y + h])

    # 对每个 YOLO 检测, 找最佳匹配 blob
    for yolo_det in yolo_dets:
        yolo_box = yolo_det['bbox']  # [x1, y1, x2, y2]
        best_iou = 0.0
        best_blob_idx = -1

        for bi, blob_box in enumerate(blob_boxes):
            iou = compute_iou(yolo_box, blob_box)
            if iou > best_iou:
                best_iou = iou
                best_blob_idx = bi

        if best_iou > iou_thresh and best_blob_idx >= 0:
            # 匹配成功: WBF 加权融合 bbox, blob 质心定位
            b = blobs[best_blob_idx]
            matched_blob_indices.add(best_blob_idx)

            blob_box = blob_boxes[best_blob_idx]
            wy, wb = wbf_yolo_weight, wbf_blob_weight
            fused_bbox = [
                wy * yolo_box[0] + wb * blob_box[0],
                wy * yolo_box[1] + wb * blob_box[1],
                wy * yolo_box[2] + wb * blob_box[2],
                wy * yolo_box[3] + wb * blob_box[3],
            ]

            item = {
                'cx': b['cx'],
                'cy': b['cy'],
                'bbox': fused_bbox,
                'class_id': yolo_det['class_id'],
                'class_name': yolo_det['class_name'],
                'confidence': yolo_det['confidence'],
                'source': 'fused',
            }
        else:
            # YOLO 无匹配 blob: 用 YOLO bbox 中心
            x1, y1, x2, y2 = yolo_det['bbox']
            item = {
                'cx': (x1 + x2) / 2.0,
                'cy': (y1 + y2) / 2.0,
                'bbox': yolo_det['bbox'],
                'class_id': yolo_det['class_id'],
                'class_name': yolo_det['class_name'],
                'confidence': yolo_det['confidence'],
                'source': 'yolo_only',
            }

        # 透传 track_id (来自 model.track())
        if 'track_id' in yolo_det:
            item['track_id'] = yolo_det['track_id']
        fused.append(item)

    # 未匹配的 blob (可能 YOLO 漏检)
    for bi, b in enumerate(blobs):
        if bi not in matched_blob_indices:
            x, y, w, h = b['bbox']
            fused.append({
                'cx': b['cx'],
                'cy': b['cy'],
                'bbox': [x, y, x + w, y + h],
                'class_id': -1,
                'class_name': 'unknown',
                'confidence': 0.0,
                'source': 'bg_only',
            })

    return fused


# =====================================================================
#  5.5 行车方向感知横向阻尼
# =====================================================================

def _apply_lateral_damping(state, track_id, cx, cy, frame_idx,
                           damping_factor=0.3, history_len=5,
                           confidence=1.0):
    """
    对检测位置施加行车方向感知的横向阻尼, 减少非行车方向位置跳变.

    算法:
      1. 从轨迹历史 (平滑后) 估计行车方向 θ
      2. 预测位置 = 上一步位置 + 速度 × dt
      3. 将检测偏差 (detection - prediction) 分解为纵向/横向
      4. 横向分量 × adaptive_factor (阻尼, 低置信度时更强)
      5. 重组得到平滑位置

    ★ 调参位置: configs/video_pipeline.yaml → phase3
      - lateral_damping_factor: 横向阻尼系数 (0=完全消除, 1=无阻尼, 推荐 0.2~0.5)
      - lateral_damping_history: 估计行车方向的历史帧数 (推荐 3~8)

    Parameters
    ----------
    state         : dict  {track_id: [(cx, cy, frame_idx), ...]}  存平滑后位置
    track_id      : int
    cx, cy        : float  当前帧检测位置 (正射图像素坐标)
    frame_idx     : int
    damping_factor: float  横向阻尼系数 (0=完全消除, 1=无阻尼)
    history_len   : int    估计行车方向的历史帧数

    Returns
    -------
    smoothed_cx, smoothed_cy : float  阻尼后的位置
    """
    if track_id not in state:
        state[track_id] = []
    state[track_id].append((cx, cy, frame_idx))

    pts = state[track_id]
    n = len(pts)

    # 限制状态长度
    max_keep = history_len + 10
    if n > max_keep:
        state[track_id] = pts[-max_keep:]
        pts = state[track_id]
        n = len(pts)

    # 不足 3 帧, 无法估计方向
    if n < 3:
        return cx, cy

    # ---- 估计行车方向 (最近 history_len 帧的平均速度方向) ----
    use = min(history_len, n - 1)
    recent = pts[-(use + 1):]

    vx_sum, vy_sum = 0.0, 0.0
    count = 0
    for j in range(1, len(recent)):
        pcx, pcy, pfi = recent[j - 1]
        ccx, ccy, cfi = recent[j]
        dt = cfi - pfi
        if dt > 0:
            vx_sum += (ccx - pcx) / dt
            vy_sum += (ccy - pcy) / dt
            count += 1

    if count == 0:
        return cx, cy

    vx_avg = vx_sum / count
    vy_avg = vy_sum / count
    speed = np.sqrt(vx_avg ** 2 + vy_avg ** 2)

    # 速度过低, 无法确定方向
    if speed < 1e-6:
        return cx, cy

    # 行车方向单位向量
    dx = vx_avg / speed
    dy = vy_avg / speed
    # 横向单位向量 (垂直于行车方向)
    perp_x = -dy
    perp_y = dx

    # ---- 预测位置: prev + velocity × dt ----
    prev_cx, prev_cy, prev_fi = pts[-2]
    dt = frame_idx - prev_fi
    if dt <= 0:
        dt = 1

    pred_cx = prev_cx + vx_avg * dt
    pred_cy = prev_cy + vy_avg * dt

    # ---- 偏差分解: 纵向 / 横向 ----
    err_x = cx - pred_cx
    err_y = cy - pred_cy
    along = err_x * dx + err_y * dy          # 纵向偏差 (沿行车方向)
    cross = err_x * perp_x + err_y * perp_y  # 横向偏差 (垂直行车方向)

    # ---- 横向阻尼 (置信度自适应: 低置信度→更强阻尼) ----
    adaptive_factor = damping_factor * (0.3 + 0.7 * max(0.0, min(1.0, confidence)))
    cross_damped = cross * adaptive_factor

    # ---- 重组平滑位置 ----
    smooth_cx = pred_cx + along * dx + cross_damped * perp_x
    smooth_cy = pred_cy + along * dy + cross_damped * perp_y

    # 更新状态为平滑后位置 (下一次估计方向用平滑值, 避免误差累积)
    state[track_id][-1] = (smooth_cx, smooth_cy, frame_idx)

    return smooth_cx, smooth_cy


# =====================================================================
#  6. 多目标跟踪 (ultralytics 内置 ByteTrack)
# =====================================================================

def init_tracker(tracker_type='bytetrack', track_thresh=0.5,
                 track_buffer=30, match_thresh=0.8,
                 min_box_area=100, frame_rate=30):
    """
    构建 ultralytics 内置跟踪器配置.

    使用 ultralytics 的 model.track() 内置 ByteTrack/BoT-SORT,
    无需安装额外的 bytetrack 库.

    Parameters
    ----------
    tracker_type  : str     跟踪器类型: 'bytetrack' 或 'botsort'
    track_thresh  : float   高置信度检测阈值 (默认 0.5)
    track_buffer  : int     最大丢失帧数 (默认 30)
    match_thresh  : float   IoU 匹配阈值 (默认 0.8)
    min_box_area  : int     最小检测框面积 (默认 100)
    frame_rate    : int     帧率 (默认 30)

    Returns
    -------
    tracker_config : dict   跟踪器配置 (传给 run_yolo_tracking)
    """
    tracker_config = {
        'tracker_type': tracker_type,
        'track_high_thresh': track_thresh,
        'track_low_thresh': 0.1,
        'new_track_thresh': track_thresh,
        'track_buffer': track_buffer,
        'match_thresh': match_thresh,
        'min_box_area': min_box_area,
        'frame_rate': frame_rate,
        'fuse_score': True,
    }
    print(f"[tracker] ultralytics 内置 {tracker_type} 配置完成 "
          f"(thresh={track_thresh}, buffer={track_buffer})")
    return tracker_config


def _tracker_config_to_yaml(tracker_config):
    """将跟踪器配置 dict 写入临时 yaml 文件 (带缓存, 同一配置只写一次)."""
    if not hasattr(_tracker_config_to_yaml, '_cache'):
        _tracker_config_to_yaml._cache = {}

    # 可哈希的 key
    key = tuple(sorted(
        (k, v) for k, v in tracker_config.items()
        if k in ('tracker_type', 'track_high_thresh', 'track_low_thresh',
                 'new_track_thresh', 'track_buffer', 'match_thresh',
                 'fuse_score')
    ))
    if key in _tracker_config_to_yaml._cache:
        return _tracker_config_to_yaml._cache[key]

    import tempfile
    cfg = {
        'tracker_type': tracker_config.get('tracker_type', 'bytetrack'),
        'track_high_thresh': tracker_config['track_high_thresh'],
        'track_low_thresh': tracker_config.get('track_low_thresh', 0.1),
        'new_track_thresh': tracker_config['new_track_thresh'],
        'track_buffer': tracker_config['track_buffer'],
        'match_thresh': tracker_config['match_thresh'],
        'fuse_score': tracker_config.get('fuse_score', True),
    }

    tmp = tempfile.NamedTemporaryFile(
        mode='w', suffix='.yaml', delete=False,
        prefix=f"tracker_{cfg['tracker_type']}_"
    )
    yaml.dump(cfg, tmp, default_flow_style=False)
    tmp.close()

    _tracker_config_to_yaml._cache[key] = tmp.name
    print(f"[track] 跟踪器配置已写入: {tmp.name}")
    return tmp.name


def run_yolo_tracking(frame, model_path='yolov8n.pt', tracker_config=None,
                      conf_thresh=0.3, iou_thresh=0.45, classes=None,
                      imgsz=1280):
    """
    使用 ultralytics model.track() 同时完成检测和跟踪.

    跟踪器状态由 ultralytics 内部通过 persist=True 自动维护,
    无需手动管理跟踪器状态.

    Parameters
    ----------
    frame          : (H, W, 3) uint8  BGR 图像
    model_path     : str              YOLO 模型权重路径
    tracker_config : dict or None     init_tracker 返回的配置
    conf_thresh    : float            置信度阈值
    iou_thresh     : float            NMS IoU 阈值
    classes        : list or None     过滤的 COCO 类别 ID 列表

    Returns
    -------
    detections : list of dict
        每个元素: {'bbox': [x1,y1,x2,y2], 'class_id': int,
                   'class_name': str, 'confidence': float,
                   'track_id': int}
        track_id == -1 表示未关联到轨迹.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[track] 错误: ultralytics 未安装")
        return []

    # 模型缓存
    if not hasattr(run_yolo_tracking, '_model_cache'):
        run_yolo_tracking._model_cache = {}

    cache = run_yolo_tracking._model_cache
    if model_path not in cache:
        resolved = _resolve_yolo_model(model_path)
        print(f"[track] 加载模型: {model_path} -> {resolved}")
        try:
            cache[model_path] = YOLO(resolved)
        except Exception as e:
            print(f"[track] 模型加载失败: {e}")
            return []

    model = cache[model_path]

    # 将配置 dict 转为 yaml 文件路径 (ultralytics 只接受 yaml 路径)
    if tracker_config is not None:
        tracker_yaml = _tracker_config_to_yaml(tracker_config)
    else:
        tracker_yaml = 'bytetrack.yaml'

    # 调用 model.track(): 检测 + 跟踪一步完成
    try:
        results = model.track(
            source=frame,
            persist=True,
            conf=conf_thresh,
            iou=iou_thresh,
            classes=classes,
            imgsz=imgsz,
            verbose=False,
            tracker=tracker_yaml,
        )
    except Exception as e:
        print(f"[track] 跟踪失败: {e}")
        return []

    # 解析结果 (含 track_id)
    detections = []

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        ids = boxes.id
        for j in range(len(boxes)):
            xyxy = boxes[j].xyxy[0].cpu().numpy()
            cls_id = int(boxes[j].cls[0].cpu().numpy())
            conf = float(boxes[j].conf[0].cpu().numpy())
            cls_name = model.names.get(cls_id, f"class_{cls_id}")
            track_id = int(ids[j].cpu().numpy()) if ids is not None else -1

            detections.append({
                'bbox': [float(xyxy[0]), float(xyxy[1]),
                         float(xyxy[2]), float(xyxy[3])],
                'class_id': cls_id,
                'class_name': cls_name,
                'confidence': conf,
                'track_id': track_id,
            })

    return detections


# =====================================================================
#  8. 完整检测+跟踪流水线
# =====================================================================

def process_video_detection(frames_dir, background=None,
                            yolo_model_path='yolov8n.pt',
                            tracker_config=None, config=None,
                            transforms=None, quality_flags=None,
                            use_async=True, batch_size=16,
                            num_io_workers=3):
    """
    完整的检测+跟踪流水线.

    流程:
      1. 构建背景 (如果未提供)
      2. 初始化 YOLO 模型
      3. 初始化跟踪器配置 (ultralytics 内置 ByteTrack)
      4. 逐帧: 检测+跟踪 → 提取 blob → 融合 → 收集轨迹
      5. 如提供 transforms, 将像素坐标映射到正射图坐标系

    Parameters
    ----------
    frames_dir       : str or Path     去畸变+对齐后的帧目录
    background       : (H,W,3) uint8 or None   背景图 (None 则自动构建)
    yolo_model_path  : str             YOLO 模型权重路径
    tracker_config   : dict or None    init_tracker 返回的配置 (None 则自动初始化)
    config           : dict or None    额外参数配置
    transforms       : np.ndarray or None  (N, 3, 3) frame_transforms.npy
                       将帧像素坐标映射到正射图像素坐标
    quality_flags    : list of str or None  每帧质量标志 (来自 phase2)
                       'unreliable' 帧将跳过检测
    use_async        : bool            启用异步Pipeline (I/O+GPU并行, 默认True)
    batch_size       : int             批处理大小 (RTX A5500建议16-24)
    num_io_workers   : int             I/O线程数 (机械硬盘建议2-4)

    Returns
    -------
    trajectories : list of dict
        每个元素: {'frame_idx', 'track_id', 'cx_px', 'cy_px',
                   'cx_ortho', 'cy_ortho',   (仅 transforms 不为 None 时)
                   'bbox', 'class_id', 'class_name', 'confidence', 'source'}
    """
    if use_async:
        try:
            from .async_inference import process_video_detection_async
        except ImportError:
            from async_inference import process_video_detection_async

        return process_video_detection_async(
            frames_dir=frames_dir,
            background=background,
            yolo_model_path=yolo_model_path,
            tracker_config=tracker_config,
            config=config,
            transforms=transforms,
            quality_flags=quality_flags,
            batch_size=batch_size,
            num_io_workers=num_io_workers,
        )
    frames_dir = Path(frames_dir)
    if not frames_dir.exists() or not frames_dir.is_dir():
        raise FileNotFoundError(f"[detect] 帧目录不存在: {frames_dir}")

    # 解析配置
    cfg = config or {}
    bg_cfg = cfg.get('background', {})
    yolo_cfg = cfg.get('yolo', {})
    blob_cfg = cfg.get('blob', {})
    tracker_cfg = cfg.get('tracker', {})

    # ---- Step 1: 背景建模 ----
    if background is None:
        print("[detect] 未提供背景图, 开始构建...")
        background = build_background_model(
            frames_dir,
            sample_interval=bg_cfg.get('sample_interval', 30),
            n_blocks=bg_cfg.get('n_blocks', 4),
            max_frames=bg_cfg.get('max_frames', None),
        )

    # ---- Step 2: 收集帧 ----
    frame_list = _collect_video_frames(frames_dir)
    if not frame_list:
        raise RuntimeError(f"[detect] 帧目录中无图像文件: {frames_dir}")

    n_frames = len(frame_list)
    print(f"[detect] 待处理: {n_frames} 帧")

    # ---- Step 3: transforms 校验 ----
    if transforms is not None:
        if transforms.shape[0] < n_frames:
            print(f"[detect] 警告: transforms 帧数 ({transforms.shape[0]}) "
                  f"< 实际帧数 ({n_frames}), 超出部分无坐标映射")
        else:
            print(f"[detect] 已加载 transforms: {transforms.shape}")
    else:
        print("[detect] 未提供 transforms, 仅输出帧像素坐标")

    # ---- Step 4: YOLO 类别过滤 ----
    # COCO 车辆类别: 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
    yolo_classes = yolo_cfg.get('classes', [1, 2, 3, 5, 7])

    # ---- Step 5: 初始化跟踪器配置 ----
    if tracker_config is None:
        tracker_config = init_tracker(
            track_thresh=tracker_cfg.get('track_thresh', 0.5),
            track_buffer=tracker_cfg.get('track_buffer', 30),
            match_thresh=tracker_cfg.get('match_thresh', 0.8),
            min_box_area=tracker_cfg.get('min_box_area', 100),
        )

    min_box_area = tracker_config.get('min_box_area', 100)

    # ★ 车辆 Kalman 参数调校 (monkey-patch, 仅执行一次)
    vehicle_kalman_cfg = cfg.get('vehicle_kalman', {})
    if vehicle_kalman_cfg.get('enabled', False):
        install_vehicle_kalman_filter(
            std_weight_position=vehicle_kalman_cfg.get('std_weight_position', 1 / 60),
            std_weight_velocity=vehicle_kalman_cfg.get('std_weight_velocity', 1 / 800),
            ar_process_noise=vehicle_kalman_cfg.get('ar_process_noise', 1e-4),
            ar_vel_noise=vehicle_kalman_cfg.get('ar_vel_noise', 1e-7),
            h_obs_noise=vehicle_kalman_cfg.get('h_obs_noise', 1e-2),
        )

    # ★ 刚体 bbox EMA 平滑器
    bbox_ema_cfg = cfg.get('bbox_ema', {})
    bbox_smoother = EMABBoxSmoother(
        alpha=bbox_ema_cfg.get('alpha', 0.15),
        warmup=bbox_ema_cfg.get('warmup', 3),
    )
    if bbox_ema_cfg.get('alpha', 0.15) < 1.0:
        print(f"[detect] bbox EMA 平滑已启用: alpha={bbox_ema_cfg.get('alpha', 0.15)}, "
              f"warmup={bbox_ema_cfg.get('warmup', 3)} 帧")

    # ★ 横向阻尼配置 (调参: configs/video_pipeline.yaml → phase3)
    damp_cfg = cfg.get('lateral_damping', {})
    damping_factor = damp_cfg.get('factor', 0.3)
    damping_history = damp_cfg.get('history', 5)
    _track_damping_state = {}
    if damping_factor < 1.0:
        print(f"[detect] 横向阻尼已启用: factor={damping_factor}, "
              f"history={damping_history} 帧")

    # ★ WBF 融合权重
    wbf_yolo_w = cfg.get('fusion', {}).get('wbf_yolo_weight', 0.6)
    wbf_blob_w = cfg.get('fusion', {}).get('wbf_blob_weight', 0.4)

    # ---- Step 6: 逐帧处理 ----
    trajectories = []
    skipped_unreliable = 0

    for i, frame_path in enumerate(frame_list):
        # 跳过不可靠帧
        if quality_flags is not None and i < len(quality_flags):
            if quality_flags[i] == 'unreliable':
                skipped_unreliable += 1
                continue

        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame is None:
            print(f"[detect] 警告: 无法读取帧 {frame_path}, 跳过")
            continue

        # YOLO 检测 + ByteTrack 跟踪 (一步完成)
        tracked_dets = run_yolo_tracking(
            frame,
            model_path=yolo_model_path,
            tracker_config=tracker_config,
            conf_thresh=yolo_cfg.get('conf_thresh', 0.3),
            iou_thresh=yolo_cfg.get('iou_thresh', 0.45),
            classes=yolo_classes,
            imgsz=yolo_cfg.get('imgsz', 1280),
        )

        # 前景 blob 提取
        blobs = extract_foreground_blobs(
            frame,
            background,
            diff_thresh=blob_cfg.get('diff_thresh', 30),
            min_area=blob_cfg.get('min_area', 100),
            morph_kernel=blob_cfg.get('morph_kernel', 5),
        )

        # 融合: 用 blob 质心精化跟踪位置 (WBF 加权)
        fused = fuse_detections(
            blobs,
            tracked_dets,
            iou_thresh=cfg.get('fusion', {}).get('iou_thresh', 0.3),
            wbf_yolo_weight=wbf_yolo_w,
            wbf_blob_weight=wbf_blob_w,
        )

        # 收集轨迹 (仅保留有 track_id 的检测)
        for fd in fused:
            track_id = fd.get('track_id', -1)
            if track_id == -1:
                continue  # 跳过未关联轨迹的检测

            # ★ bbox 尺寸 EMA 平滑 (刚体约束)
            if bbox_smoother is not None:
                fd['bbox'] = bbox_smoother.smooth(track_id, fd['bbox'])

            # 面积过滤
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

            # 映射到正射图坐标系
            if transforms is not None and i < transforms.shape[0]:
                H_mat = transforms[i]
                pt = H_mat @ np.array([fd['cx'], fd['cy'], 1.0])
                if abs(pt[2]) > 1e-8:
                    record['cx_ortho'] = float(pt[0] / pt[2])
                    record['cy_ortho'] = float(pt[1] / pt[2])

            # ★ 横向阻尼 (仅在有正射图坐标时生效, 置信度自适应)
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

        # 进度报告 (每 100 帧)
        if (i + 1) % 100 == 0 or (i + 1) == n_frames:
            n_tracked = len([d for d in tracked_dets if d.get('track_id', -1) != -1])
            n_total_records = len(trajectories)
            print(f"[detect] 进度: {i + 1}/{n_frames} "
                  f"({(i + 1) / n_frames * 100:.1f}%) "
                  f"活跃轨迹: {n_tracked}  "
                  f"总记录: {n_total_records}")

    print(f"[detect] 完成: {n_frames} 帧处理完毕, "
          f"共 {len(trajectories)} 条轨迹记录")
    if skipped_unreliable > 0:
        print(f"[detect] 跳过 unreliable 帧: {skipped_unreliable}")

    # 统计唯一 track_id
    unique_ids = set(r['track_id'] for r in trajectories)
    print(f"[detect] 唯一目标数: {len(unique_ids)}")

    return trajectories

# =====================================================================
#  __main__: 命令行入口
# =====================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 3: 车辆检测与跟踪 (背景建模 + YOLOv8 + ByteTrack)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python phase3_detect_track.py --video-name DJI_0980
  python phase3_detect_track.py --video-name DJI_0980 --yolo-model yolov8s.pt

前置条件:
  1. phase0_preprocess.py 产出: outputs/vedio/<video>/undistorted/
  2. phase2_stabilize.py 产出: outputs/vedio/<video>/frame_transforms.npy
  3. (可选) phase2_eval_ncc.py 产出: frame_transforms_corrected.npy (NCC补偿后)

流水线:
  Phase2: AKAZE逐帧对齐 → frame_transforms.npy (每帧→正射图)
  Phase2.5: NCC评价 → frame_transforms_corrected.npy (修正后, 可选)
  Phase3: 车辆检测+跟踪 → trajectories.npy (像素+正射坐标)
        """,
    )
    parser.add_argument(
        '--video-name', type=str, default=None,
        help='视频名称（用于推导输入/输出路径），省略则自动扫描 outputs/vedio 下含 frame_transforms 的目录'
    )
    parser.add_argument(
        '--frames-dir', type=str, default=None,
        help='去畸变后的帧序列目录（默认从配置推导）'
    )
    parser.add_argument(
        '--transforms', type=str, default=None,
        help='frame_transforms.npy 路径 (Phase2 产出); '
             '自动检测 _corrected.npy 优先使用'
    )
    parser.add_argument(
        '--background', type=str, default=None,
        help='预计算的背景图路径 (.npy 或图像文件, 可选)'
    )
    # parser.add_argument(
    #     '--yolo-model', type=str, default=None,
    #     help='YOLOv8 模型权重路径 (默认从配置读取)'
    # )
    parser.add_argument(
        '--output', type=str, default=None,
        help='轨迹输出文件路径 (.npy)'
    )
    parser.add_argument(
        '--sample-interval', type=int, default=None,
        help='背景建模采样间隔'
    )
    parser.add_argument(
        '--n-blocks', type=int, default=None,
        help='背景建模分块数'
    )
    parser.add_argument(
        '--conf-thresh', type=float, default=None,
        help='YOLO 置信度阈值'
    )
    parser.add_argument(
        '--track-buffer', type=int, default=None,
        help='跟踪器最大丢失帧数'
    )
    parser.add_argument(
        '--yolo-model', type=str, default=None,
        help='YOLOv8 模型权重路径 (支持 .pt 或 .engine，默认从配置读取)'
    )
    parser.add_argument(
        '--use-async', action='store_true',
        help='启用异步Pipeline (I/O+GPU并行加速, 推荐RTX A5500)'
    )
    parser.add_argument(
        '--batch-size', type=int, default=None,
        help='异步Pipeline批处理大小 (默认16, RTX A5500建议16-24)'
    )
    parser.add_argument(
        '--num-io-workers', type=int, default=None,
        help='异步Pipeline I/O线程数 (默认3, 机械硬盘建议2-4)'
    )
    args = parser.parse_args()

    # ---- 检查依赖 ----
    print("[phase3] 检查依赖...")

    print(f"[phase3] OpenCV: {cv2.__version__}")
    print(f"[phase3] NumPy: {np.__version__}")

    try:
        import ultralytics
        print(f"[phase3] Ultralytics: {ultralytics.__version__} "
              f"(内置 ByteTrack/BoT-SORT)")
    except ImportError:
        print("[phase3] 错误: ultralytics 未安装, 检测和跟踪均不可用")
        print("[phase3] 安装: pip install ultralytics")
        exit(1)

    # ---- 从 YAML 读取全局配置 ----
    yaml_path = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'
    phase3_cfg = {}
    data_cfg = {}
    if yaml_path.exists():
        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg_yaml = yaml.safe_load(f)
        phase3_cfg = cfg_yaml.get('phase3', {})
        data_cfg = cfg_yaml.get('data', {})
        print(f"[main] 从 {yaml_path} 读取 phase3 配置")
    else:
        print(f"[main] 未找到配置文件 {yaml_path}，使用默认参数")

    # ---- 确定要处理的视频列表 ----
    video_name = args.video_name
    base_dir = Path(data_cfg.get('output_dir', 'outputs/vedio'))
    if video_name:
        video_names = [video_name]
    elif args.frames_dir and args.transforms:
        video_names = [None]
    else:
        if not base_dir.exists():
            print(f"[main] 错误: 输出目录不存在: {base_dir}")
            exit(1)
        video_names = sorted([
            d.name for d in base_dir.iterdir()
            if d.is_dir() and (d / 'frame_transforms.npy').exists()
        ])
        if not video_names:
            print(f"[main] 错误: 在 {base_dir} 下未找到含 frame_transforms.npy 的视频目录")
            exit(1)
        print(f"[main] 批量模式: 找到 {len(video_names)} 个视频: {video_names}")

    # ---- 初始化 YOLO 和跟踪器（一次性完成，所有视频复用） ----
    yolo_model = args.yolo_model or phase3_cfg.get('yolo_model', 'yolov8s-visdrone')
    is_visdrone = 'visdrone' in yolo_model.lower()
    if is_visdrone:
        default_classes = phase3_cfg.get('yolo_classes_visdrone', [3, 4, 5, 8])
    else:
        default_classes = phase3_cfg.get('yolo_classes_coco', [1, 2, 3, 5, 7])

    config = {
        'background': {
            'sample_interval': args.sample_interval or phase3_cfg.get('bg_sample_interval', 30),
            'n_blocks': args.n_blocks or phase3_cfg.get('bg_n_blocks', 4),
        },
        'yolo': {
            'conf_thresh': args.conf_thresh or phase3_cfg.get('yolo_conf_thresh', 0.3),
            'iou_thresh': phase3_cfg.get('yolo_iou_thresh', 0.45),
            'classes': phase3_cfg.get('yolo_classes', default_classes),
            'imgsz': phase3_cfg.get('yolo_imgsz', 1280),
        },
        'blob': {
            'diff_thresh': phase3_cfg.get('bg_diff_thresh', 30),
            'min_area': phase3_cfg.get('blob_min_area', 100),
            'morph_kernel': 5,
        },
        'tracker': {
            'track_thresh': phase3_cfg.get('track_thresh', 0.5),
            'match_thresh': phase3_cfg.get('match_thresh', 0.8),
            'track_buffer': args.track_buffer or phase3_cfg.get('track_buffer', 30),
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

    tracker_config = init_tracker(
        tracker_type='bytetrack',
        track_thresh=config['tracker']['track_thresh'],
        track_buffer=config['tracker']['track_buffer'],
        match_thresh=config['tracker']['match_thresh'],
        min_box_area=config['tracker']['min_box_area'],
    )

    yolo_model = _resolve_yolo_model(yolo_model)
    if yolo_model.endswith('.pt') and phase3_cfg.get('auto_export_tensorrt', False):
        print(f"[main] 检测到 PyTorch 权重，正在导出 TensorRT 引擎 (imgsz=1280)...")
        from ultralytics import YOLO
        tmp_model = YOLO(yolo_model)
        engine_path = tmp_model.export(format='engine', half=True, imgsz=1280, device=0)
        yolo_model = engine_path
        print(f"[main] 引擎导出成功: {yolo_model}")
    else:
        print(f"[main] 使用模型: {yolo_model}")

    use_async = args.use_async or phase3_cfg.get('use_async', True)
    batch_size = args.batch_size or phase3_cfg.get('batch_size', 16)
    num_io_workers = args.num_io_workers or phase3_cfg.get('num_io_workers', 3)

    # ---- 逐个处理视频 ----
    results = {}
    for idx, vname in enumerate(video_names, 1):
        if vname is not None:
            print(f"\n{'=' * 60}")
            print(f"[batch] ({idx}/{len(video_names)}) 处理: {vname}")
            print(f"{'=' * 60}")

        # frames_dir: 优先 CLI > 配置 > 推导
        if args.frames_dir is not None:
            frames_dir = Path(args.frames_dir)
        else:
            undistorted_dir = data_cfg.get('undistorted_mask_dir', None)
            if undistorted_dir:
                frames_dir = Path(undistorted_dir) / vname
            else:
                frames_dir = base_dir / vname / 'undistorted_mask'

        # transforms: 优先 CLI > 推导; 自动检测 corrected 版本
        if args.transforms is not None:
            transforms_path = Path(args.transforms)
        else:
            transforms_path = base_dir / vname / 'frame_transforms.npy'

        transforms_corrected_path = transforms_path.with_name(
            transforms_path.stem + '_corrected.npy'
        )
        if transforms_corrected_path.exists():
            print(f"[main] 检测到 NCC 修正后的 transforms: {transforms_corrected_path}")
            transforms_path = transforms_corrected_path

        # output: 优先 CLI > 推导
        if args.output is not None:
            output_path = Path(args.output)
        else:
            output_path = base_dir / vname / 'phase3_trajectories.npy'

        print(f"[main] 视频名称:   {vname}")
        print(f"[main] 帧目录:     {frames_dir}")
        print(f"[main] transforms: {transforms_path}")
        print(f"[main] YOLO 模型:  {yolo_model}")
        print(f"[main] 输出:       {output_path}")

        # ---- 加载 transforms (Phase2 产出) ----
        transforms = None
        quality_flags = None
        if transforms_path.exists():
            transforms = np.load(str(transforms_path))
            print(f"[main] transforms 加载完成: shape={transforms.shape}")
        else:
            print(f"[main] 警告: transforms 不存在 ({transforms_path}), "
                  f"将仅输出帧像素坐标")
            print(f"  提示: 先运行 phase2_stabilize.py 生成该文件")

        if transforms is not None:
            meta_path = transforms_path.with_name(
                transforms_path.stem.replace('_corrected', '') + '_meta.json'
            )
            orig_meta = transforms_path.parent / 'frame_transforms_meta.json'
            meta_to_load = meta_path if meta_path.exists() else orig_meta

            if meta_to_load.exists():
                with open(str(meta_to_load), 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                quality_flags = meta.get('quality_flags', None)
                if quality_flags:
                    print(f"[main] 已加载 quality_flags: {len(quality_flags)} 条")
                    stats = meta.get('stats', {})
                    if stats:
                        print(f"  good={stats.get('good', 0)}, "
                              f"medium={stats.get('medium', 0)}, "
                              f"unreliable={stats.get('unreliable', 0)}")
            else:
                print(f"[main] 未找到 meta 文件: {meta_to_load}")

        # ---- 加载背景 ----
        bg = None
        if args.background:
            bg_path = Path(args.background)
            if not bg_path.exists():
                print(f"[main] 警告: 背景文件不存在: {bg_path}, 将自动构建")
            else:
                if bg_path.suffix == '.npy':
                    bg = np.load(str(bg_path))
                    print(f"[main] 加载背景 (.npy): {bg.shape}")
                else:
                    bg = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)
                    if bg is None:
                        print(f"[main] 警告: 无法读取背景图: {bg_path}, 将自动构建")
                    else:
                        print(f"[main] 加载背景 (图像): {bg.shape}")

        if use_async:
            print(f"[main] ★ 异步Pipeline已启用: batch={batch_size}, "
                  f"io_workers={num_io_workers}")
        else:
            print(f"[main] 同步模式: batch={batch_size}, io_workers={num_io_workers}")

        trajectories = process_video_detection(
            frames_dir=frames_dir,
            background=bg,
            yolo_model_path=yolo_model,
            tracker_config=tracker_config,
            config=config,
            transforms=transforms,
            quality_flags=quality_flags,
            use_async=use_async,
            batch_size=batch_size,
            num_io_workers=num_io_workers,
        )

        # ---- 保存结果 ----
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(output_path), trajectories)
        print(f"[phase3] 轨迹数据已保存: {output_path} ({len(trajectories)} 条记录)")
        results[vname or 'manual'] = True

    # ---- 汇总 ----
    n_ok = sum(1 for v in results.values() if v)
    n_fail = len(results) - n_ok
    print(f"\n{'=' * 60}")
    print(f"[batch] 全部完成: {n_ok}/{len(results)} 成功"
          + (f", {n_fail} 失败" if n_fail else ""))
    print(f"{'=' * 60}")


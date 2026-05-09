# -*- coding: utf-8 -*-
"""
异步推理Pipeline (方案B)
I/O线程池并行读取帧 + GPU批量推理 + 结果回调后处理
最大化GPU利用率, 适用于机械硬盘等I/O瓶颈场景
"""

import queue
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

try:
    from ultralytics import YOLO
    _ULTRALYTICS_AVAILABLE = True
except ImportError:
    _ULTRALYTICS_AVAILABLE = False

try:
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace
    _TRACKER_AVAILABLE = True
except ImportError:
    _TRACKER_AVAILABLE = False

# NOTE: cuda_processing blob extraction removed — CPU OpenCV is faster
# (avoids 6 CPU→GPU transfers + naive morphology loop per frame)

try:
    from .track_smoothing import EMABBoxSmoother, install_vehicle_kalman_filter
except ImportError:
    from track_smoothing import EMABBoxSmoother, install_vehicle_kalman_filter

try:
    from .phase3_detect_track import (
        fuse_detections, _apply_lateral_damping, _resolve_yolo_model,
        extract_foreground_blobs,
    )
except ImportError:
    from phase3_detect_track import (
        fuse_detections, _apply_lateral_damping, _resolve_yolo_model,
        extract_foreground_blobs,
    )


class AsyncInferencePipeline:
    """异步推理Pipeline

    架构:
      - I/O线程池: 并行读取帧 (解耦磁盘I/O与GPU推理)
      - 帧缓冲队列: 缓冲已读取的帧
      - GPU推理线程: 积累batch后批量推理
      - 后处理线程: blob提取 + 融合 + 轨迹收集

    针对机械硬盘优化:
      - num_io_workers=3 (避免过多并发造成磁盘抖动)
      - queue_size=24 (增大缓冲, 让GPU推理时预加载)
      - batch_size=16 (RTX A5500 24GB可承受)
    """

    def __init__(
        self,
        model_path,
        tracker_config=None,
        batch_size=16,
        num_io_workers=3,
        queue_size=24,
        conf_thresh=0.3,
        iou_thresh=0.45,
        classes=None,
        imgsz=1280,
        device=0,
        half=True,
        frame_cache=None,
    ):
        if not _ULTRALYTICS_AVAILABLE:
            raise RuntimeError("ultralytics 未安装, 请执行 pip install ultralytics")

        self.model_path = model_path
        self.batch_size = batch_size
        self.num_io_workers = num_io_workers
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.classes = classes
        self.imgsz = imgsz
        self.device = device
        self.half = half

        self.model = None
        self.tracker = None
        self.tracker_config = tracker_config or {}
        self.frame_cache = frame_cache  # {path_str: bytes} 或 None

        self._raw_queue = queue.Queue(maxsize=queue_size)
        self._result_queue = queue.Queue(maxsize=queue_size * 2)
        self._shutdown_event = threading.Event()
        self._all_submitted = threading.Event()

        self._stats_lock = threading.Lock()
        self._stats = {
            'frames_submitted': 0,
            'frames_processed': 0,
            'batches_processed': 0,
            'io_time_ms': 0.0,
            'inference_time_ms': 0.0,
            'postprocess_time_ms': 0.0,
        }

        self._inference_thread = None
        self._io_pool = None

    def _load_model(self):
        if self.model is not None:
            return
        print(f"[AsyncPipeline] 加载模型: {self.model_path}")
        self.model = YOLO(self.model_path)
        # warmup: 尝试单帧预热, 若 TRT 引擎 batch 不匹配则跳过
        try:
            dummy = np.zeros((64, 64, 3), dtype=np.uint8)
            self.model.predict(source=dummy, verbose=False, imgsz=self.imgsz,
                               device=self.device)
            print(f"[AsyncPipeline] 模型预热完成")
        except Exception as e:
            print(f"[AsyncPipeline] 预热跳过 (引擎batch不匹配): {e}")

    def _init_tracker(self):
        """初始化 BYTETracker (检测与跟踪分离方案)."""
        if not _TRACKER_AVAILABLE:
            raise RuntimeError("BYTETracker 不可用, 请更新 ultralytics")
        args = IterableSimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=self.tracker_config.get('track_high_thresh', 0.5),
            track_low_thresh=self.tracker_config.get('track_low_thresh', 0.1),
            new_track_thresh=self.tracker_config.get('new_track_thresh', 0.5),
            track_buffer=self.tracker_config.get('track_buffer', 30),
            match_thresh=self.tracker_config.get('match_thresh', 0.8),
            fuse_score=self.tracker_config.get('fuse_score', True),
        )
        self.tracker = BYTETracker(args=args, frame_rate=30)
        print(f"[AsyncPipeline] BYTETracker 已初始化 "
              f"(high={args.track_high_thresh}, buffer={args.track_buffer})")

    def start(self):
        self._load_model()
        self._init_tracker()

        self._inference_thread = threading.Thread(
            target=self._inference_loop, daemon=True)
        self._inference_thread.start()

        self._io_pool = ThreadPoolExecutor(max_workers=self.num_io_workers)

        print(f"[AsyncPipeline] 已启动: batch={self.batch_size}, "
              f"io_workers={self.num_io_workers}")

    def submit(self, frame_path, frame_idx):
        """提交一帧 (异步I/O读取 + 加入推理队列)"""
        if self._shutdown_event.is_set():
            return

        path_str = str(frame_path)
        future = self._io_pool.submit(self._read_frame, path_str)

        def _on_read_done(fut):
            if self._shutdown_event.is_set():
                return
            frame = fut.result()
            if frame is not None:
                self._raw_queue.put((frame_idx, frame, path_str))
            with self._stats_lock:
                self._stats['frames_submitted'] += 1

        future.add_done_callback(_on_read_done)

    def _read_frame(self, path):
        """从 RAM 缓存或磁盘读取帧并解码."""
        if self.frame_cache is not None and path in self.frame_cache:
            buf = np.frombuffer(self.frame_cache[path], dtype=np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return cv2.imread(path, cv2.IMREAD_COLOR)

    def mark_all_submitted(self):
        self._all_submitted.set()

    def _inference_loop(self):
        batch_frames = []
        batch_indices = []
        batch_paths = []
        last_receive_time = time.time()

        while not self._shutdown_event.is_set():
            timeout = 0.05
            try:
                idx, frame, path = self._raw_queue.get(timeout=timeout)
                batch_frames.append(frame)
                batch_indices.append(idx)
                batch_paths.append(path)
                last_receive_time = time.time()
            except queue.Empty:
                pass

            should_run = (
                len(batch_frames) >= self.batch_size or
                (self._all_submitted.is_set() and self._raw_queue.empty()
                 and batch_frames) or
                (batch_frames and time.time() - last_receive_time > 0.5)
            )

            if should_run:
                self._process_batch(batch_frames, batch_indices, batch_paths)
                batch_frames.clear()
                batch_indices.clear()
                batch_paths.clear()

        if batch_frames:
            self._process_batch(batch_frames, batch_indices, batch_paths)

    def _process_batch(self, frames, indices, paths):
        """逐帧检测 + BYTETracker 跟踪 (检测与跟踪分离, 兼容 TRT batch=1)."""
        t0 = time.time()

        all_dets = []
        for frame in frames:
            try:
                results = self.model.predict(
                    source=frame,
                    conf=self.conf_thresh,
                    iou=self.iou_thresh,
                    classes=self.classes,
                    imgsz=self.imgsz,
                    device=self.device,
                    half=self.half,
                    verbose=False,
                )
                det = results[0].boxes.cpu().numpy() if results else None
            except Exception as e:
                print(f"[AsyncPipeline] 检测异常: {e}")
                det = None

            # BYTETracker 跟踪 (顺序, CPU, <1ms/帧)
            try:
                tracks = self.tracker.update(det) if det is not None else np.empty((0, 8))
            except Exception as e:
                print(f"[AsyncPipeline] 跟踪异常: {e}")
                tracks = np.empty((0, 8))

            all_dets.append(self._parse_tracks(tracks))

        infer_ms = (time.time() - t0) * 1000

        # 直传解码后的帧 (省掉后处理线程重复解码 ~15ms/帧)
        for i, (idx, dets) in enumerate(zip(indices, all_dets)):
            self._result_queue.put((idx, dets, frames[i]))
        del frames  # 引用已转交队列，释放局部引用

        with self._stats_lock:
            self._stats['frames_processed'] += len(indices)
            self._stats['batches_processed'] += 1
            self._stats['inference_time_ms'] += infer_ms

    def _parse_tracks(self, tracks):
        """将 BYTETracker 输出解析为检测字典列表.

        tracks: (M, 8) array — [x1, y1, x2, y2, track_id, score, cls, det_idx]
        """
        detections = []
        for row in tracks:
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            track_id = int(row[4])
            conf = float(row[5])
            cls_id = int(row[6])
            cls_name = self.model.names.get(cls_id, f"class_{cls_id}")

            detections.append({
                'bbox': [x1, y1, x2, y2],
                'class_id': cls_id,
                'class_name': cls_name,
                'confidence': conf,
                'track_id': track_id,
            })
        return detections

    def get_result(self, timeout=None):
        try:
            return self._result_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def result_queue_size(self):
        return self._result_queue.qsize()

    def shutdown(self, timeout=30.0):
        print("[AsyncPipeline] 关闭中...")
        self._shutdown_event.set()

        if self._inference_thread and self._inference_thread.is_alive():
            self._inference_thread.join(timeout=timeout)

        if self._io_pool:
            self._io_pool.shutdown(wait=False)

        with self._stats_lock:
            s = self._stats.copy()

        avg_infer = (s['inference_time_ms'] / max(1, s['batches_processed']))
        print(f"[AsyncPipeline] 关闭完成: "
              f"frames={s['frames_processed']}, "
              f"batches={s['batches_processed']}, "
              f"avg_batch_inference={avg_infer:.1f}ms")

    def get_stats(self):
        with self._stats_lock:
            return self._stats.copy()


def process_video_detection_async(
        frames_dir, background=None, yolo_model_path='yolov8n.pt',
        tracker_config=None, config=None, transforms=None,
        quality_flags=None, batch_size=16, num_io_workers=3):
    """使用异步Pipeline的完整检测+跟踪流水线

    与 process_video_detection 功能完全等价, 但使用异步I/O + 批量GPU推理.

    Parameters
    ----------
    frames_dir       : str or Path
    background       : (H,W,3) uint8 or None
    yolo_model_path  : str
    tracker_config   : dict or None
    config           : dict or None
    transforms       : np.ndarray or None
    quality_flags    : list or None
    batch_size       : int  批处理大小 (RTX A5500建议16-24)
    num_io_workers   : int  I/O线程数 (机械硬盘建议2-4)

    Returns
    -------
    trajectories : list of dict
    """
    from phase3_detect_track import _collect_video_frames

    frames_dir = Path(frames_dir)
    if not frames_dir.exists() or not frames_dir.is_dir():
        raise FileNotFoundError(f"[async_detect] 帧目录不存在: {frames_dir}")

    cfg = config or {}
    yolo_cfg = cfg.get('yolo', {})
    blob_cfg = cfg.get('blob', {})
    fusion_cfg = cfg.get('fusion', {})
    damp_cfg = cfg.get('lateral_damping', {})
    tracker_cfg_inner = cfg.get('tracker', {})

    if background is None:
        from phase3_detect_track import build_background_model
        bg_cfg = cfg.get('background', {})
        print("[async_detect] 未提供背景图, 开始构建...")
        background = build_background_model(
            frames_dir,
            sample_interval=bg_cfg.get('sample_interval', 30),
            n_blocks=bg_cfg.get('n_blocks', 4),
            max_frames=bg_cfg.get('max_frames', None),
        )

    frame_list = _collect_video_frames(frames_dir)
    if not frame_list:
        raise RuntimeError(f"[async_detect] 帧目录中无图像文件: {frames_dir}")

    n_frames = len(frame_list)
    print(f"[async_detect] 待处理: {n_frames} 帧, "
          f"batch_size={batch_size}, io_workers={num_io_workers}")

    if transforms is not None:
        if transforms.shape[0] < n_frames:
            print(f"[async_detect] 警告: transforms 帧数 ({transforms.shape[0]}) "
                  f"< 实际帧数 ({n_frames})")
        else:
            print(f"[async_detect] 已加载 transforms: {transforms.shape}")

    yolo_classes = yolo_cfg.get('classes', [1, 2, 3, 5, 7])
    min_box_area = tracker_config.get('min_box_area', 100) if tracker_config else 100

    vehicle_kalman_cfg = cfg.get('vehicle_kalman', {})
    if vehicle_kalman_cfg.get('enabled', False):
        install_vehicle_kalman_filter(
            std_weight_position=vehicle_kalman_cfg.get('std_weight_position', 1 / 60),
            std_weight_velocity=vehicle_kalman_cfg.get('std_weight_velocity', 1 / 800),
            ar_process_noise=vehicle_kalman_cfg.get('ar_process_noise', 1e-4),
            ar_vel_noise=vehicle_kalman_cfg.get('ar_vel_noise', 1e-7),
            h_obs_noise=vehicle_kalman_cfg.get('h_obs_noise', 1e-2),
        )

    bbox_ema_cfg = cfg.get('bbox_ema', {})
    bbox_smoother = EMABBoxSmoother(
        alpha=bbox_ema_cfg.get('alpha', 0.15),
        warmup=bbox_ema_cfg.get('warmup', 3),
    )

    damping_factor = damp_cfg.get('factor', 0.3)
    damping_history = damp_cfg.get('history', 5)
    _track_damping_state = {}

    wbf_yolo_w = fusion_cfg.get('wbf_yolo_weight', 0.6)
    wbf_blob_w = fusion_cfg.get('wbf_blob_weight', 0.4)

    # ---- blob 降采样: 预缩放背景 (一次) ----
    blob_downscale = blob_cfg.get('downscale', 2)
    if blob_downscale > 1:
        bg_small = cv2.resize(background, None,
                               fx=1.0 / blob_downscale,
                               fy=1.0 / blob_downscale,
                               interpolation=cv2.INTER_AREA)
        blob_min_area_small = max(1, blob_cfg.get('min_area', 100)
                                  // (blob_downscale ** 2))
        print(f"[async_detect] blob 降采样: {blob_downscale}x "
              f"(背景 {background.shape[1]}x{background.shape[0]} → "
              f"{bg_small.shape[1]}x{bg_small.shape[0]})")
    else:
        bg_small = background
        blob_min_area_small = blob_cfg.get('min_area', 100)

    # ---- 预加载帧文件到 RAM (HDD 读取瓶颈优化) ----
    frame_cache = None
    import sys
    preload = cfg.get('preload_frames', True)  # 默认开启
    if preload:
        print(f"[async_detect] 预加载帧文件到内存...")
        t_pre = time.time()
        frame_cache = {}
        total_bytes = 0
        for fp in frame_list:
            with open(str(fp), 'rb') as f:
                data = f.read()
            frame_cache[str(fp)] = data
            total_bytes += len(data)
        preload_ms = (time.time() - t_pre) * 1000
        gb = total_bytes / (1024 ** 3)
        print(f"[async_detect] 预加载完成: {len(frame_cache)} 帧, "
              f"{gb:.1f} GB, {preload_ms:.0f} ms "
              f"({total_bytes / 1024 / 1024 / max(1, preload_ms / 1000):.0f} MB/s)")
        # 安全检查: 估算解码后内存, 警告但不禁用
        est_decoded_gb = n_frames * 3840 * 2160 * 3 / (1024 ** 3)
        if gb + est_decoded_gb * 0.3 > 100:  # 粗估同时存在的解码帧
            print(f"[async_detect] 警告: 帧缓存 {gb:.1f}GB + 解码缓冲, "
                  f"请确保可用内存充足")

    pipeline = AsyncInferencePipeline(
        model_path=yolo_model_path,
        tracker_config=tracker_config,
        batch_size=batch_size,
        num_io_workers=num_io_workers,
        conf_thresh=yolo_cfg.get('conf_thresh', 0.3),
        iou_thresh=yolo_cfg.get('iou_thresh', 0.45),
        classes=yolo_classes,
        imgsz=yolo_cfg.get('imgsz', 1280),
        device=0,
        half=True,
        frame_cache=frame_cache,
    )

    pipeline.start()

    submit_count = 0
    for i, frame_path in enumerate(frame_list):
        if quality_flags is not None and i < len(quality_flags):
            if quality_flags[i] == 'unreliable':
                continue
        pipeline.submit(frame_path, i)
        submit_count += 1

        if (i + 1) % 100 == 0:
            print(f"[async_detect] 提交进度: {i + 1}/{n_frames}")

    pipeline.mark_all_submitted()
    print(f"[async_detect] 全部 {submit_count} 帧已提交, 等待GPU处理...")

    # ---- 后处理线程: 从 _result_queue 取推理结果，做 blob + 融合 + 阻尼 ----
    trajectory_queue = queue.Queue(maxsize=64)

    def _postprocess_thread_main():
        received_count = 0
        try:
            while received_count < submit_count:
                item = pipeline.get_result(timeout=30.0)
                if item is None:
                    elapsed = 0
                    while item is None and elapsed < 60:
                        item = pipeline.get_result(timeout=1.0)
                        elapsed += 1
                    if item is None:
                        print(f"[postprocess] 超时: {received_count}/{submit_count}")
                        break

                idx, tracked_dets, frame = item
                received_count += 1

                if frame is None:
                    continue

                # blob 提取 (可选降采样, 降低 CPU 形态学开销)
                if blob_downscale > 1:
                    frame_small = cv2.resize(
                        frame, None,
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
                    # 映射回全分辨率
                    ds = blob_downscale
                    blobs = []
                    for b in blobs_small:
                        x, y, w, h = b['bbox']
                        blobs.append({
                            'cx': b['cx'] * ds,
                            'cy': b['cy'] * ds,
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

                del frame  # 尽早释放

                fused = fuse_detections(
                    blobs, tracked_dets,
                    iou_thresh=fusion_cfg.get('iou_thresh', 0.3),
                    wbf_yolo_weight=wbf_yolo_w,
                    wbf_blob_weight=wbf_blob_w,
                )

                records = []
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
                        'frame_idx': idx,
                        'track_id': track_id,
                        'cx_px': fd['cx'],
                        'cy_px': fd['cy'],
                        'bbox': fd['bbox'],
                        'class_id': fd.get('class_id', -1),
                        'class_name': fd.get('class_name', 'unknown'),
                        'confidence': fd.get('confidence', 0.0),
                        'source': fd.get('source', 'tracked'),
                    }

                    if transforms is not None and idx < transforms.shape[0]:
                        H_mat = transforms[idx]
                        pt = H_mat @ np.array([fd['cx'], fd['cy'], 1.0])
                        if abs(pt[2]) > 1e-8:
                            record['cx_ortho'] = float(pt[0] / pt[2])
                            record['cy_ortho'] = float(pt[1] / pt[2])

                    if 'cx_ortho' in record and damping_factor < 1.0:
                        damped_cx, damped_cy = _apply_lateral_damping(
                            _track_damping_state, track_id,
                            record['cx_ortho'], record['cy_ortho'], idx,
                            damping_factor, damping_history,
                            confidence=fd.get('confidence', 1.0),
                        )
                        record['cx_ortho_raw'] = record['cx_ortho']
                        record['cy_ortho_raw'] = record['cy_ortho']
                        record['cx_ortho'] = damped_cx
                        record['cy_ortho'] = damped_cy

                    records.append(record)

                trajectory_queue.put((idx, records, received_count))

        except Exception as e:
            print(f"[postprocess] 异常: {e}")
            import traceback
            traceback.print_exc()
            trajectory_queue.put(('error', str(e), received_count))

        trajectory_queue.put(None)  # sentinel: done

    postprocess_thread = threading.Thread(
        target=_postprocess_thread_main, daemon=True)
    postprocess_thread.start()

    # ---- 主线程: 仅负责收集结果 + 进度汇报 ----
    trajectories = []
    while True:
        item = trajectory_queue.get()
        if item is None:
            break
        if isinstance(item[0], str) and item[0] == 'error':
            print(f"[async_detect] 后处理错误: {item[1]}")
            break
        idx, records, received_count = item
        trajectories.extend(records)
        if received_count % 100 == 0 or received_count == submit_count:
            pct = received_count / max(1, submit_count) * 100
            print(f"[async_detect] 处理进度: {received_count}/{submit_count} "
                  f"({pct:.1f}%), 轨迹记录: {len(trajectories)}")

    postprocess_thread.join(timeout=30.0)
    pipeline.shutdown()

    trajectories.sort(key=lambda r: (r['frame_idx'], r['track_id']))

    print(f"[async_detect] 完成: {n_frames} 帧, {len(trajectories)} 条轨迹记录")
    unique_ids = set(r['track_id'] for r in trajectories)
    print(f"[async_detect] 唯一目标数: {len(unique_ids)}")

    stats = pipeline.get_stats()
    if stats['batches_processed'] > 0:
        avg_batch = stats['inference_time_ms'] / stats['batches_processed']
        fps = stats['frames_processed'] / (stats['inference_time_ms'] / 1000) if stats['inference_time_ms'] > 0 else 0
        print(f"[async_detect] 性能: avg_batch={avg_batch:.1f}ms, "
              f"等效FPS={fps:.1f}")

    return trajectories

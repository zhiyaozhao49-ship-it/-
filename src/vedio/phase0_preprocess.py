# -*- coding: utf-8 -*-
"""
Phase 0: 预处理模块
    FFmpeg 视频解码、相机内参适配（照片→视频）、镜头畸变校正

对应文档: src/vedio/VEDIO_README.md 第 1、2 节
"""

import subprocess
import argparse
import os
import re
import shutil
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cv2
import yaml

from preload_utils import preload_frames_raw_batch, decode_frame


# =====================================================================
#  模块级常量: 照片模式标定参数 (Pix4D 100m 空三解算, 5280x2970)
# =====================================================================
PHOTO_CALIBRATION = {
    'fx': 3682.65,
    'fy': 3682.65,
    'cx': 2633.06,
    'cy': 1473.68,
    'image_size': (5280, 2970),
    'focal_length_mm': 12.5007,
    'pixel_size_um': 3.39449,
    'sensor_width_mm': 17.9229,
    'sensor_height_mm': 10.0816,
    'dist_coeffs': np.array([
        0.0100124, -0.0497421, -0.000741131, -0.000768186, 0.0756257
    ])
}


# =====================================================================
#  1. FFmpeg 视频解码
# =====================================================================

def decode_video_ffmpeg(video_path, output_dir, fmt='png'):
    """
    用 FFmpeg 将视频解码为帧序列.

    支持两种输出格式:
      - png : 逐帧 PNG (推荐, 支持随机读取)
      - rawvideo : 无压缩 AVI (体积大但读取快)

    Parameters
    ----------
    video_path  : str or Path   输入视频路径 (H.265 / H.264 MP4)
    output_dir  : str or Path   输出目录
    fmt         : str           'png' 或 'rawvideo'

    Returns
    -------
    output_path : Path   输出目录路径

    Raises
    ------
    FileNotFoundError   视频文件不存在
    RuntimeError        FFmpeg 执行失败
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    # 检查输入
    if not video_path.exists():
        raise FileNotFoundError(f"[decode] 视频文件不存在: {video_path}")
    if not video_path.is_file():
        raise FileNotFoundError(f"[decode] 不是文件: {video_path}")

    print(f"[decode] 输入: {video_path}  ({video_path.stat().st_size / 1024 / 1024:.1f} MB)")

    if fmt == 'png':
        # PNG 帧序列
        output_dir.mkdir(parents=True, exist_ok=True)
        output_pattern = str(output_dir / '%06d.png')

        cmd = [
            'ffmpeg',
            '-y',                   # 覆盖已有输出
            '-i', str(video_path),
            '-c:v', 'png',
            output_pattern
        ]
        print(f"[decode] 输出格式: PNG 帧序列 -> {output_dir}")

    elif fmt == 'jpg' or fmt == 'jpeg':
        # JPEG 帧序列 (体积远小于 PNG, 适合长视频)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_pattern = str(output_dir / '%06d.jpg')

        cmd = [
            'ffmpeg',
            '-y',
            '-i', str(video_path),
            '-c:v', 'mjpeg',
            '-q:v', '2',            # JPEG 质量 (2=高质量, 体积约为 PNG 的 1/10)
            output_pattern
        ]
        print(f"[decode] 输出格式: JPEG 帧序列 -> {output_dir}")

    elif fmt == 'rawvideo':
        # 无压缩 AVI
        output_dir.mkdir(parents=True, exist_ok=True)
        avi_path = output_dir / 'frames_raw.avi'

        cmd = [
            'ffmpeg',
            '-y',
            '-i', str(video_path),
            '-c:v', 'rawvideo',
            '-pix_fmt', 'bgr24',
            str(avi_path)
        ]
        print(f"[decode] 输出格式: rawvideo AVI -> {avi_path}")

    else:
        raise ValueError(f"[decode] 不支持的格式: {fmt} (可选: 'jpg', 'png', 'rawvideo')")

    print(f"[decode] 执行: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=600
        )
    except FileNotFoundError:
        raise RuntimeError(
            "[decode] FFmpeg 未找到, 请确保已安装并加入 PATH"
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("[decode] FFmpeg 超时 (>600s), 视频可能过长")

    if result.returncode != 0:
        # FFmpeg 正常信息输出到 stderr, 只在真正失败时报错
        stderr_tail = result.stderr[-500:] if len(result.stderr) > 500 else result.stderr
        raise RuntimeError(
            f"[decode] FFmpeg 失败 (returncode={result.returncode}):\n{stderr_tail}"
        )

    # 统计输出
    if fmt == 'png':
        frames = sorted(output_dir.glob('*.png'))
        n_frames = len(frames)
        if n_frames == 0:
            raise RuntimeError(f"[decode] 解码后无帧输出, 检查视频文件是否损坏")
        print(f"[decode] 完成: {n_frames} 帧 PNG")
    elif fmt in ('jpg', 'jpeg'):
        frames = sorted(output_dir.glob('*.jpg'))
        n_frames = len(frames)
        if n_frames == 0:
            raise RuntimeError(f"[decode] 解码后无帧输出, 检查视频文件是否损坏")
        print(f"[decode] 完成: {n_frames} 帧 JPEG")
    else:
        avi_path = output_dir / 'frames_raw.avi'
        if not avi_path.exists():
            raise RuntimeError("[decode] AVI 文件未生成")
        size_mb = avi_path.stat().st_size / 1024 / 1024
        print(f"[decode] 完成: rawvideo AVI ({size_mb:.1f} MB)")

    assert output_dir.exists() and output_dir.is_dir()
    return output_dir


# =====================================================================
#  2. 相机内参适配 (照片参数 → 视频参数)
# =====================================================================

def get_video_intrinsics(resolution, photo_params=None, altitude=200.0):
    """
    从照片模式标定参数换算视频模式内参.

    5.1K (5120x2700): 中心裁切模式, fx/fy 不变, cx/cy 偏移
    4K  (3840x2160):  等比缩放模式, 所有参数乘缩放因子

    Parameters
    ----------
    resolution   : str or tuple   "4K", "5.1K", 或 (W, H)
    photo_params : dict           照片模式标定参数, 默认 PHOTO_CALIBRATION
    altitude     : float          飞行高度 (米), 默认 200m

    Returns
    -------
    result : dict
        'K'           : (3, 3) np.float64  内参矩阵
        'dist_coeffs' : (1, 5) np.float64  畸变系数 [k1, k2, p1, p2, k3]
        'image_size'  : (W, H) tuple       视频图像尺寸
        'gsd_cm'      : float              地面采样距离 (厘米/像素)
    """
    if photo_params is None:
        photo_params = PHOTO_CALIBRATION

    # 解析分辨率
    if isinstance(resolution, str):
        if resolution == '5.1K' or resolution == '5.1k':
            W, H = 5120, 2700
            mode = 'crop'
        elif resolution == '4K' or resolution == '4k':
            W, H = 3840, 2160
            mode = 'scale'
        else:
            raise ValueError(
                f"[preprocess] 不支持的分辨率标识: {resolution} "
                f"(可选: '4K', '5.1K')"
            )
    elif isinstance(resolution, (tuple, list)) and len(resolution) == 2:
        W, H = int(resolution[0]), int(resolution[1])
        photo_w, photo_h = photo_params['image_size']
        # 判断模式: 宽高比一致 → 缩放, 否则 → 裁切
        ratio_photo = photo_w / photo_h
        ratio_video = W / H
        if abs(ratio_video - ratio_photo) < 0.01:
            mode = 'scale'
        else:
            mode = 'crop'
    else:
        raise ValueError(
            f"[preprocess] resolution 应为 str('4K'/'5.1K') 或 tuple(W,H), "
            f"实际: {type(resolution)}"
        )

    fx = photo_params['fx']
    fy = photo_params['fy']
    cx = photo_params['cx']
    cy = photo_params['cy']
    photo_w, photo_h = photo_params['image_size']
    dist = np.array(photo_params['dist_coeffs'], dtype=np.float64).reshape(1, 5)

    if mode == 'crop':
        # 5.1K — 中心裁切
        # 水平裁切: (photo_w - W) / 2
        # 垂直裁切: (photo_h - H) / 2
        crop_x = (photo_w - W) / 2.0
        crop_y = (photo_h - H) / 2.0
        fx_v = fx
        fy_v = fy
        cx_v = cx - crop_x
        cy_v = cy - crop_y
        print(f"[preprocess] 5.1K 中心裁切模式: crop_x={crop_x:.0f}, crop_y={crop_y:.0f}")
    else:
        # 4K — 等比缩放
        s = W / photo_w
        fx_v = fx * s
        fy_v = fy * s
        cx_v = cx * s
        cy_v = cy * s
        print(f"[preprocess] 4K 等比缩放模式: scale={s:.5f}")

    # 内参矩阵
    K = np.array([
        [fx_v,   0.0,  cx_v],
        [0.0,  fy_v,  cy_v],
        [0.0,   0.0,  1.0 ]
    ], dtype=np.float64)

    # GSD 计算
    # GSD = pixel_size_um * altitude / focal_length_mm
    # 单位: um * m / mm = 1e-6 * m / 1e-3 m = 1e-3 m = mm → 需要换算
    # pixel_size_um (微米) * altitude (米) / focal_length_mm (毫米)
    # = 1e-6 * altitude / 1e-3 = 1e-3 * altitude (米/像素)
    # = altitude * pixel_size_um / focal_length_mm (米/像素)
    pixel_size = photo_params['pixel_size_um']  # 微米
    focal_mm = photo_params['focal_length_mm']   # 毫米
    gsd_m = pixel_size * 1e-6 * altitude / (focal_mm * 1e-3)  # 米/像素
    gsd_cm = gsd_m * 100.0

    # 如果是缩放模式, 像素等效尺寸也缩放了
    if mode == 'scale':
        s = W / photo_w
        gsd_cm = gsd_cm / s  # 像素变大 → 每像素覆盖更多地面

    result = {
        'K': K,
        'dist_coeffs': dist,
        'image_size': (W, H),
        'gsd_cm': gsd_cm,
    }

    print(f"[preprocess] 视频内参 K:")
    print(f"  fx={fx_v:.2f}  fy={fy_v:.2f}  cx={cx_v:.2f}  cy={cy_v:.2f}")
    print(f"  分辨率: {W}x{H}  GSD: {gsd_cm:.2f} cm/px (高度={altitude}m)")

    # 后置条件检查
    assert K.shape == (3, 3)
    assert K[2, 2] == 1.0
    assert dist.shape == (1, 5)
    assert gsd_cm > 0

    return result


# =====================================================================
#  3. 畸变校正
# =====================================================================

def build_undistort_map(K, dist_coeffs, image_size, alpha=0):
    """
    预计算去畸变 remap 查找表 (仅需计算一次).

    使用 OpenCV Brown-Conrady 模型:
      getOptimalNewCameraMatrix → 获取新内参
      initUndistortRectifyMap   → 生成 remap 查找表

    Parameters
    ----------
    K           : (3, 3) np.float64   原始内参矩阵
    dist_coeffs : (1, 5) np.float64   畸变系数 [k1, k2, p1, p2, k3]
    image_size  : (W, H) tuple        图像宽高
    alpha       : float               自由缩放参数 [0, 1]
                  0 = 裁掉所有黑边 (推荐)
                  1 = 保留所有原图像素 (可能有黑边)

    Returns
    -------
    map1   : (H, W) np.float32  remap X 坐标查找表
    map2   : (H, W) np.float32  remap Y 坐标查找表
    K_new  : (3, 3) np.float64  去畸变后的新内参矩阵
    roi    : (x, y, w, h) tuple 有效区域 (后续处理应使用此区域)
    """
    W, H = image_size
    image_size_cv = (W, H)

    K_in = np.asarray(K, dtype=np.float64)
    dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)

    # 计算新内参和有效 ROI
    K_new, roi = cv2.getOptimalNewCameraMatrix(
        K_in, dist, image_size_cv, alpha, image_size_cv
    )

    # 打印 K vs K_new 差异
    diff = K_new - K_in
    print(f"[undistort] 原始 K:")
    print(f"  fx={K_in[0,0]:.2f}  fy={K_in[1,1]:.2f}  "
          f"cx={K_in[0,2]:.2f}  cy={K_in[1,2]:.2f}")
    print(f"[undistort] 新   K:")
    print(f"  fx={K_new[0,0]:.2f}  fy={K_new[1,1]:.2f}  "
          f"cx={K_new[0,2]:.2f}  cy={K_new[1,2]:.2f}")
    print(f"[undistort] 差异  Δ:")
    print(f"  Δfx={diff[0,0]:.4f}  Δfy={diff[1,1]:.4f}  "
          f"Δcx={diff[0,2]:.4f}  Δcy={diff[1,2]:.4f}")
    print(f"[undistort] 有效 ROI: {roi}  (x, y, w, h)")

    # 预计算 remap 查找表
    map1, map2 = cv2.initUndistortRectifyMap(
        K_in, dist, None, K_new,
        image_size_cv, cv2.CV_32FC1
    )

    # 后置条件
    assert map1.shape == (H, W)
    assert map2.shape == (H, W)
    assert K_new.shape == (3, 3)
    assert len(roi) == 4

    return map1, map2, K_new, roi


def undistort_frame(frame, map1, map2):
    """
    对单帧应用去畸变 remap.

    Parameters
    ----------
    frame : (H, W, 3) uint8   BGR 图像
    map1  : (H, W) float32    remap X 查找表
    map2  : (H, W) float32    remap Y 查找表

    Returns
    -------
    undistorted : (H, W, 3) uint8   去畸变后的图像
    """
    assert frame.ndim == 3, f"[undistort] 期望 3 维图像, 实际 ndim={frame.ndim}"
    H, W = map1.shape
    assert frame.shape[:2] == (H, W), (
        f"[undistort] 帧尺寸 {frame.shape[:2]} 与 map 尺寸 {(H, W)} 不匹配"
    )

    undistorted = cv2.remap(
        frame, map1, map2,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT
    )

    assert undistorted.shape == frame.shape
    return undistorted


def batch_undistort(frames_dir, K, dist_coeffs, image_size,
                   output_dir, alpha=0, max_frames=None,
                   preload_batch_size=1000):
    """
    批量去畸变: 读取帧序列, 逐帧 remap, 保存到输出目录.

    采用分批预加载策略，每次只加载 preload_batch_size 帧到内存，
    处理完释放后再加载下一批，控制内存峰值。

    Parameters
    ----------
    frames_dir   : str or Path     输入帧目录 (PNG 序列)
    K            : (3, 3) array    内参矩阵
    dist_coeffs  : (1, 5) array    畸变系数
    image_size   : (W, H) tuple    图像宽高
    output_dir   : str or Path     输出目录
    alpha        : float           去畸变自由参数 [0, 1]
    max_frames   : int or None     最多处理帧数 (None=全部)
    preload_batch_size : int       每批预加载帧数 (默认 1000)

    Returns
    -------
    output_dir : Path   输出目录路径
    """
    frames_dir = Path(frames_dir)
    output_dir = Path(output_dir)

    # 检查输入目录
    if not frames_dir.exists() or not frames_dir.is_dir():
        raise FileNotFoundError(f"[undistort] 帧目录不存在: {frames_dir}")

    frame_list = sorted(frames_dir.glob('*.png'))
    if not frame_list:
        # 尝试其他格式
        frame_list = sorted(
            list(frames_dir.glob('*.jpg')) +
            list(frames_dir.glob('*.jpeg')) +
            list(frames_dir.glob('*.bmp'))
        )
    if not frame_list:
        raise RuntimeError(f"[undistort] 帧目录中无图像文件: {frames_dir}")

    # 检测输入格式, 输出保持一致
    ext = frame_list[0].suffix  # .png / .jpg / .jpeg

    if max_frames is not None:
        frame_list = frame_list[:max_frames]

    n_frames = len(frame_list)
    print(f"[undistort] 待处理: {n_frames} 帧 (格式: {ext}), "
          f"分批大小: {preload_batch_size}")

    # 构建查找表 (一次性)
    map1, map2, K_new, roi = build_undistort_map(
        K, dist_coeffs, image_size, alpha
    )

    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- 分批预加载 + 多进程并行去畸变 ----
    n_workers = max(1, os.cpu_count() - 1)
    n_batches = (n_frames + preload_batch_size - 1) // preload_batch_size
    done = 0

    for bi in range(n_batches):
        batch_start = bi * preload_batch_size
        batch_end = min(batch_start + preload_batch_size, n_frames)
        batch_files = frame_list[batch_start:batch_end]
        batch_n = len(batch_files)

        print(f"\n[undistort] 批次 {bi + 1}/{n_batches}: "
              f"帧 {batch_start + 1}~{batch_end} ({batch_n} 帧)")

        # 预加载本批次
        frame_cache = preload_frames_raw_batch(batch_files)

        # 构造本批次参数
        chunk_size = max(1, batch_n // (n_workers * 4))
        args_list = [(fp, output_dir, ext) for fp in batch_files]

        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_undistort_worker,
            initargs=(map1, map2, frame_cache)
        ) as executor:
            for ok in executor.map(_undistort_one, args_list, chunksize=chunk_size):
                done += 1
                if not ok:
                    print(f"[undistort] 警告: 第 {done} 帧处理失败")
                if done % 200 == 0 or done == n_frames:
                    print(f"[undistort] 进度: {done}/{n_frames} "
                          f"({done / n_frames * 100:.1f}%)")

        del frame_cache

    # 验证输出
    out_frames = list(output_dir.glob(f'*{ext}'))
    print(f"[undistort] 完成: {len(out_frames)} 帧已保存到 {output_dir}")
    assert len(out_frames) > 0, "[undistort] 输出目录中无帧"

    return output_dir


# =====================================================================
#  多进程去畸变 worker
# =====================================================================

# 子进程全局变量: remap 查找表 (通过 initializer 加载一次, 避免每帧序列化)
_worker_map1 = None
_worker_map2 = None
_worker_frame_cache = None


def _init_undistort_worker(map1, map2, frame_cache=None):
    global _worker_map1, _worker_map2, _worker_frame_cache
    _worker_map1 = map1
    _worker_map2 = map2
    _worker_frame_cache = frame_cache


def _undistort_one(args):
    """
    子进程处理单帧: 读取 → remap → 写入.
    args = (frame_path, output_dir, ext)
    """
    frame_path, output_dir, ext = args
    frame = decode_frame(_worker_frame_cache, frame_path, cv2.IMREAD_COLOR)
    if frame is None:
        return False
    undistorted = cv2.remap(
        frame, _worker_map1, _worker_map2,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT
    )

    out_path = output_dir / (frame_path.stem + ext)
    if ext in ('.jpg', '.jpeg'):
        cv2.imwrite(str(out_path), undistorted, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        cv2.imwrite(str(out_path), undistorted)
    return True

def scan_video_dir(video_dir):
    """
    扫描视频目录，自动匹配视频和 SRT 文件。

    Parameters
    ----------
    video_dir : str or Path
        包含 .MP4/.mp4 和 .SRT/.srt 文件的目录

    Returns
    -------
    list of dict
        每项包含 {'video': Path, 'srt': Path or None, 'stem': str}
        按文件名排序
    """
    video_dir = Path(video_dir)
    if not video_dir.is_dir():
        raise FileNotFoundError(f"[scan] 视频目录不存在: {video_dir}")

    video_exts = {'.mp4', '.avi', '.mov', '.mkv'}
    srt_exts = {'.srt'}

    # 收集视频文件
    videos = {}
    for f in sorted(video_dir.iterdir()):
        if f.is_file() and f.suffix.lower() in video_exts:
            videos[f.stem] = f

    if not videos:
        raise FileNotFoundError(f"[scan] 目录中未找到视频文件: {video_dir}")

    # 按 stem 匹配 SRT
    pairs = []
    for stem, vid in sorted(videos.items()):
        srt_path = None
        for ext in srt_exts:
            candidate = video_dir / (stem + ext)
            if candidate.exists():
                srt_path = candidate
                break
        pairs.append({
            'video': vid,
            'srt': srt_path,
            'stem': stem,
        })

    print(f"[scan] 发现 {len(pairs)} 个视频:")
    for p in pairs:
        srt_status = p['srt'].name if p['srt'] else "无 SRT"
        print(f"  {p['video'].name}  ({p['video'].stat().st_size / 1024**3:.2f} GB)  SRT: {srt_status}")

    return pairs


# =====================================================================
#  SRT 时间戳分组 (自动检测同一段录制的连续视频段)
# =====================================================================

# DJI SRT 中的绝对时间戳正则, 如: 2026-03-04 13:04:27.594
_RE_SRT_DATETIME = re.compile(
    r'(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d{3})'
)


def extract_srt_time_bounds(srt_path):
    """
    提取 DJI SRT 文件的首帧和末帧绝对时间戳.

    Parameters
    ----------
    srt_path : str or Path
        SRT 字幕文件路径

    Returns
    -------
    tuple of (datetime, datetime) or (None, None)
        (首帧时间戳, 末帧时间戳).  解析失败返回 (None, None).
    """
    srt_path = Path(srt_path)
    if not srt_path.exists():
        return (None, None)

    try:
        text = srt_path.read_text(encoding='utf-8', errors='ignore')
        blocks = re.split(r'\n\s*\n', text.strip())
        if not blocks:
            return (None, None)

        first_dt = None
        last_dt = None

        # 首帧: 第一个 block
        m = _RE_SRT_DATETIME.search(blocks[0])
        if m:
            first_dt = datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S.%f')

        # 末帧: 最后一个 block
        m = _RE_SRT_DATETIME.search(blocks[-1])
        if m:
            last_dt = datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S.%f')

        return (first_dt, last_dt)
    except Exception as e:
        print(f"[srt_time] 解析失败 {srt_path.name}: {e}")
        return (None, None)


def group_videos_by_srt_timestamps(pairs, gap_threshold_ms=50):
    """
    按 SRT 时间戳自动分组连续视频段.

    对比相邻 SRT 的末帧时间戳与下一 SRT 的首帧时间戳,
    间隔 < gap_threshold_ms 视为同一段录制的先后段.

    Parameters
    ----------
    pairs : list of dict
        scan_video_dir() 的返回值, 每项含 'video', 'srt', 'stem'.
    gap_threshold_ms : int
        最大间隔阈值 (毫秒), 默认 50ms.

    Returns
    -------
    list of list of dict
        分组后的视频列表, 每个内层列表是一组连续段.
    """
    if not pairs:
        return []

    # 预提取所有 SRT 的时间边界
    bounds = []
    for p in pairs:
        if p['srt'] is not None:
            first_dt, last_dt = extract_srt_time_bounds(p['srt'])
            bounds.append((first_dt, last_dt))
        else:
            bounds.append((None, None))

    # 分组
    groups = []
    current_group = [pairs[0]]

    for i in range(1, len(pairs)):
        prev_last = bounds[i - 1][1]
        curr_first = bounds[i][0]

        should_group = False
        if prev_last is not None and curr_first is not None:
            gap_ms = abs((curr_first - prev_last).total_seconds() * 1000)
            should_group = gap_ms < gap_threshold_ms
            if not should_group:
                print(f"  [group] {pairs[i-1]['stem']} -> {pairs[i]['stem']}: "
                      f"间隔 {gap_ms:.0f}ms >= {gap_threshold_ms}ms, 断开")
            else:
                print(f"  [group] {pairs[i-1]['stem']} -> {pairs[i]['stem']}: "
                      f"间隔 {gap_ms:.0f}ms < {gap_threshold_ms}ms, 合并")
        else:
            print(f"  [group] {pairs[i-1]['stem']} 或 {pairs[i]['stem']}: "
                  f"缺少 SRT, 断开")

        if should_group:
            current_group.append(pairs[i])
        else:
            groups.append(current_group)
            current_group = [pairs[i]]

    groups.append(current_group)

    # 打印分组摘要
    print(f"\n[group] 共 {len(pairs)} 个视频, 分为 {len(groups)} 组:")
    for gi, g in enumerate(groups):
        stems = ' + '.join(seg['stem'] for seg in g)
        label = f"({len(g)} 段合并)" if len(g) > 1 else "(独立)"
        print(f"  组 {gi + 1}: {stems}  {label}")

    return groups


def process_video_group(group, output_root,
                        resolution, photo_params, decode_fmt,
                        undistort_alpha, skip_decode=False):
    """
    处理一组连续视频段 (同一段录制的分段).

    所有段的帧解码到同一个文件夹 (以第一段的 stem 命名),
    帧编号跨段连续.

    Parameters
    ----------
    group : list of dict
        group_videos_by_srt_timestamps() 返回的一组, 每项含
        'video', 'srt', 'stem'.
    其余参数同 process_single_video.

    Returns
    -------
    dict
        处理结果摘要.
    """
    group_stem = group[0]['stem']
    vid_frames_dir = output_root / group_stem / "frames"
    vid_undist_dir = output_root / group_stem / "undistorted"

    seg_names = ' + '.join(seg['stem'] for seg in group)
    print(f"\n{'=' * 60}")
    print(f"[group] 处理组: {seg_names}  ({len(group)} 段)")
    print(f"  帧输出目录: {vid_frames_dir}")
    print(f"  去畸变目录: {vid_undist_dir}")

    # ---- Step 1: 逐段解码, 帧编号连续 ----
    # 清空已有目标目录 (防止重跑时残留文件冲突)
    if vid_frames_dir.exists():
        shutil.rmtree(vid_frames_dir)
    vid_frames_dir.mkdir(parents=True, exist_ok=True)

    frame_offset = 0
    ext = '.' + decode_fmt if decode_fmt not in ('jpg', 'jpeg') else '.jpg'

    for seg_idx, seg in enumerate(group):
        temp_dir = vid_frames_dir / f'_temp_{seg["stem"]}'

        if not skip_decode:
            print(f"  [段 {seg_idx + 1}/{len(group)}] 解码: {seg['video'].name}")
            temp_dir = decode_video_ffmpeg(
                seg['video'], temp_dir, fmt=decode_fmt
            )
        else:
            print(f"  [段 {seg_idx + 1}/{len(group)}] 跳过解码: {seg['stem']}")
            if not temp_dir.exists():
                raise FileNotFoundError(
                    f"帧目录不存在: {temp_dir}"
                )

        # 收集该段帧文件
        seg_frames = sorted(
            list(temp_dir.glob(f'*{ext}')) +
            (list(temp_dir.glob('*.png')) if ext != '.png' else []) +
            (list(temp_dir.glob('*.jpg')) if ext != '.jpg' else [])
        )
        # 去重 (glob 可能重复匹配)
        seen = set()
        unique_frames = []
        for fp in seg_frames:
            if fp.name not in seen:
                seen.add(fp.name)
                unique_frames.append(fp)
        seg_frames = sorted(unique_frames)

        if not seg_frames:
            raise RuntimeError(
                f"[group] 段 {seg['stem']} 无帧文件: {temp_dir}"
            )

        # 实际扩展名
        actual_ext = seg_frames[0].suffix

        # 重命名并移动到组目录, 帧编号连续
        for j, fp in enumerate(seg_frames):
            new_idx = frame_offset + j + 1
            new_name = f'{new_idx:06d}{actual_ext}'
            target = vid_frames_dir / new_name
            shutil.move(str(fp), str(target))
        frame_offset += len(seg_frames)
        print(f"    {seg['stem']}: {len(seg_frames)} 帧 "
              f"(编号 {frame_offset - len(seg_frames) + 1}~{frame_offset})")

        # 清理临时目录
        if temp_dir.exists():
            try:
                temp_dir.rmdir()
            except OSError:
                pass

    print(f"  [group] 合计 {frame_offset} 帧, 输出到 {vid_frames_dir}")

    # ---- Step 2: 自动检测帧分辨率 → 计算内参 ----
    frame_files = sorted(
        list(vid_frames_dir.glob('*.jpg')) +
        list(vid_frames_dir.glob('*.jpeg')) +
        list(vid_frames_dir.glob('*.png'))
    )
    if not frame_files:
        raise RuntimeError(
            f"[preprocess] 帧目录中无图像: {vid_frames_dir}"
        )

    sample = cv2.imread(str(frame_files[0]), cv2.IMREAD_COLOR)
    if sample is None:
        raise RuntimeError(f"[preprocess] 无法读取帧: {frame_files[0]}")

    actual_h, actual_w = sample.shape[:2]
    print(f"  检测帧尺寸: {actual_w}x{actual_h}")

    intrinsics = get_video_intrinsics((actual_w, actual_h), photo_params)
    print(f"  内参 fx={intrinsics['K'][0, 0]:.1f}  "
          f"GSD={intrinsics.get('gsd', 'N/A')}")

    # ---- Step 3: ROI 掩膜 ----
    roi_mask_path = output_root / group_stem / 'roi_masks' / 'roi_mask.npy'
    if roi_mask_path.exists():
        roi_mask = np.load(str(roi_mask_path))
        if roi_mask.shape[:2] != (actual_h, actual_w):
            print(f"  [preprocess] ROI 掩膜尺寸 {roi_mask.shape[:2]} "
                  f"与帧 {actual_h}x{actual_w} 不匹配, 跳过")
        else:
            apply_roi_mask_to_frames(vid_frames_dir, roi_mask_path)
    else:
        print(f"  [preprocess] 未找到 ROI 掩膜: {roi_mask_path}, 跳过")

    # ---- Step 4: 批量去畸变 ----
    batch_undistort(
        frames_dir=vid_frames_dir,
        K=intrinsics['K'],
        dist_coeffs=intrinsics['dist_coeffs'],
        image_size=intrinsics['image_size'],
        output_dir=vid_undist_dir,
        alpha=undistort_alpha,
    )

    return {
        'stem': group_stem,
        'video': str(group[0]['video']),
        'srt': str(group[0]['srt']) if group[0]['srt'] else None,
        'frames_dir': str(vid_frames_dir),
        'undistorted_dir': str(vid_undist_dir),
        'segments': [seg['stem'] for seg in group],
    }


# =====================================================================
#  ROI 掩膜批量应用 (解码后、去畸变前)
# =====================================================================

# 子进程全局变量: ROI 掩膜 + 帧缓存
_worker_roi_mask = None
_worker_roi_frame_cache = None


def _init_roi_mask_worker(mask, frame_cache=None):
    global _worker_roi_mask, _worker_roi_frame_cache
    _worker_roi_mask = mask
    _worker_roi_frame_cache = frame_cache


def apply_roi_mask_to_frames(frames_dir, roi_mask_path, preload_batch_size=1000):
    """对已解码的帧序列批量应用 ROI 掩膜 (原地覆盖).

    将掩膜外的区域涂黑, 只保留道路区域. 在 FFmpeg 解码之后、
    去畸变之前执行. 采用分批预加载策略控制内存峰值.

    Parameters
    ----------
    frames_dir : str or Path
        帧图像目录 (jpg/png).
    roi_mask_path : str or Path
        roi_mask.npy 路径 (uint8, 255=道路).
    preload_batch_size : int
        每批预加载帧数 (默认 1000).

    Returns
    -------
    applied : bool   是否成功应用了掩膜.
    """
    frames_dir = Path(frames_dir)
    roi_mask_path = Path(roi_mask_path)

    if not roi_mask_path.exists():
        print(f"[roi_mask] 未找到掩膜: {roi_mask_path}, 跳过")
        return False

    mask = np.load(str(roi_mask_path))
    print(f"[roi_mask] 加载掩膜: {roi_mask_path}, "
          f"形状 {mask.shape}, 覆盖率 {(mask > 0).sum() / mask.size:.1%}")

    # 额外膨胀: 补偿 cv2.VideoCapture 与 FFmpeg 解码差异 + 无人机移动
    expand_r = 15  # 像素
    expand_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * expand_r + 1, 2 * expand_r + 1))
    mask = cv2.dilate(mask, expand_k, iterations=1)
    # 膨胀后重新填孔
    inv = (mask == 0).astype(np.uint8)
    n_bg, bg_labels, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    border_set = set()
    border_set.update(bg_labels[0, :].tolist())
    border_set.update(bg_labels[-1, :].tolist())
    border_set.update(bg_labels[:, 0].tolist())
    border_set.update(bg_labels[:, -1].tolist())
    border_set.discard(0)
    for i in range(1, n_bg):
        if i not in border_set:
            mask[bg_labels == i] = 255
    print(f"[roi_mask] 膨胀 +{expand_r}px 后覆盖率: "
          f"{(mask > 0).sum() / mask.size:.1%}")

    # 收集帧文件
    frame_list = sorted(
        list(frames_dir.glob('*.jpg')) +
        list(frames_dir.glob('*.jpeg')) +
        list(frames_dir.glob('*.png'))
    )
    if not frame_list:
        print(f"[roi_mask] 帧目录中无图像: {frames_dir}")
        return False

    n_frames = len(frame_list)
    print(f"[roi_mask] 对 {n_frames} 帧应用掩膜, "
          f"分批大小: {preload_batch_size}")

    # ---- 分批预加载 + 多进程并行 ----
    n_workers = max(1, os.cpu_count() - 1)
    n_batches = (n_frames + preload_batch_size - 1) // preload_batch_size
    done = 0

    for bi in range(n_batches):
        batch_start = bi * preload_batch_size
        batch_end = min(batch_start + preload_batch_size, n_frames)
        batch_files = frame_list[batch_start:batch_end]
        batch_n = len(batch_files)

        print(f"\n[roi_mask] 批次 {bi + 1}/{n_batches}: "
              f"帧 {batch_start + 1}~{batch_end} ({batch_n} 帧)")

        frame_cache = preload_frames_raw_batch(batch_files)

        chunk_size = max(1, batch_n // (n_workers * 4))
        args_list = list(batch_files)

        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_roi_mask_worker,
            initargs=(mask, frame_cache),
        ) as executor:
            for _ in executor.map(_apply_mask_one, args_list, chunksize=chunk_size):
                done += 1
                if done % 500 == 0 or done == n_frames:
                    print(f"[roi_mask] 进度: {done}/{n_frames} "
                          f"({done / n_frames * 100:.1f}%)")

        del frame_cache

    print(f"[roi_mask] 完成: {n_frames} 帧已覆盖")
    return True


def _apply_mask_one(args):
    """子进程: 读取帧 → 应用掩膜 → 原地写回."""
    frame_path = args
    frame = decode_frame(_worker_roi_frame_cache, frame_path, cv2.IMREAD_COLOR)
    if frame is None:
        return False
    frame[_worker_roi_mask == 0] = 0
    ext = frame_path.suffix
    if ext in ('.jpg', '.jpeg'):
        cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        cv2.imwrite(str(frame_path), frame)
    return True


def process_single_video(video_path, srt_path, stem, output_root,
                         resolution, photo_params, decode_fmt, undistort_alpha,
                         skip_decode=False):
    """
    处理单个视频: 解码 → 去畸变。

    Parameters
    ----------
    video_path : Path
    srt_path : Path or None
    stem : str, 视频文件名 (不含扩展名)
    output_root : Path, 全局输出根目录 (如 outputs/vedio)
    resolution : str
    photo_params : dict or None
    decode_fmt : str
    undistort_alpha : int
    skip_decode : bool
    """
    # 每个视频使用独立子目录: <video>/frames/, <video>/undistorted/
    vid_frames_dir = output_root / stem / "frames"
    vid_undist_dir = output_root / stem / "undistorted"

    print(f"\n{'=' * 60}")
    print(f"处理视频: {stem}")
    print(f"{'=' * 60}")

    # ---- Step 1: FFmpeg 解码 ----
    if not skip_decode:
        vid_frames_dir = decode_video_ffmpeg(
            video_path, vid_frames_dir, fmt=decode_fmt
        )
    else:
        print(f"  跳过解码, 使用已有帧: {vid_frames_dir}")
        if not vid_frames_dir.exists():
            raise FileNotFoundError(
                f"帧目录不存在: {vid_frames_dir}"
            )

    # ---- Step 2: 自动检测实际帧分辨率 → 计算视频内参 ----
    # 读取第一帧获取真实尺寸, 不盲信配置中的 resolution 标签
    frame_files = sorted(
        list(vid_frames_dir.glob('*.jpg')) +
        list(vid_frames_dir.glob('*.jpeg')) +
        list(vid_frames_dir.glob('*.png'))
    )
    if not frame_files:
        raise RuntimeError(f"[preprocess] 帧目录中无图像: {vid_frames_dir}")

    sample = cv2.imread(str(frame_files[0]), cv2.IMREAD_COLOR)
    if sample is None:
        raise RuntimeError(f"[preprocess] 无法读取帧: {frame_files[0]}")
    actual_h, actual_w = sample.shape[:2]
    actual_resolution = (actual_w, actual_h)

    config_w, config_h = {
        '4K': (3840, 2160), '5.1K': (5120, 2700)
    }.get(resolution, (0, 0))
    if (actual_w, actual_h) != (config_w, config_h):
        print(f"[preprocess] 注意: 配置分辨率 {resolution}={config_w}x{config_h}, "
              f"实际帧={actual_w}x{actual_h}, 使用实际尺寸")

    intrinsics = get_video_intrinsics(actual_resolution, photo_params)

    # ---- Step 3: 在解码帧上直接应用 ROI 掩膜 ----
    roi_mask_path = output_root / stem / 'roi_masks' / 'roi_mask.npy'
    if roi_mask_path.exists():
        roi_mask = np.load(str(roi_mask_path))
        if roi_mask.shape[:2] != (actual_h, actual_w):
            print(f"[preprocess] ROI 掩膜尺寸 {roi_mask.shape[:2]} 与帧 {actual_h}x{actual_w} 不匹配, 跳过")
        else:
            apply_roi_mask_to_frames(vid_frames_dir, roi_mask_path)
    else:
        print(f"[preprocess] 未找到 ROI 掩膜: {roi_mask_path}, 跳过掩膜应用")

    # ---- Step 4: 批量去畸变 (掩膜已在 Step 3 应用, 无需再传) ----
    batch_undistort(
        frames_dir=vid_frames_dir,
        K=intrinsics['K'],
        dist_coeffs=intrinsics['dist_coeffs'],
        image_size=intrinsics['image_size'],
        output_dir=vid_undist_dir,
        alpha=undistort_alpha,
    )

    print(f"  完成: 去畸变帧 → {vid_undist_dir}")
    return {
        'stem': stem,
        'video': str(video_path),
        'srt': str(srt_path) if srt_path else None,
        'frames_dir': str(vid_frames_dir),
        'undistorted_dir': str(vid_undist_dir),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 0: FFmpeg 解码 + 去畸变预处理 (支持批量)"
    )
    parser.add_argument(
        '--video', type=str, default=None,
        help='单个视频路径 (覆盖配置文件, 跳过批量扫描)'
    )
    parser.add_argument(
        '--config', type=str,
        default='configs/video_pipeline.yaml',
        help='管线配置文件路径 (默认: configs/video_pipeline.yaml)'
    )
    parser.add_argument(
        '--skip-decode', action='store_true',
        help='跳过解码步骤, 直接使用已有的帧目录'
    )
    args = parser.parse_args()

    # ---- 加载配置 ----
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"[preprocess] 配置文件不存在: {config_path}")
        print(f"[preprocess] 使用默认参数运行")
        cfg = {}
    else:
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        print(f"[preprocess] 已加载配置: {config_path}")

    # ---- 解析参数 ----
    data_cfg = cfg.get('data', {})
    video_cfg = cfg.get('video', {})
    phase0_cfg = cfg.get('phase0', {})

    output_root = Path(data_cfg.get('output_dir', 'outputs/vedio'))
    resolution = video_cfg.get('resolution', '4K')
    photo_params = video_cfg.get('photo_calibration', None)
    decode_fmt = phase0_cfg.get('decode_format', 'png')
    undistort_alpha = phase0_cfg.get('undistort_alpha', 0)

    # ---- 确定处理模式: 单视频 / 批量 ----
    results = []

    if args.video:
        # 模式 1: 命令行指定单视频
        video_path = Path(args.video)
        srt_path = video_path.with_suffix('.SRT')
        if not srt_path.exists():
            srt_path = video_path.with_suffix('.srt')
        if not srt_path.exists():
            srt_path = None
        result = process_single_video(
            video_path, srt_path, video_path.stem,
            output_root,
            resolution, photo_params, decode_fmt, undistort_alpha,
            skip_decode=args.skip_decode,
        )
        results.append(result)

    elif data_cfg.get('video_path'):
        # 模式 2: 配置文件指定单视频
        video_path = Path(data_cfg['video_path'])
        srt_path = data_cfg.get('srt_path', '')
        srt = Path(srt_path) if srt_path else None
        if srt and not srt.exists():
            srt = None
        result = process_single_video(
            video_path, srt, video_path.stem,
            output_root,
            resolution, photo_params, decode_fmt, undistort_alpha,
            skip_decode=args.skip_decode,
        )
        results.append(result)

    elif data_cfg.get('video_dir'):
        # 模式 3: 批量扫描 video_dir
        video_dir = data_cfg['video_dir']
        pairs = scan_video_dir(video_dir)

        # --- 按 SRT 时间戳自动分组连续视频段 ---
        group_by_srt = phase0_cfg.get('group_by_srt', True)
        if group_by_srt:
            gap_threshold = phase0_cfg.get('srt_gap_threshold_ms', 50)
            print(f"\n[group] 启用 SRT 分组, 间隔阈值: {gap_threshold}ms")
            groups = group_videos_by_srt_timestamps(
                pairs, gap_threshold_ms=gap_threshold
            )
        else:
            groups = [[p] for p in pairs]  # 每个视频独立一组

        for i, group in enumerate(groups):
            group_stems = ' + '.join(seg['stem'] for seg in group)
            print(f"\n[{i + 1}/{len(groups)}] 处理: {group_stems}")
            try:
                if len(group) == 1:
                    # 单视频: 走原有流程
                    pair = group[0]
                    result = process_single_video(
                        pair['video'], pair['srt'], pair['stem'],
                        output_root,
                        resolution, photo_params, decode_fmt, undistort_alpha,
                        skip_decode=args.skip_decode,
                    )
                else:
                    # 多段合并: 走分组流程
                    result = process_video_group(
                        group, output_root,
                        resolution, photo_params, decode_fmt, undistort_alpha,
                        skip_decode=args.skip_decode,
                    )
                results.append(result)
            except Exception as e:
                print(f"  [错误] {group_stems}: {e}")
                import traceback
                traceback.print_exc()
    else:
        print("[preprocess] 错误: 未指定视频来源")
        print("  方式 1: --video <路径>       指定单个视频")
        print("  方式 2: data.video_path      配置文件指定单视频")
        print("  方式 3: data.video_dir       配置文件指定视频目录 (批量)")
        raise SystemExit(1)

    # ---- 汇总 ----
    print(f"\n{'=' * 60}")
    print(f"Phase 0 完成: 共处理 {len(results)} 个视频")
    print(f"{'=' * 60}")
    for r in results:
        print(f"  {r['stem']}: {r['undistorted_dir']}")
        if r['srt']:
            print(f"    SRT: {r['srt']}")

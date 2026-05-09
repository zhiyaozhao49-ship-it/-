# -*- coding: utf-8 -*-
"""
预加载工具模块

在计算开始前将所有需要处理的文件一次性读取到 RAM，
避免计算过程中反复磁盘 I/O（尤其 HDD 场景）。

用法:
    from preload_utils import preload_frames_raw, preload_frames_raw_batch, decode_frame, preload_geotiff
"""

import time
from pathlib import Path

import cv2
import numpy as np


def preload_frames_raw(frames_dir, extensions=('.png', '.jpg', '.jpeg')):
    """预加载目录中所有帧文件的原始字节到 RAM.

    采用与 async_inference.py 相同的策略：存储压缩后的原始字节，
    使用时再通过 cv2.imdecode 解码，比直接存储 numpy 数组节省内存。

    Parameters
    ----------
    frames_dir : str or Path
        帧图像目录
    extensions : tuple
        文件扩展名过滤

    Returns
    -------
    dict
        {str(path): bytes} 帧文件路径到原始字节的映射
    """
    frames_dir = Path(frames_dir)
    if not frames_dir.is_dir():
        print(f"[preload] 警告: 帧目录不存在: {frames_dir}")
        return {}

    frame_files = []
    for ext in extensions:
        frame_files.extend(frames_dir.glob(f'*{ext}'))
    frame_files = sorted(set(frame_files))

    if not frame_files:
        print(f"[preload] 警告: 目录中无图像文件: {frames_dir}")
        return {}

    # 估算压缩后总大小
    sample_size = 0
    sample_count = min(10, len(frame_files))
    for fp in frame_files[:sample_count]:
        sample_size += fp.stat().st_size
    if sample_count > 0:
        est_total_gb = sample_size / sample_count * len(frame_files) / (1024 ** 3)
        if est_total_gb > 50:
            print(f"[preload] 警告: 预估预加载量 {est_total_gb:.1f} GB，"
                  f"内存可能不足")

    print(f"[preload] 预加载 {len(frame_files)} 帧到内存...")
    t0 = time.time()

    frame_cache = {}
    total_bytes = 0
    for fp in frame_files:
        with open(str(fp), 'rb') as f:
            data = f.read()
        frame_cache[str(fp)] = data
        total_bytes += len(data)

    elapsed = time.time() - t0
    gb = total_bytes / (1024 ** 3)
    print(f"[preload] 完成: {len(frame_cache)} 帧, {gb:.1f} GB, "
          f"{elapsed:.1f}s "
          f"({total_bytes / 1024 / 1024 / max(1, elapsed):.0f} MB/s)")
    return frame_cache


def preload_frames_raw_batch(file_list):
    """预加载指定文件列表的原始字节到 RAM (分批版本).

    与 preload_frames_raw 功能相同，但接受文件列表而非目录，
    用于分批预加载以控制内存峰值。

    Parameters
    ----------
    file_list : list of Path or str
        要加载的帧文件路径列表

    Returns
    -------
    dict
        {str(path): bytes} 帧文件路径到原始字节的映射
    """
    frame_cache = {}
    total_bytes = 0
    t0 = time.time()

    for fp in file_list:
        fp = Path(fp)
        data = fp.read_bytes()
        frame_cache[str(fp)] = data
        total_bytes += len(data)

    elapsed = time.time() - t0
    gb = total_bytes / (1024 ** 3)
    print(f"[preload] 批次加载: {len(frame_cache)} 帧, {gb:.1f} GB, "
          f"{elapsed:.1f}s "
          f"({total_bytes / 1024 / 1024 / max(1, elapsed):.0f} MB/s)")
    return frame_cache


def decode_frame(cache, path, flags=cv2.IMREAD_COLOR):
    """从字节缓存解码一帧图像.

    如果缓存中存在则从 RAM 解码，否则回退到磁盘读取。

    Parameters
    ----------
    cache : dict or None
        preload_frames_raw() 返回的缓存字典
    path : str or Path
        帧文件路径（同时在 cache 中作为 key）
    flags : int
        cv2.imread 标志，如 cv2.IMREAD_COLOR, cv2.IMREAD_GRAYSCALE

    Returns
    -------
    ndarray or None
        解码后的图像数组
    """
    key = str(path)
    if cache is not None and key in cache:
        buf = np.frombuffer(cache[key], dtype=np.uint8)
        return cv2.imdecode(buf, flags)
    return cv2.imread(str(path), flags)


def preload_geotiff(ortho_path):
    """一次性读取 GeoTIFF 全部数据到内存.

    将 rasterio.open() 的所有信息一次性提取到 dict 中，
    后续处理直接使用内存数据，避免反复磁盘访问。

    Parameters
    ----------
    ortho_path : str or Path
        正射图 GeoTIFF 文件路径

    Returns
    -------
    dict
        data     : ndarray (C, H, W)  波段数据
        img      : ndarray (H, W, C)  OpenCV 格式图像
        transform: rasterio.Affine    仿射变换参数
        crs      : rasterio.crs.CRS   坐标参考系
        bounds   : rasterio.coords.Bounds
        height   : int
        width    : int
        count    : int                波段数
        gsd      : float              地面采样距离 (米/像素)
        profile  : dict               rasterio profile
    """
    try:
        import rasterio
    except ImportError:
        raise ImportError("[preload] 需要 rasterio 来读取 GeoTIFF: pip install rasterio")

    ortho_path = Path(ortho_path)
    if not ortho_path.exists():
        raise FileNotFoundError(f"[preload] GeoTIFF 不存在: {ortho_path}")

    print(f"[preload] 预加载 GeoTIFF: {ortho_path}")
    t0 = time.time()

    with rasterio.open(str(ortho_path)) as src:
        n_bands = src.count
        bands_to_read = list(range(1, min(n_bands, 3) + 1))
        data = src.read(bands_to_read)  # (C, H, W)
        result = {
            'data': data,
            'transform': src.transform,
            'crs': src.crs,
            'bounds': src.bounds,
            'height': src.height,
            'width': src.width,
            'count': n_bands,
            'gsd': abs(src.transform.a),
            'profile': dict(src.profile),
        }

    # 转换为 (H, W, C) 供 OpenCV 使用
    img = np.transpose(data, (1, 2, 0))
    result['img'] = img

    elapsed = time.time() - t0
    gb = data.nbytes / (1024 ** 3)
    print(f"[preload] GeoTIFF 加载完成: {result['width']}x{result['height']}, "
          f"{n_bands} 波段, {gb:.1f} GB, {elapsed:.1f}s")
    return result

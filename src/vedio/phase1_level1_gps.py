# -*- coding: utf-8 -*-
"""
Phase 1 Level 1: GPS 粗对齐模块

功能:
  - DJI Mavic 3 SRT 字幕文件解析 (逐帧 GPS / 高度 / 云台角度)
  - WGS84 经纬度 → UTM 投影坐标转换
  - 利用 GPS + 云台偏航角计算初始 Homography H_coarse
  - 根据 H_coarse 裁剪并降采样正射 GeoTIFF, 为 Level 2 准备输入

参考文献: src/vedio/VEDIO_README.md 第 4 节
"""

import re
import argparse
import numpy as np
import cv2
import rasterio
from rasterio.transform import Affine
from pyproj import Transformer
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

from preload_utils import preload_geotiff


# ===========================================================================
# 1. SRT 字幕解析
# ===========================================================================

def parse_srt(srt_path):
    """
    解析 DJI Mavic 3 SRT 字幕文件, 逐帧提取遥测数据。

    参数
    ----------
    srt_path : str 或 Path
        SRT 文件路径

    返回
    -------
    list of dict
        每帧一个 dict, 包含:
          frame_idx  : int    帧序号 (从 1 开始)
          lat        : float  纬度 WGS84 (度)
          lon        : float  经度 WGS84 (度)
          rel_alt    : float  相对起飞点高度 (米)
          abs_alt    : float  绝对高度 (米)
          gb_yaw     : float  云台偏航角 (度, 正北=0, 顺时针正)
          gb_pitch   : float  云台俯仰角 (度, -90=垂直朝下)
          gb_roll    : float  云台横滚角 (度)
          timestamp  : str    SRT 时间戳字符串

    示例
    -------
    SRT 格式::

        1
        00:00:00,000 --> 00:00:00,033
        <font size="36">SrtCnt:1, DiffTime:33ms
        2024-XX-XX XX:XX:XX.XXX
        [iso: 100] [shutter: 1/1000.0] [fnum: 280] [ev: 0]
        [color_md: default] [focal_len: 240]
        [latitude: 30.XXXXXX] [longitude: 120.XXXXXX] [rel_alt: 200.100]
        [abs_alt: 207.345] [gb_yaw: 45.2] [gb_pitch: -89.9] [gb_roll: 0.1]
        </font>
    """
    srt_path = Path(srt_path)
    if not srt_path.exists():
        raise FileNotFoundError(f"[parse_srt] SRT 文件不存在: {srt_path}")

    text = srt_path.read_text(encoding="utf-8", errors="ignore")
    print(f"[parse_srt] 读取 SRT 文件: {srt_path}  ({len(text)} 字符)")

    # 按空行分割为 SRT 块
    blocks = re.split(r"\n\s*\n", text.strip())
    results = []

    # 预编译正则
    re_frame = re.compile(r"(\d+)\s*\n")
    re_timestamp = re.compile(r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})")
    re_srtcnt = re.compile(r"SrtCnt:\s*(\d+)")
    re_lat = re.compile(r"\[latitude:\s*([-\d.]+)\]")
    re_lon = re.compile(r"\[longitude:\s*([-\d.]+)\]")
    re_rel_alt = re.compile(r"rel_alt:\s*([-\d.]+)")
    re_abs_alt = re.compile(r"abs_alt:\s*([-\d.]+)")
    re_yaw = re.compile(r"\[gb_yaw:\s*([-\d.]+)\]")
    re_pitch = re.compile(r"\[gb_pitch:\s*([-\d.]+)\]")
    re_roll = re.compile(r"\[gb_roll:\s*([-\d.]+)\]")

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # 提取时间戳
        m_ts = re_timestamp.search(block)
        timestamp = m_ts.group(1) if m_ts else ""

        # 提取帧号
        m_frame = re_frame.search(block)
        m_srtcnt = re_srtcnt.search(block)
        frame_idx = int(m_srtcnt.group(1)) if m_srtcnt else (
            int(m_frame.group(1)) if m_frame else len(results) + 1
        )

        # 提取遥测字段
        m_lat = re_lat.search(block)
        m_lon = re_lon.search(block)
        m_rel = re_rel_alt.search(block)
        m_abs = re_abs_alt.search(block)
        m_yaw = re_yaw.search(block)
        m_pitch = re_pitch.search(block)
        m_roll = re_roll.search(block)

        # 必须有经纬度
        if not (m_lat and m_lon):
            continue

        entry = {
            "frame_idx": frame_idx,
            "lat": float(m_lat.group(1)),
            "lon": float(m_lon.group(1)),
            "rel_alt": float(m_rel.group(1)) if m_rel else 0.0,
            "abs_alt": float(m_abs.group(1)) if m_abs else 0.0,
            "gb_yaw": float(m_yaw.group(1)) if m_yaw else 0.0,
            "gb_pitch": float(m_pitch.group(1)) if m_pitch else -90.0,
            "gb_roll": float(m_roll.group(1)) if m_roll else 0.0,
            "timestamp": timestamp,
        }
        results.append(entry)

    print(f"[parse_srt] 成功解析 {len(results)} 条帧遥测记录")
    if results:
        print(f"[parse_srt] 首帧: idx={results[0]['frame_idx']}, "
              f"lat={results[0]['lat']:.6f}, lon={results[0]['lon']:.6f}, "
              f"rel_alt={results[0]['rel_alt']:.1f}m, "
              f"gb_yaw={results[0]['gb_yaw']:.1f}°, "
              f"gb_pitch={results[0]['gb_pitch']:.1f}°")
    return results


# ===========================================================================
# 2. GPS → UTM 坐标转换
# ===========================================================================

def gps_to_utm(lat, lon, target_crs=None):
    """
    将 WGS84 经纬度转换到 UTM (或指定) 投影坐标。

    参数
    ----------
    lat : float
        纬度 (度, WGS84)
    lon : float
        经度 (度, WGS84)
    target_crs : str, int 或 None
        目标坐标系 EPSG 编码, 如 "EPSG:32650"。
        若为 None, 根据 lon 自动推算 UTM zone。

    返回
    -------
    tuple (easting, northing)
        投影坐标 (米)
    """
    if target_crs is None:
        # 自动推算 UTM zone
        zone_number = int((lon + 180) / 6) + 1
        hemisphere = "north" if lat >= 0 else "south"
        if hemisphere == "north":
            epsg_code = 32600 + zone_number
        else:
            epsg_code = 32700 + zone_number
        target_crs = f"EPSG:{epsg_code}"
        print(f"[gps_to_utm] 自动检测 UTM zone: {target_crs}  "
              f"(lat={lat:.4f}, lon={lon:.4f})")

    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    easting, northing = transformer.transform(lon, lat)
    return (easting, northing)


# ===========================================================================
# 3. 正射图元数据读取
# ===========================================================================

def read_ortho_metadata(ortho_path):
    """
    读取正射 GeoTIFF 元数据。

    参数
    ----------
    ortho_path : str 或 Path
        正射 GeoTIFF 文件路径

    返回
    -------
    dict
        transform   : rasterio.Affine  仿射变换参数
        crs         : rasterio.crs.CRS 坐标参考系
        bounds      : rasterio.coords.Bounds  覆盖范围
        shape       : tuple (height, width)
        gsd         : float  地面采样间距 (米/像素), 取 x 方向
        width       : int
        height      : int
        pixel_size_x: float  x 方向像素尺寸 (米)
        pixel_size_y: float  y 方向像素尺寸 (米, 通常为负)
        origin_x    : float  左上角 x (米)
        origin_y    : float  左上角 y (米)
    """
    ortho_path = Path(ortho_path)
    if not ortho_path.exists():
        raise FileNotFoundError(f"[read_ortho_metadata] 正射图不存在: {ortho_path}")

    with rasterio.open(str(ortho_path)) as src:
        transform = src.transform
        crs = src.crs
        bounds = src.bounds
        height, width = src.height, src.width

    # GeoTIFF 仿射参数
    pixel_size_x = transform.a   # x 方向像素尺寸 (米), 通常正值
    pixel_size_y = transform.e   # y 方向像素尺寸 (米), 通常负值
    origin_x = transform.c       # 左上角 x (米)
    origin_y = transform.f       # 左上角 y (米)

    gsd = abs(pixel_size_x)

    meta = {
        "transform": transform,
        "crs": crs,
        "bounds": bounds,
        "shape": (height, width),
        "gsd": gsd,
        "width": width,
        "height": height,
        "pixel_size_x": pixel_size_x,
        "pixel_size_y": pixel_size_y,
        "origin_x": origin_x,
        "origin_y": origin_y,
    }

    print(f"[read_ortho_metadata] 正射图: {ortho_path}")
    print(f"  尺寸: {width} x {height} 像素")
    print(f"  CRS: {crs}")
    print(f"  GSD: {gsd*100:.2f} cm/像素")
    print(f"  范围: [{bounds.left:.1f}, {bounds.bottom:.1f}] ~ "
          f"[{bounds.right:.1f}, {bounds.top:.1f}] 米")
    return meta


# ===========================================================================
# 4. 初始 Homography 计算 (含旋转)
# ===========================================================================

def compute_h_coarse(gps_utm, altitude, gb_yaw_rad, video_size, ortho_transform,
                     gsd_video_override=None):
    """
    计算 GPS 粗对齐 Homography 矩阵 (含云台偏航旋转)。

    变换公式::

        p_ortho = scale * R(theta) * p_video + t

    其中:
      scale     = GSD_video / GSD_ortho
      R(theta)  = [[cos(theta), -sin(theta)],
                   [sin(theta),  cos(theta)]]
      t         = ortho_center - scale * R(theta) * video_center

    参数
    ----------
    gps_utm : tuple (easting, northing)
        无人机在投影坐标系下的位置 (米)
    altitude : float
        飞行高度 (米), 用于计算 GSD
    gb_yaw_rad : float
        云台偏航角 (弧度), 正北=0, 顺时针正
    video_size : tuple (width, height)
        视频帧分辨率 (像素)
    ortho_transform : rasterio.Affine
        正射图仿射变换参数
    gsd_video_override : float, optional
        调用方预计算的视频 GSD (m/像素)。优先使用此值，
        避免内部用硬编码 pixel_size 重算导致 4K/5.1K 误差。
        正射图仿射变换参数

    返回
    -------
    np.ndarray
        3x3 单应性矩阵, 将视频像素坐标映射到正射图像素坐标
    """
    utm_x, utm_y = gps_utm
    vid_w, vid_h = video_size

    # ---- 正射图参数 ----
    gsd_ortho = abs(ortho_transform.a)   # 米/像素
    origin_x = ortho_transform.c
    origin_y = ortho_transform.f
    pixel_size_y = ortho_transform.e     # 通常为负

    # GPS UTM 坐标 → 正射图像素坐标 (正射图中心)
    # 注意: GeoTIFF y 轴像素尺寸为负 (向下为正)
    ortho_cx = (utm_x - origin_x) / ortho_transform.a
    ortho_cy = (utm_y - origin_y) / pixel_size_y

    # ---- 视频 GSD 计算 ----
    if gsd_video_override is not None:
        # 调用方已正确计算（区分了 4K 缩放/5.1K 裁切），直接使用
        gsd_video = gsd_video_override
    else:
        # 回退: 内部用照片像素尺寸计算（对 5.1K 裁切正确，对 4K 缩放偏小）
        pixel_size_um = 3.39449   # 微米
        focal_length_mm = 12.5007 # 毫米
        gsd_video = pixel_size_um * 1e-6 * altitude / (focal_length_mm * 1e-3)
    # gsd_video 单位: 米/像素

    # 缩放比
    scale = gsd_video / gsd_ortho

    print(f"[compute_h_coarse] 参数:")
    print(f"  GPS UTM: ({utm_x:.2f}, {utm_y:.2f}) 米")
    print(f"  altitude: {altitude:.1f} 米")
    print(f"  gb_yaw: {np.degrees(gb_yaw_rad):.1f}°")
    print(f"  video_size: {vid_w} x {vid_h}")
    print(f"  GSD_video: {gsd_video*100:.2f} cm/像素")
    print(f"  GSD_ortho: {gsd_ortho*100:.2f} cm/像素")
    print(f"  scale: {scale:.4f}")
    print(f"  ortho_center: ({ortho_cx:.1f}, {ortho_cy:.1f}) 像素")

    # ---- 旋转矩阵 ----
    c = np.cos(gb_yaw_rad)
    s = np.sin(gb_yaw_rad)

    # ---- 视频帧中心 ----
    vid_cx = vid_w / 2.0
    vid_cy = vid_h / 2.0

    # ---- H_coarse 构建 ----
    # p_ortho = scale * R(theta) * p_video + t
    # H = [[scale*cos, -scale*sin, tx],
    #      [scale*sin,  scale*cos, ty],
    #      [0,          0,         1 ]]
    # tx = ortho_cx - scale * (c * vid_cx - s * vid_cy)
    # ty = ortho_cy - scale * (s * vid_cx + c * vid_cy)

    k = scale
    tx = ortho_cx - k * (c * vid_cx - s * vid_cy)
    ty = ortho_cy - k * (s * vid_cx + c * vid_cy)

    H = np.array([
        [k * c, -k * s, tx],
        [k * s,  k * c, ty],
        [0.0,    0.0,   1.0],
    ], dtype=np.float64)

    print(f"[compute_h_coarse] H_coarse 矩阵:")
    print(f"  [{H[0,0]:.4f}, {H[0,1]:.4f}, {H[0,2]:.1f}]")
    print(f"  [{H[1,0]:.4f}, {H[1,1]:.4f}, {H[1,2]:.1f}]")
    print(f"  [{H[2,0]:.4f}, {H[2,1]:.4f}, {H[2,2]:.1f}]")

    return H


# ===========================================================================
# 5. 正射图裁剪与降采样
# ===========================================================================

def crop_and_resample_ortho(ortho_path, H_coarse, video_size, gsd_video,
                            expand_ratio=0.2, ortho_preloaded=None):
    """
    根据 H_coarse 裁剪正射图并降采样, 使其 GSD 与视频匹配。

    步骤:
      1. 将视频四角通过 H_coarse 投影到正射图像素坐标
      2. 取外接矩形, 向外扩展 expand_ratio
      3. 若正射图比视频覆盖范围小, 则取整个正射图
      4. 降采样到与视频 GSD 匹配的分辨率
      5. 记录裁剪偏移和缩放因子

    参数
    ----------
    ortho_path : str 或 Path
        正射 GeoTIFF 路径
    H_coarse : np.ndarray, shape (3, 3)
        粗对齐单应性矩阵 (视频像素 → 正射图像素)
    video_size : tuple (width, height)
        视频帧分辨率
    gsd_video : float
        视频 GSD (米/像素)
    expand_ratio : float
        裁剪区域外扩比例 (默认 0.2 = 20%)

    返回
    -------
    dict
        ortho_crop     : np.ndarray, shape (new_h, new_w, 3) 或 (new_h, new_w)
                          裁剪+降采样后的正射图 (BGR 或 灰度)
        crop_offset    : tuple (dx, dy)  裁剪区域在原始正射图中的左上角偏移 (像素)
        crop_scale     : float  降采样缩放因子 (crop_scale < 1 表示降采样)
        ortho_transform: rasterio.Affine  原始正射图仿射变换
        ortho_crs      : rasterio.crs.CRS  原始正射图坐标系
    """
    ortho_path = Path(ortho_path)
    vid_w, vid_h = video_size

    # ---- 读取正射图 (优先使用预加载数据) ----
    if ortho_preloaded is not None:
        ortho_img = ortho_preloaded['img']
        ortho_transform = ortho_preloaded['transform']
        ortho_crs = ortho_preloaded['crs']
        ortho_h = ortho_preloaded['height']
        ortho_w = ortho_preloaded['width']
        gsd_ortho = ortho_preloaded['gsd']
        n_bands = ortho_preloaded['count']
    else:
        with rasterio.open(str(ortho_path)) as src:
            ortho_transform = src.transform
            ortho_crs = src.crs
            ortho_h = src.height
            ortho_w = src.width
            gsd_ortho = abs(ortho_transform.a)

            n_bands = src.count
            bands_to_read = list(range(1, min(n_bands, 3) + 1))
            ortho_data = src.read(bands_to_read)  # shape: (C, H, W)
            ortho_img = np.transpose(ortho_data, (1, 2, 0))

    print(f"[crop_and_resample_ortho] 正射图尺寸: {ortho_w} x {ortho_h}, "
          f"波段: {n_bands}, GSD: {gsd_ortho*100:.2f} cm/像素")

    # ---- 视频四角投影到正射图 ----
    corners_video = np.array([
        [0,     0,     1],   # 左上
        [vid_w, 0,     1],   # 右上
        [vid_w, vid_h, 1],   # 右下
        [0,     vid_h, 1],   # 左下
    ], dtype=np.float64).T   # shape (3, 4)

    corners_ortho_h = H_coarse @ corners_video   # shape (3, 4)
    corners_ortho = corners_ortho_h[:2] / corners_ortho_h[2:3]  # shape (2, 4)

    # 外接矩形
    x_min_proj = corners_ortho[0].min()
    x_max_proj = corners_ortho[0].max()
    y_min_proj = corners_ortho[1].min()
    y_max_proj = corners_ortho[1].max()

    # 扩展
    w_proj = x_max_proj - x_min_proj
    h_proj = y_max_proj - y_min_proj
    x_min_proj -= w_proj * expand_ratio
    x_max_proj += w_proj * expand_ratio
    y_min_proj -= h_proj * expand_ratio
    y_max_proj += h_proj * expand_ratio

    # ---- 限制在正射图范围内 ----
    x_min = max(0, int(np.floor(x_min_proj)))
    y_min = max(0, int(np.floor(y_min_proj)))
    x_max = min(ortho_w, int(np.ceil(x_max_proj)))
    y_max = min(ortho_h, int(np.ceil(y_max_proj)))

    # 检查是否正射图比视频覆盖范围小
    if (x_max - x_min) >= ortho_w and (y_max - y_min) >= ortho_h:
        # 整个正射图都在视频范围内, 取全部
        x_min, y_min = 0, 0
        x_max, y_max = ortho_w, ortho_h
        print("[crop_and_resample_ortho] 正射图完全在视频覆盖范围内, 取全部")

    crop_w = x_max - x_min
    crop_h = y_max - y_min

    if crop_w <= 0 or crop_h <= 0:
        raise ValueError("[crop_and_resample_ortho] 裁剪区域无效: "
                         f"({x_min}, {y_min}) ~ ({x_max}, {y_max})")

    print(f"[crop_and_resample_ortho] 裁剪区域: "
          f"({x_min}, {y_min}) ~ ({x_max}, {y_max}), "
          f"尺寸: {crop_w} x {crop_h} 像素")

    # ---- 裁剪 ----
    crop_img = ortho_img[y_min:y_max, x_min:x_max].copy()

    # ---- 降采样到视频 GSD ----
    # crop_scale = GSD_ortho / GSD_video
    # 降采样后尺寸 = 原始尺寸 * crop_scale
    crop_scale = gsd_ortho / gsd_video

    new_w = max(1, int(round(crop_w * crop_scale)))
    new_h = max(1, int(round(crop_h * crop_scale)))

    print(f"[crop_and_resample_ortho] 降采样: "
          f"scale={crop_scale:.4f}, "
          f"新尺寸: {new_w} x {new_h}")

    if new_w != crop_w or new_h != crop_h:
        interpolation = cv2.INTER_AREA if crop_scale < 1.0 else cv2.INTER_LINEAR
        if crop_img.shape[2] == 1:
            crop_resampled = cv2.resize(crop_img, (new_w, new_h),
                                        interpolation=interpolation)
        else:
            crop_resampled = cv2.resize(crop_img, (new_w, new_h),
                                        interpolation=interpolation)
    else:
        crop_resampled = crop_img
        crop_scale = 1.0

    result = {
        "ortho_crop": crop_resampled,
        "crop_offset": (x_min, y_min),
        "crop_scale": crop_scale,
        "ortho_transform": ortho_transform,
        "ortho_crs": ortho_crs,
    }

    print(f"[crop_and_resample_ortho] 输出 ortho_crop 形状: {crop_resampled.shape}")
    print(f"  crop_offset: ({x_min}, {y_min})")
    print(f"  crop_scale: {crop_scale:.4f}")

    return result


# ===========================================================================
# 6. 完整 Level 1 流水线
# ===========================================================================

def run_level1(srt_path, ortho_path, video_resolution, altitude=None, config=None):
    """
    Level 1 完整流水线: SRT 解析 → GPS 粗对齐 → 正射图裁剪。

    参数
    ----------
    srt_path : str 或 Path
        SRT 字幕文件路径
    ortho_path : str 或 Path
        正射 GeoTIFF 路径
    video_resolution : str 或 tuple
        视频分辨率标识 "4K" / "5.1K", 或直接传 (width, height)
    altitude : float 或 None
        飞行高度 (米)。若 None, 从 SRT 数据取中位数 rel_alt
    config : dict 或 None
        配置字典 (可从 video_pipeline.yaml 加载)

    返回
    -------
    dict
        H_coarse       : np.ndarray (3,3)  视频像素 → 正射图像素
        ortho_crop      : np.ndarray        裁剪+降采样后的正射图
        crop_offset     : tuple (dx, dy)    裁剪偏移
        crop_scale      : float             降采样缩放因子
        ortho_metadata  : dict              正射图元数据
        gps_data        : list of dict      SRT 解析结果
        gsd_video       : float             视频 GSD (米/像素)
    """
    print("=" * 60)
    print("[run_level1] 开始 Level 1: GPS 粗对齐流水线")
    print("=" * 60)

    # ---- 加载配置 ----
    if config is None:
        config = {}
    phase1_cfg = config.get("phase1", {}).get("level1", {})
    video_cfg = config.get("video", {})
    calib_cfg = video_cfg.get("photo_calibration", {})

    expand_ratio = phase1_cfg.get("crop_expand_ratio", 0.2)

    # ---- 确定视频分辨率 ----
    if isinstance(video_resolution, str):
        res_name = video_resolution.upper().replace(" ", "")
        if res_name in ("4K", "4.0K", "3840X2160"):
            vid_w, vid_h = 3840, 2160
            res_label = "4K"
        elif res_name in ("5.1K", "5K", "5120X2700"):
            vid_w, vid_h = 5120, 2700
            res_label = "5.1K"
        else:
            # 尝试解析为 "WxH" 格式
            m = re.match(r"(\d+)[Xx](\d+)", res_name)
            if m:
                vid_w, vid_h = int(m.group(1)), int(m.group(2))
                res_label = f"{vid_w}x{vid_h}"
            else:
                raise ValueError(f"[run_level1] 无法解析视频分辨率: {video_resolution}")
    else:
        vid_w, vid_h = video_resolution
        res_label = f"{vid_w}x{vid_h}"

    video_size = (vid_w, vid_h)
    print(f"[run_level1] 视频分辨率: {res_label} ({vid_w} x {vid_h})")

    # ---- 步骤 1: 解析 SRT ----
    gps_data = parse_srt(srt_path)
    if not gps_data:
        raise ValueError("[run_level1] SRT 文件解析结果为空, 无法继续")

    # ---- 步骤 2: 确定参考帧 GPS ----
    # 取中间帧作为参考 (避开起飞和降落阶段)
    ref_idx = len(gps_data) // 2
    ref_frame = gps_data[ref_idx]
    print(f"[run_level1] 参考帧 #{ref_frame['frame_idx']} "
          f"(索引 {ref_idx}/{len(gps_data)-1})")
    print(f"  GPS: ({ref_frame['lat']:.6f}, {ref_frame['lon']:.6f})")
    print(f"  rel_alt: {ref_frame['rel_alt']:.1f} m, "
          f"gb_yaw: {ref_frame['gb_yaw']:.1f}°, "
          f"gb_pitch: {ref_frame['gb_pitch']:.1f}°")

    # 飞行高度
    if altitude is None:
        altitude = ref_frame["rel_alt"]
        print(f"[run_level1] 使用 SRT 高度: {altitude:.1f} m")

    # ---- 步骤 3: 预加载正射图到内存 ----
    ortho_preloaded = preload_geotiff(ortho_path)
    ortho_meta = read_ortho_metadata(ortho_path)
    ortho_crs = ortho_meta["crs"]

    # ---- 步骤 4: GPS → UTM ----
    target_crs_str = None
    if ortho_crs is not None:
        target_crs_str = ortho_crs.to_wkt()
        print(f"[run_level1] 目标 CRS: {ortho_crs} (从正射图读取)")
    gps_utm = gps_to_utm(ref_frame["lat"], ref_frame["lon"],
                         target_crs=ortho_crs)
    print(f"[run_level1] GPS → UTM: ({gps_utm[0]:.2f}, {gps_utm[1]:.2f}) 米")

    # ---- 步骤 5: 计算 GSD_video ----
    pixel_size_um = calib_cfg.get("pixel_size_um", 3.39449)
    focal_length_mm = calib_cfg.get("focal_length_mm", 12.5007)

    # 4K 为等比缩放, 等效像素尺寸需除以缩放因子
    # 5.1K 为中心裁切, 像素尺寸不变
    if res_label == "4K":
        scale_factor = vid_w / calib_cfg.get("image_size", [5280, 2970])[0]
        effective_pixel_um = pixel_size_um / scale_factor
    else:
        # 5.1K 或其他: 不缩放像素尺寸
        effective_pixel_um = pixel_size_um

    gsd_video = effective_pixel_um * 1e-6 * altitude / (focal_length_mm * 1e-3)
    print(f"[run_level1] 视频 GSD: {gsd_video*100:.2f} cm/像素")

    # ---- 步骤 6: 计算 H_coarse ----
    gb_yaw_rad = np.deg2rad(ref_frame["gb_yaw"])
    H_coarse = compute_h_coarse(
        gps_utm=gps_utm,
        altitude=altitude,
        gb_yaw_rad=gb_yaw_rad,
        video_size=video_size,
        ortho_transform=ortho_meta["transform"],
        gsd_video_override=gsd_video,
    )

    # ---- 步骤 7: 裁剪+降采样正射图 (使用预加载数据) ----
    crop_result = crop_and_resample_ortho(
        ortho_path=ortho_path,
        H_coarse=H_coarse,
        video_size=video_size,
        gsd_video=gsd_video,
        expand_ratio=expand_ratio,
        ortho_preloaded=ortho_preloaded,
    )

    # ---- 汇总输出 ----
    result = {
        "H_coarse": H_coarse,
        "ortho_crop": crop_result["ortho_crop"],
        "crop_offset": crop_result["crop_offset"],
        "crop_scale": crop_result["crop_scale"],
        "ortho_metadata": ortho_meta,
        "gps_data": gps_data,
        "gsd_video": gsd_video,
        "ref_frame": ref_frame,
        "ref_gps_utm": gps_utm,
        "video_size": video_size,
    }

    print("=" * 60)
    print("[run_level1] Level 1 完成")
    print(f"  H_coarse 形状: {H_coarse.shape}")
    print(f"  ortho_crop 形状: {crop_result['ortho_crop'].shape}")
    print(f"  crop_offset: {crop_result['crop_offset']}")
    print(f"  crop_scale: {crop_result['crop_scale']:.4f}")
    print(f"  GSD_video: {gsd_video*100:.2f} cm/像素")
    print("=" * 60)

    return result


# ===========================================================================
# 辅助: 加载配置文件
# ===========================================================================

def load_config(config_path):
    """
    加载 YAML 配置文件。

    参数
    ----------
    config_path : str 或 Path

    返回
    -------
    dict
    """
    config_path = Path(config_path)
    if not config_path.exists():
        print(f"[load_config] 配置文件不存在: {config_path}, 使用空配置")
        return {}
    if yaml is None:
        print("[load_config] pyyaml 未安装, 无法加载配置, 使用空配置")
        return {}
    with open(str(config_path), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    print(f"[load_config] 已加载配置: {config_path}")
    return cfg or {}


# ===========================================================================
# 命令行入口
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 1 Level 1: GPS 粗对齐 — SRT 解析 + 正射图裁剪"
    )
    parser.add_argument(
        "--srt", type=str, required=True,
        help="DJI SRT 字幕文件路径"
    )
    parser.add_argument(
        "--ortho", type=str, required=True,
        help="正射 GeoTIFF 文件路径"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="YAML 配置文件路径 (可选)"
    )
    parser.add_argument(
        "--resolution", type=str, default=None,
        help="视频分辨率: 4K / 5.1K (默认从 YAML 配置读取, 回退 4K)"
    )
    parser.add_argument(
        "--altitude", type=float, default=None,
        help="飞行高度 (米), 不指定则从 SRT 读取"
    )
    parser.add_argument(
        "--save-dir", type=str, default=None,
        help="保存输出结果的目录 (可选)"
    )

    args = parser.parse_args()

    # 加载配置
    if args.config:
        cfg = load_config(args.config)
    else:
        _default_yaml = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'
        cfg = load_config(str(_default_yaml)) if _default_yaml.exists() else {}

    # 从 YAML 配置读取分辨率（仅在 CLI 未显式指定时覆盖）
    if args.resolution is None:
        yaml_resolution = cfg.get('video', {}).get('resolution', None)
        if yaml_resolution is not None:
            args.resolution = yaml_resolution
            print(f"[main] 从 YAML 配置读取分辨率: {args.resolution}")
        else:
            args.resolution = "4K"
            print(f"[main] 使用默认分辨率: {args.resolution}")

    # 运行 Level 1
    result = run_level1(
        srt_path=args.srt,
        ortho_path=args.ortho,
        video_resolution=args.resolution,
        altitude=args.altitude,
        config=cfg,
    )

    # 可选: 保存结果
    if args.save_dir:
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # 保存 H_coarse
        h_path = save_dir / "H_coarse.npy"
        np.save(str(h_path), result["H_coarse"])
        print(f"[main] 已保存 H_coarse → {h_path}")

        # 保存裁剪后的正射图
        crop_path = save_dir / "ortho_crop.png"
        cv2.imwrite(str(crop_path), result["ortho_crop"])
        print(f"[main] 已保存 ortho_crop → {crop_path}")

        # 保存裁剪参数
        params_path = save_dir / "crop_params.npz"
        np.savez(str(params_path),
                 crop_offset=np.array(result["crop_offset"]),
                 crop_scale=result["crop_scale"],
                 gsd_video=result["gsd_video"])
        print(f"[main] 已保存裁剪参数 → {params_path}")

    print("[main] 完成")

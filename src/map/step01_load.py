# src/map/step01_load.py
"""
Step 1: 加载彩色指数图 + 建立坐标系

重要: GeoTIFF 必须用 rasterio 读取, 不能用 cv2.imread
     (cv2 可能读到内嵌的overview缩略图, 导致分辨率错误)
"""

import numpy as np
import rasterio
from pyproj import Transformer
import cv2
from pathlib import Path


def load_index_map(tif_path):
    """
    加载 Pix4D 生成的彩色指数图.
    
    始终使用 rasterio 读取原始分辨率数据.

    Returns
    -------
    bgr   : (H, W, 3) uint8  BGR (OpenCV格式)
    alpha : (H, W) uint8     有效区域 mask (0=无效, 255=有效)
    meta  : dict              地理元数据
    """
    tif_path = str(tif_path)

    with rasterio.open(tif_path) as src:
        bands = src.count
        width = src.width
        height = src.height

        # 检查是否有 overview（金字塔），仅提示
        overviews = src.overviews(1)
        if overviews:
            print(f"[load] 警告: TIF 包含 {len(overviews)} 级金字塔 "
                  f"{overviews}")
            print(f"[load] 使用 rasterio 确保读取原始分辨率 "
                  f"{width} x {height}")

        # 读取原始分辨率 (不指定 out_shape，即读取 level-0 全分辨率)
        if bands >= 4:
            # RGBA
            r = src.read(1)  # (H, W) uint8 或 uint16
            g = src.read(2)
            b = src.read(3)
            alpha = src.read(4)
        elif bands == 3:
            # RGB，无透明通道
            r = src.read(1)
            g = src.read(2)
            b = src.read(3)
            alpha = np.ones((height, width), dtype=np.uint8) * 255
        else:
            raise ValueError(f"不支持的波段数: {bands}")

        # 数据类型转换（可能是 uint16）
        dtype = src.dtypes[0]
        if dtype != 'uint8':
            print(f"[load] 数据类型 {dtype}, 转换为 uint8")
            r = _to_uint8(r)
            g = _to_uint8(g)
            b = _to_uint8(b)
            if bands >= 4:
                alpha = _to_uint8(alpha)

        # RGB → BGR (OpenCV格式)
        bgr = np.stack([b, g, r], axis=-1)  # (H, W, 3)

        meta = {
            "transform": src.transform,
            "crs": src.crs,
            "width": width,
            "height": height,
            "bounds": src.bounds,
            "gsd": abs(src.res[0]),
            "dtype_original": dtype,
            "n_bands": bands,
            "overviews": overviews,
        }

    print(f"[load] 指数图: {width} x {height}  "
          f"GSD={meta['gsd']*100:.2f} cm  CRS={meta['crs']}")
    print(f"[load] BGR shape: {bgr.shape}  dtype: {bgr.dtype}")
    print(f"[load] Alpha shape: {alpha.shape}  "
          f"有效像素: {(alpha > 0).mean()*100:.1f}%")

    return bgr, alpha, meta


def _to_uint8(arr):
    """
    将任意数值类型的数组安全转换为 uint8 [0, 255].
    """
    arr = arr.astype(np.float64)
    vmin, vmax = arr.min(), arr.max()
    if vmax > vmin:
        arr = (arr - vmin) / (vmax - vmin) * 255.0
    else:
        arr = np.zeros_like(arr)
    return arr.astype(np.uint8)


def save_bgr_png(bgr, alpha, output_path):
    """
    将 BGR + Alpha 保存为 PNG，供后续 cv2 安全读取.
    
    这是解决 cv2 不能正确读取 GeoTIFF 的关键中转步骤:
      rasterio 读 TIF → 保存 PNG → 后续步骤用 cv2 读 PNG
    
    Parameters
    ----------
    bgr         : (H, W, 3) uint8
    alpha       : (H, W) uint8
    output_path : str or Path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存带 Alpha 的 BGRA PNG
    bgra = np.dstack([bgr, alpha])  # (H, W, 4)
    cv2.imwrite(str(output_path), bgra)

    # 验证
    check = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
    assert check.shape[:2] == bgr.shape[:2], (
        f"保存后尺寸不匹配! "
        f"原始 {bgr.shape[:2]} vs 读回 {check.shape[:2]}"
    )
    print(f"[load] 已保存 PNG: {output_path}  "
          f"shape={check.shape}  "
          f"size={output_path.stat().st_size / 1024 / 1024:.1f} MB")

    return str(output_path)


class CoordinateSystem:
    """pixel ↔ local(米) ↔ WGS84 坐标系管理"""

    def __init__(self, tif_path, road_rotation_deg=13.0):
        with rasterio.open(tif_path) as src:
            self.transform = src.transform
            self.crs = src.crs
            self.bounds = src.bounds
            self.img_height = src.height
            self.img_width = src.width

        self.gsd = abs(self.transform[0])
        self.origin_e = self.bounds.left
        self.origin_n = self.bounds.bottom

        rad = np.radians(road_rotation_deg)
        self.R = np.array([[np.cos(rad), np.sin(rad)],
                           [-np.sin(rad), np.cos(rad)]])
        self.R_inv = self.R.T

        self._to_wgs84 = Transformer.from_crs(
            str(self.crs), "EPSG:4326", always_xy=True
        )
        self.H_video = None

        print(f"[coord] 坐标系: {self.img_width} x {self.img_height}  "
              f"GSD={self.gsd*100:.2f} cm")

    def pixel_to_local(self, col, row):
        e, n = rasterio.transform.xy(self.transform, row, col)
        return e - self.origin_e, n - self.origin_n

    def local_to_pixel(self, x, y):
        e, n = x + self.origin_e, y + self.origin_n
        row, col = rasterio.transform.rowcol(self.transform, e, n)
        return int(col), int(row)

    def pixel_to_local_batch(self, coords_px):
        coords_px = np.asarray(coords_px, dtype=np.float64)
        cols, rows = coords_px[:, 0].tolist(), coords_px[:, 1].tolist()
        es, ns = rasterio.transform.xy(self.transform, rows, cols)
        return np.column_stack([np.array(es) - self.origin_e,
                                np.array(ns) - self.origin_n])

    def local_to_wgs84(self, x, y):
        lon, lat = self._to_wgs84.transform(
            x + self.origin_e, y + self.origin_n)
        return lon, lat

    def calibrate_video(self, video_pts, local_pts):
        src = np.array(video_pts, dtype=np.float64)
        dst = np.array(local_pts, dtype=np.float64)
        if len(src) >= 4:
            self.H_video, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        else:
            M, _ = cv2.estimateAffinePartial2D(
                src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2))
            self.H_video = np.vstack([M, [0, 0, 1]])
        t = cv2.perspectiveTransform(
            src.reshape(-1, 1, 2), self.H_video).squeeze()
        err = np.linalg.norm(t - dst, axis=1)
        print(f"[coord] 标定误差: mean={err.mean():.3f}m "
              f"max={err.max():.3f}m")
        return err

    def video_to_local(self, trajectory):
        pts = np.asarray(trajectory, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H_video).squeeze()
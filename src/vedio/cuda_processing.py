# -*- coding: utf-8 -*-
"""
CUDA加速预处理模块 (方案C) — 已弃用

原设计使用CuPy在GPU上加速背景差分、灰度转换、阈值化、形态学运算。
实测发现: 多次CPU↔GPU传输 + 朴素形态学循环反而慢于 OpenCV CPU 实现。
已改用 phase3_detect_track.extract_foreground_blobs (CPU OpenCV)。
"""

import warnings
warnings.warn(
    "cuda_processing.py is deprecated. Use "
    "phase3_detect_track.extract_foreground_blobs instead. "
    "This module will be removed in a future version.",
    DeprecationWarning,
    stacklevel=2,
)

import numpy as np
import cv2

try:
    import cupy as cp
    _CUDA_AVAILABLE = True
except ImportError:
    _CUDA_AVAILABLE = False
    cp = None


def cuda_available():
    return _CUDA_AVAILABLE


class CUDAAccelerator:
    """CUDA加速的图像预处理类

    所有方法在CuPy可用时自动使用GPU加速, 否则回退到CPU (cv2).
    """

    def __init__(self, device_id=0):
        self.device_id = device_id
        if _CUDA_AVAILABLE:
            try:
                cp.cuda.Device(device_id).use()
                dev = cp.cuda.Device(device_id)
                mem_info = dev.mem_info
                total_mb = mem_info[1] / (1024 * 1024)
                free_mb = mem_info[0] / (1024 * 1024)
                print(f"[cuda] CuPy 已初始化: GPU {device_id}, "
                      f"显存 {free_mb:.0f}/{total_mb:.0f} MB 可用")
            except Exception as e:
                print(f"[cuda] CuPy 初始化失败: {e}, 将使用 CPU 回退")

    def compute_diff_gray(self, frame, background):
        """在GPU上计算帧与背景的绝对差分并转灰度 (合并两步减少传输)

        Parameters
        ----------
        frame : (H, W, 3) uint8  BGR图像
        background : (H, W, 3) uint8  背景图

        Returns
        -------
        gray_diff : (H, W) uint8  灰度差分图
        """
        if not _CUDA_AVAILABLE:
            diff = cv2.absdiff(frame, background)
            return cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

        frame_gpu = cp.asarray(frame, dtype=cp.int16)
        bg_gpu = cp.asarray(background, dtype=cp.int16)

        diff_gpu = cp.abs(frame_gpu - bg_gpu)

        weights = cp.array([114, 587, 299], dtype=cp.int16)
        gray_gpu = cp.zeros(diff_gpu.shape[:2], dtype=cp.int16)
        for c in range(3):
            gray_gpu += diff_gpu[:, :, c] * weights[c]
        gray_gpu = (gray_gpu / 1000).astype(cp.uint8)

        return cp.asnumpy(gray_gpu)

    def threshold(self, gray, thresh, maxval=255):
        """在GPU上进行二值阈值化

        Parameters
        ----------
        gray : (H, W) uint8  灰度图
        thresh : int  阈值
        maxval : int  最大值

        Returns
        -------
        mask : (H, W) uint8  二值掩膜
        """
        if not _CUDA_AVAILABLE:
            _, mask = cv2.threshold(gray, thresh, maxval, cv2.THRESH_BINARY)
            return mask

        gray_gpu = cp.asarray(gray)
        mask_gpu = cp.where(gray_gpu > thresh, cp.uint8(maxval), cp.uint8(0))
        return cp.asnumpy(mask_gpu)

    def morphology_operations(self, mask, open_kernel=5, close_kernel=5):
        """在GPU上执行形态学开运算+闭运算 (合并减少传输)

        Parameters
        ----------
        mask : (H, W) uint8  二值掩膜
        open_kernel : int  开运算核大小
        close_kernel : int  闭运算核大小

        Returns
        -------
        result : (H, W) uint8  处理后掩膜
        """
        if not _CUDA_AVAILABLE:
            if open_kernel > 0:
                k = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
            if close_kernel > 0:
                k = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
            return mask

        mask_gpu = cp.asarray(mask)

        if open_kernel > 0:
            mask_gpu = _morph_open_gpu(mask_gpu, open_kernel)
        if close_kernel > 0:
            mask_gpu = _morph_close_gpu(mask_gpu, close_kernel)

        return cp.asnumpy(mask_gpu).astype(np.uint8)

    def extract_blobs(self, mask, min_area=100):
        """提取前景连通域 (blob)

        Parameters
        ----------
        mask : (H, W) uint8  二值掩膜
        min_area : int  最小面积

        Returns
        -------
        blobs : list of dict
        """
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )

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


def _morph_open_gpu(mask_gpu, ksize):
    """GPU形态学开运算: 腐蚀 → 膨胀"""
    kernel = _ellipse_kernel_gpu(ksize)
    eroded = _erode_gpu(mask_gpu, kernel)
    return _dilate_gpu(eroded, kernel)


def _morph_close_gpu(mask_gpu, ksize):
    """GPU形态学闭运算: 膨胀 → 腐蚀"""
    kernel = _ellipse_kernel_gpu(ksize)
    dilated = _dilate_gpu(mask_gpu, kernel)
    return _erode_gpu(dilated, kernel)


def _ellipse_kernel_gpu(ksize):
    """生成椭圆结构元 (GPU数组)"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cp.asarray(kernel).astype(cp.uint8)


def _erode_gpu(mask_gpu, kernel_gpu):
    """GPU腐蚀运算"""
    kh, kw = kernel_gpu.shape
    ph, pw = kh // 2, kw // 2
    padded = cp.pad(mask_gpu, ((ph, ph), (pw, pw)), mode='constant',
                    constant_values=0)

    H, W = mask_gpu.shape
    result = cp.ones((H, W), dtype=cp.uint8) * 255

    for dy in range(kh):
        for dx in range(kw):
            if kernel_gpu[dy, dx] > 0:
                result = cp.minimum(result, padded[dy:dy + H, dx:dx + W])

    return result


def _dilate_gpu(mask_gpu, kernel_gpu):
    """GPU膨胀运算"""
    kh, kw = kernel_gpu.shape
    ph, pw = kh // 2, kw // 2
    padded = cp.pad(mask_gpu, ((ph, ph), (pw, pw)), mode='constant',
                    constant_values=0)

    H, W = mask_gpu.shape
    result = cp.zeros((H, W), dtype=cp.uint8)

    for dy in range(kh):
        for dx in range(kw):
            if kernel_gpu[dy, dx] > 0:
                result = cp.maximum(result, padded[dy:dy + H, dx:dx + W])

    return result


def extract_foreground_blobs_cuda(frame, background, diff_thresh=30,
                                  min_area=100, morph_kernel=5,
                                  accelerator=None):
    """CUDA加速的前景blob提取 (替代 phase3 中的 extract_foreground_blobs)

    Parameters
    ----------
    frame : (H, W, 3) uint8
    background : (H, W, 3) uint8
    diff_thresh : int
    min_area : int
    morph_kernel : int
    accelerator : CUDAAccelerator or None

    Returns
    -------
    blobs : list of dict
    """
    if accelerator is None:
        accelerator = CUDAAccelerator()

    gray_diff = accelerator.compute_diff_gray(frame, background)
    mask = accelerator.threshold(gray_diff, diff_thresh)

    ksize = morph_kernel
    if ksize % 2 == 0:
        ksize += 1

    mask = accelerator.morphology_operations(mask, open_kernel=ksize,
                                             close_kernel=ksize)

    return accelerator.extract_blobs(mask, min_area)

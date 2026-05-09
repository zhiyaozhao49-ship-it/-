"""
phase1_level2_match.py
======================
Level 2 精对齐模块：GPS粗对齐(H_coarse) + LoFTR小范围精调。

流水线 (run_level2_gps):
  0. 加载参考帧、正射图区块、H_coarse (来自 Level 1)
  1. GSD 归一化（统一视频帧与正射图的地面分辨率）
  2. H_coarse 预 warp（将视频帧变换到正射图区块坐标系）
  3. 裁出重叠区域（两张已粗对齐图像的公共有效区域）
  4. LoFTR 稠密匹配（在预对齐图像上匹配，预期内点率 > 50%）
  5. MAGSAC++ 残差 Homography 估计
  6. 坐标映射: H_final = T_crop_to_full @ T_gsd_inv @ H_residual @ H_coarse_crop

使用:
  python phase1_level2_match.py \\
      --ref-frame  outputs/vedio/DJI_0980/ref_frame.png \\
      --ortho-crop outputs/vedio/DJI_0980/ortho_crop.png \\
      --H-coarse   outputs/vedio/DJI_0980/H_coarse.npy

设计思路详见 src/vedio/1.md。
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse

import cv2
import numpy as np
import yaml
from pathlib import Path
from scipy.interpolate import RBFInterpolator
from preload_utils import preload_frames_raw, decode_frame, preload_geotiff


# ---------------------------------------------------------------------------
# 1. 外观归一化
# ---------------------------------------------------------------------------

def normalize_appearance(image, mode='gradient', clahe_clip_limit=3.0,
                         clahe_tile_grid_size=(8, 8), blur_ksize=3):
    """外观归一化，消除色调/光照差异，保留结构信息。

    Parameters
    ----------
    image : ndarray, shape (H, W) or (H, W, 3), dtype uint8
        输入图像。
    mode : str
        'gradient' — 梯度幅值图（最适合跨域匹配，只保留边缘结构）
        'clahe'    — CLAHE 直方图均衡 + 高斯模糊
        'both'     — 先 CLAHE 再取梯度
    clahe_clip_limit : float
        CLAHE 裁剪限制，默认 3.0。
    clahe_tile_grid_size : tuple
        CLAHE 分块大小，默认 (8, 8)。
    blur_ksize : int
        高斯模糊核大小，0 表示禁用。

    Returns
    -------
    normalized : ndarray, shape (H, W), dtype float32, range [0, 1]
    """
    # 转灰度
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if mode == 'gradient' or mode == 'both':
        # 梯度幅值：只保留边缘结构，完全去除色调/光照影响
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)

        if mode == 'both':
            # 先 CLAHE 再梯度
            clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit,
                                    tileGridSize=clahe_tile_grid_size)
            gray_eq = clahe.apply(gray)
            grad_x2 = cv2.Sobel(gray_eq, cv2.CV_32F, 1, 0, ksize=3)
            grad_y2 = cv2.Sobel(gray_eq, cv2.CV_32F, 0, 1, ksize=3)
            magnitude2 = np.sqrt(grad_x2 ** 2 + grad_y2 ** 2)
            # 取平均
            magnitude = (magnitude + magnitude2) / 2.0

        # 高斯模糊去噪声
        if blur_ksize > 0:
            magnitude = cv2.GaussianBlur(magnitude, (blur_ksize, blur_ksize), 0)

        # 归一化到 [0, 1]
        mag_max = magnitude.max()
        normalized = magnitude / max(mag_max, 1e-6)

    else:  # mode == 'clahe'
        clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit,
                                tileGridSize=clahe_tile_grid_size)
        gray = clahe.apply(gray)

        if blur_ksize > 0:
            gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

        normalized = gray.astype(np.float32) / 255.0

    print(f"[normalize_appearance] mode={mode}, range=[{normalized.min():.3f}, {normalized.max():.3f}]")
    return normalized


# ---------------------------------------------------------------------------
# 2. LoFTR 输入准备
# ---------------------------------------------------------------------------

def prepare_loftr_input(image, max_dim=1200, mode='gradient',
                        clahe_clip_limit=3.0, clahe_tile_grid_size=(8, 8),
                        blur_ksize=3):
    """准备 LoFTR 输入：归一化 → 等比缩放 → torch tensor。

    同时生成有效性掩膜（非黑色区域），供后续过滤匹配点使用。

    Returns
    -------
    tensor : torch.Tensor, shape (1, 1, H', W')
    scales : tuple (scale_x, scale_y)
    valid_mask : ndarray, shape (new_h, new_w), dtype bool
        缩放后的有效性掩膜（True=有效像素）。
    """
    import torch

    h, w = image.shape[:2]

    # 生成有效性掩膜：非黑色像素（RGB 任一通道 > 5）
    if image.ndim == 3:
        gray_for_mask = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_for_mask = image
    valid_mask_orig = (gray_for_mask > 5)

    # 外观归一化
    norm = normalize_appearance(image, mode=mode, clahe_clip_limit=clahe_clip_limit,
                                clahe_tile_grid_size=clahe_tile_grid_size,
                                blur_ksize=blur_ksize)

    # 等比缩放：长边不超过 max_dim
    scale_factor = min(max_dim / max(h, w), 1.0)  # 不放大，只缩小
    new_w = int(round(w * scale_factor))
    new_h = int(round(h * scale_factor))
    # 确保尺寸为偶数（LoFTR 内部有下采样）
    new_w = new_w if new_w % 2 == 0 else new_w + 1
    new_h = new_h if new_h % 2 == 0 else new_h + 1

    resized = cv2.resize(norm, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # 掩膜也缩放到同样尺寸
    valid_mask = cv2.resize(valid_mask_orig.astype(np.uint8), (new_w, new_h),
                            interpolation=cv2.INTER_NEAREST).astype(bool)

    # 将黑色区域的归一化值替换为有效区域的均值，避免 LoFTR 在黑色边缘产生虚假匹配
    valid_pixels = resized[valid_mask]
    if len(valid_pixels) > 0:
        fill_val = valid_pixels.mean()
        resized[~valid_mask] = fill_val

    # 转 torch tensor (1, 1, H, W)
    tensor = torch.from_numpy(resized).float().unsqueeze(0).unsqueeze(0)

    # 缩放因子：输出坐标 * scale = 原图坐标
    scale_x = w / new_w
    scale_y = h / new_h

    valid_pct = valid_mask.sum() / valid_mask.size * 100
    print(f"[prepare_loftr_input] {w}x{h} -> {new_w}x{new_h}, "
          f"scales=({scale_x:.3f}, {scale_y:.3f}), "
          f"valid={valid_pct:.1f}%")

    return tensor, (scale_x, scale_y), valid_mask


# ---------------------------------------------------------------------------
# 3. LoFTR 稠密匹配
# ---------------------------------------------------------------------------

# 模块级缓存
_LoFTR_MODEL = None
_LoFTR_DEVICE = None


def _get_loftr_model(device='cuda'):
    """懒加载并缓存 LoFTR 模型。"""
    global _LoFTR_MODEL, _LoFTR_DEVICE

    if _LoFTR_MODEL is not None and _LoFTR_DEVICE == device:
        return _LoFTR_MODEL

    import torch

    if device == 'cuda' and not torch.cuda.is_available():
        print("[loftr] CUDA 不可用，回退到 CPU")
        device = 'cpu'

    actual_device = torch.device(device)

    try:
        from kornia.feature import LoFTR as LoFTRClass
    except ImportError:
        print("[loftr] 错误：未安装 kornia。")
        print("  请安装：pip install kornia>=0.6.9")
        raise ImportError("无法导入 LoFTR，请安装 kornia")

    # 优先加载本地权重，避免自动下载
    local_ckpt = r'C:\Windows\System32\LoFTR\weights\outdoor_ds.ckpt'
    import os
    if os.path.isfile(local_ckpt):
        print(f"[loftr] 加载本地权重: {local_ckpt}")
        model = LoFTRClass(pretrained=None)
        state_dict = torch.load(local_ckpt, map_location=actual_device, weights_only=True)
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        model.load_state_dict(state_dict, strict=False)
    else:
        print(f"[loftr] 本地权重不存在，使用 kornia 内置下载")
        model = LoFTRClass(pretrained='outdoor')
    model = model.eval().to(actual_device)

    _LoFTR_MODEL = model
    _LoFTR_DEVICE = device

    return model


def run_loftr(img0_tensor, img1_tensor, confidence_threshold=0.2,
              mask0=None, mask1=None, device='cuda'):
    """使用 LoFTR 进行稠密匹配。

    Parameters
    ----------
    img0_tensor : torch.Tensor, shape (1, 1, H, W)
    img1_tensor : torch.Tensor, shape (1, 1, H, W)
    confidence_threshold : float
    mask0 : ndarray, shape (H, W), dtype bool, optional
        参考帧有效性掩膜，匹配点必须落在有效区域内。
    mask1 : ndarray, shape (H, W), dtype bool, optional
        正射图有效性掩膜。
    device : str
    """
    import torch

    model = _get_loftr_model(device)
    actual_device = next(model.parameters()).device

    # 准备输入
    input_dict = {
        'image0': img0_tensor.to(actual_device),
        'image1': img1_tensor.to(actual_device),
    }

    # 将掩膜直接传给 LoFTR，在特征级别排除黑色区域（匹配前排除，而非匹配后过滤）
    if mask0 is not None:
        mask0_t = torch.from_numpy(mask0.astype(np.float32)).unsqueeze(0)  # (1, H, W)
        input_dict['mask0'] = mask0_t.to(actual_device)
    if mask1 is not None:
        mask1_t = torch.from_numpy(mask1.astype(np.float32)).unsqueeze(0)  # (1, H, W)
        input_dict['mask1'] = mask1_t.to(actual_device)

    # 推理
    with torch.no_grad():
        result = model(input_dict)

    # 提取结果 — 兼容不同 kornia 版本的 key 名称
    if 'keypoints0' in result and 'keypoints1' in result:
        kpts0 = result['keypoints0']  # (1, N, 2)
        kpts1 = result['keypoints1']  # (1, N, 2)
        conf = result.get('confidence', result.get('scores', None))
    elif 'mkpts0_f' in result and 'mkpts1_f' in result:
        kpts0 = result['mkpts0_f']
        kpts1 = result['mkpts1_f']
        conf = result.get('mconf', None)
    else:
        print(f"[loftr] 错误：无法识别 LoFTR 输出 keys: {list(result.keys())}")
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    # 转为 numpy
    if isinstance(kpts0, torch.Tensor):
        kpts0 = kpts0.cpu().numpy()
        kpts1 = kpts1.cpu().numpy()
        if conf is not None and isinstance(conf, torch.Tensor):
            conf = conf.cpu().numpy()

    # 去掉 batch 维度
    if kpts0.ndim == 3:
        kpts0 = kpts0[0]
        kpts1 = kpts1[0]
        if conf is not None and conf.ndim == 2:
            conf = conf[0]

    n_raw = kpts0.shape[0]

    # 置信度过滤
    if conf is not None and len(conf) > 0:
        mask = conf >= confidence_threshold
        pts0 = kpts0[mask]
        pts1 = kpts1[mask]
        confidences = conf[mask]
    else:
        pts0 = kpts0
        pts1 = kpts1
        confidences = np.ones(len(pts0))

    n_filtered = pts0.shape[0]

    # 掩膜过滤：匹配点必须落在有效区域内
    if mask0 is not None or mask1 is not None:
        keep = np.ones(len(pts0), dtype=bool)
        if mask0 is not None:
            x0 = np.clip(pts0[:, 0].astype(int), 0, mask0.shape[1] - 1)
            y0 = np.clip(pts0[:, 1].astype(int), 0, mask0.shape[0] - 1)
            keep &= mask0[y0, x0]
        if mask1 is not None:
            x1 = np.clip(pts1[:, 0].astype(int), 0, mask1.shape[1] - 1)
            y1 = np.clip(pts1[:, 1].astype(int), 0, mask1.shape[0] - 1)
            keep &= mask1[y1, x1]
        pts0 = pts0[keep]
        pts1 = pts1[keep]
        confidences = confidences[keep]

    n_masked = pts0.shape[0]
    print(f"[loftr] 原始匹配: {n_raw}, 置信度>={confidence_threshold}: {n_filtered}, "
          f"掩膜过滤后: {n_masked}")

    return pts0, pts1, confidences


# ---------------------------------------------------------------------------
# 4. 多角度旋转搜索
# ---------------------------------------------------------------------------

def search_best_rotation(ref_img_bgr, ortho_img_bgr, center_angle,
                         range_deg=5.0, step_deg=1.0,
                         max_dim=1200, mode='clahe',
                         loftr_conf_thresh=0.2, device='cuda'):
    """在 coarse_rotation ± range_deg 范围内搜索最佳旋转角度。

    Parameters
    ----------
    ref_img_bgr : ndarray (H, W, 3)
        参考帧 BGR 图像。
    ortho_img_bgr : ndarray (H, W, 3)
        正射图裁剪 BGR 图像。
    center_angle : float
        中心旋转角度（度）。
    range_deg : float
        搜索范围（±），默认 5.0°。
    step_deg : float
        搜索步长（度），默认 1.0°。
    target_size : int
        LoFTR 输入分辨率。
    loftr_conf_thresh : float
        LoFTR 置信度阈值。
    device : str
        推理设备。

    Returns
    -------
    best_angle : float
        最佳旋转角度。
    results : list of (angle, inlier_count)
        所有候选角度的搜索结果。
    """
    best_angle = center_angle
    best_inliers = 0
    results = []

    candidate_angles = np.arange(
        center_angle - range_deg,
        center_angle + range_deg + step_deg * 0.1,
        step_deg
    )

    # 预准备参考帧（不变量）
    ref_tensor, ref_scales, ref_mask = prepare_loftr_input(ref_img_bgr, max_dim=max_dim, mode=mode)

    for angle in candidate_angles:
        angle = round(angle, 1)
        try:
            # 旋转正射图
            rotated, _ = rotate_image(ortho_img_bgr, angle)
            cropped, _ = crop_to_content(rotated, black_thresh=5, pad_pixels=10)

            # 准备 LoFTR 输入
            ortho_tensor, ortho_scales, ortho_mask = prepare_loftr_input(cropped, max_dim=max_dim, mode=mode)

            # LoFTR 匹配
            pts0_raw, pts1_raw, _ = run_loftr(
                ref_tensor, ortho_tensor,
                confidence_threshold=loftr_conf_thresh,
                mask0=ref_mask, mask1=ortho_mask,
                device=device
            )

            if len(pts0_raw) < 4:
                results.append((angle, 0))
                continue

            # 坐标还原到原图尺寸
            sx0, sy0 = ref_scales
            sx1, sy1 = ortho_scales
            pts0 = pts0_raw * np.array([sx0, sy0])
            pts1 = pts1_raw * np.array([sx1, sy1])

            # 快速 MAGSAC 验证
            _, mask = cv2.findHomography(
                pts0.astype(np.float64),
                pts1.astype(np.float64),
                method=cv2.USAC_MAGSAC,
                ransacReprojThreshold=5.0,
                maxIters=5000,
                confidence=0.999
            )
            inliers = int(mask.sum()) if mask is not None else 0

        except Exception as e:
            print(f"[rotation_search] angle={angle:.1f}° 异常: {e}")
            inliers = 0

        results.append((angle, inliers))
        print(f"  angle={angle:.1f}°: inliers={inliers}")

        if inliers > best_inliers:
            best_inliers = inliers
            best_angle = angle

    print(f"[rotation_search] 最佳: {best_angle:.1f}° ({best_inliers} inliers)")
    print(f"[rotation_search] 全部结果: {results}")
    return best_angle, results


# ---------------------------------------------------------------------------
# 4a. 视频帧滑窗分块（正射图 << 视频帧时使用）
# ---------------------------------------------------------------------------

def _tile_ref_frame(ref_img_bgr, ortho_img_bgr, max_dim=1200, mode='clahe',
                    loftr_conf_thresh=0.2, tile_overlap=0.25, device='cuda'):
    """正射图远小于视频帧时，在视频帧上滑动正射图大小的窗口，每块与正射图全图匹配。

    解决视频帧覆盖面积远大于正射图裁剪区域导致的匹配失败问题。

    Returns
    -------
    all_pts0 : ndarray (N, 2) — 视频帧匹配点坐标（原图尺度）
    all_pts1 : ndarray (N, 2) — 正射图匹配点坐标（原图尺度）
    all_conf : ndarray (N,) — 匹配置信度
    """
    ref_h, ref_w = ref_img_bgr.shape[:2]
    ortho_h, ortho_w = ortho_img_bgr.shape[:2]

    tile_w = ortho_w
    tile_h = ortho_h
    step_w = max(int(tile_w * (1 - tile_overlap)), 1)
    step_h = max(int(tile_h * (1 - tile_overlap)), 1)

    n_tiles_w = max(1, int(np.ceil((ref_w - tile_overlap * tile_w) / step_w)))
    n_tiles_h = max(1, int(np.ceil((ref_h - tile_overlap * tile_h) / step_h)))

    print(f"[ref_tiling] 视频帧 {ref_w}x{ref_h}, 正射图 {ortho_w}x{ortho_h}")
    print(f"[ref_tiling] 滑窗: {tile_w}x{tile_h}, 步长 {step_w}x{step_h}, "
          f"预计 {n_tiles_w}x{n_tiles_h} 块")

    # 准备正射图（不变）
    ortho_tensor, ortho_scales, ortho_mask = prepare_loftr_input(
        ortho_img_bgr, max_dim=max_dim, mode=mode)

    all_pts0 = []
    all_pts1 = []
    all_conf = []
    tile_idx = 0

    y = 0
    while y < ref_h:
        x = 0
        while x < ref_w:
            x1 = min(x + tile_w, ref_w)
            y1 = min(y + tile_h, ref_h)
            tile = ref_img_bgr[y:y1, x:x1]

            th, tw = tile.shape[:2]
            if th < 100 or tw < 100:
                x += step_w
                continue

            tile_idx += 1

            # pad to ortho size if needed
            if th < ortho_h or tw < ortho_w:
                padded = np.zeros((ortho_h, ortho_w, 3 if tile.ndim == 3 else 1),
                                  dtype=tile.dtype)
                if tile.ndim == 3:
                    padded[:th, :tw, :] = tile
                else:
                    padded[:th, :tw, 0] = tile
                tile = padded if tile.ndim == 3 else padded[:, :, 0]

            ref_tensor, ref_scales, ref_mask = prepare_loftr_input(
                tile, max_dim=max_dim, mode=mode)

            pts0_raw, pts1_raw, conf = run_loftr(
                ref_tensor, ortho_tensor,
                confidence_threshold=loftr_conf_thresh,
                mask0=ref_mask, mask1=ortho_mask,
                device=device)

            n_matches = len(pts0_raw)
            if n_matches == 0:
                x += step_w
                continue

            sx0, sy0 = ref_scales
            sx1, sy1 = ortho_scales
            # 视频帧坐标需要加上子块偏移
            pts0 = pts0_raw * np.array([sx0, sy0]) + np.array([x, y])
            pts1 = pts1_raw * np.array([sx1, sy1])

            # 快速 MAGSAC 过滤
            if n_matches >= 8:
                _, mask = cv2.findHomography(
                    pts0.astype(np.float64), pts1.astype(np.float64),
                    method=cv2.USAC_MAGSAC,
                    ransacReprojThreshold=5.0,
                    maxIters=3000, confidence=0.99)
                if mask is not None:
                    inlier_mask = mask.ravel().astype(bool)
                    n_inliers = int(inlier_mask.sum())
                    print(f"  ref_tile[{tile_idx}] pos=({x},{y}) {tw}x{th}: "
                          f"{n_matches} matches, {n_inliers} inliers")
                    if n_inliers >= 4:
                        all_pts0.append(pts0[inlier_mask])
                        all_pts1.append(pts1[inlier_mask])
                        all_conf.append(conf[inlier_mask])
                    x += step_w
                    continue

            if n_matches >= 4:
                print(f"  ref_tile[{tile_idx}] pos=({x},{y}) {tw}x{th}: "
                      f"{n_matches} matches (too few for MAGSAC)")
                all_pts0.append(pts0)
                all_pts1.append(pts1)
                all_conf.append(conf)

            x += step_w
        y += step_h

    if all_pts0:
        all_pts0 = np.vstack(all_pts0)
        all_pts1 = np.vstack(all_pts1)
        all_conf = np.concatenate(all_conf)
    else:
        all_pts0 = np.empty((0, 2))
        all_pts1 = np.empty((0, 2))
        all_conf = np.empty(0)

    print(f"[ref_tiling] 合计: {len(all_pts0)} inlier 匹配 (来自 {tile_idx} 个子块)")
    return all_pts0, all_pts1, all_conf


# ---------------------------------------------------------------------------
# 4b. 分块匹配策略
# ---------------------------------------------------------------------------

def match_with_tiling(ref_img_bgr, ortho_img_bgr, max_dim=1200, mode='clahe',
                      loftr_conf_thresh=0.2, tile_overlap=0.25, device='cuda'):
    """分块匹配：将正射图切成与视频帧相近的子块，分别与视频帧匹配。

    解决正射图覆盖面积远大于视频帧导致的尺度不匹配问题。

    Parameters
    ----------
    ref_img_bgr : ndarray (H, W, 3)
        参考帧 BGR 图像。
    ortho_img_bgr : ndarray (H, W) or (H, W, 3)
        正射图裁剪图像。
    max_dim : int
        LoFTR 输入最大分辨率。
    mode : str
        外观归一化模式。
    loftr_conf_thresh : float
        LoFTR 置信度阈值。
    tile_overlap : float
        分块重叠比例 (0-0.5)。
    device : str
        推理设备。

    Returns
    -------
    all_pts0 : ndarray (N, 2) — 参考帧匹配点坐标（原图尺度）
    all_pts1 : ndarray (N, 2) — 正射图匹配点坐标（原图尺度）
    all_conf : ndarray (N,) — 匹配置信度
    """
    ref_h, ref_w = ref_img_bgr.shape[:2]
    ortho_h, ortho_w = ortho_img_bgr.shape[:2]

    # ===== 策略选择 =====
    # Case A: 正射图远大于视频帧 → 对正射图做滑动窗口分块（原有逻辑）
    # Case B: 正射图远小于视频帧 → 对视频帧做滑动窗口分块，每块与整个正射图匹配
    # Case C: 尺寸相近 → 直接全图匹配

    need_ortho_tiling = (ortho_w > ref_w * 0.8) or (ortho_h > ref_h * 0.8)
    need_ref_tiling = (ref_w > ortho_w * 0.8) and (ref_h > ortho_h * 0.8) and not need_ortho_tiling

    if not need_ortho_tiling and not need_ref_tiling:
        # Case C: 尺寸相近，直接匹配
        print(f"[tiling] 尺寸相近: 正射图 ({ortho_w}x{ortho_h}), 参考帧 ({ref_w}x{ref_h})，直接匹配")

        ref_tensor, ref_scales, ref_mask = prepare_loftr_input(ref_img_bgr, max_dim=max_dim, mode=mode)
        ortho_tensor, ortho_scales, ortho_mask = prepare_loftr_input(ortho_img_bgr, max_dim=max_dim, mode=mode)

        pts0_raw, pts1_raw, conf = run_loftr(ref_tensor, ortho_tensor,
                                              confidence_threshold=loftr_conf_thresh,
                                              mask0=ref_mask, mask1=ortho_mask,
                                              device=device)
        sx0, sy0 = ref_scales
        sx1, sy1 = ortho_scales
        return (pts0_raw * np.array([sx0, sy0]),
                pts1_raw * np.array([sx1, sy1]),
                conf)

    if need_ref_tiling:
        # Case B: 正射图远小于视频帧 → 在视频帧上滑动窗口，每块与正射图全图匹配
        return _tile_ref_frame(ref_img_bgr, ortho_img_bgr, max_dim=max_dim,
                               mode=mode, loftr_conf_thresh=loftr_conf_thresh,
                               tile_overlap=tile_overlap, device=device)

    # 子块尺寸以视频帧为基准，确保物理尺度相近
    tile_w = ref_w
    tile_h = ref_h
    step_w = int(tile_w * (1 - tile_overlap))
    step_h = int(tile_h * (1 - tile_overlap))

    n_tiles_w = max(1, int(np.ceil((ortho_w - tile_overlap * tile_w) / step_w)))
    n_tiles_h = max(1, int(np.ceil((ortho_h - tile_overlap * tile_h) / step_h)))

    print(f"[tiling] 正射图 {ortho_w}x{ortho_h} → "
          f"分块 {tile_w}x{tile_h}, 步长 {step_w}x{step_h}, "
          f"预计 {n_tiles_w}x{n_tiles_h} 块")

    # 准备参考帧（不变）
    ref_tensor, ref_scales, ref_mask = prepare_loftr_input(ref_img_bgr, max_dim=max_dim, mode=mode)

    all_pts0 = []
    all_pts1 = []
    all_conf = []
    tile_idx = 0

    # 滑动窗口分块
    y = 0
    while y < ortho_h:
        x = 0
        while x < ortho_w:
            # 裁剪子块，clamp 到边界
            x1 = min(x + tile_w, ortho_w)
            y1 = min(y + tile_h, ortho_h)
            tile = ortho_img_bgr[y:y1, x:x1]

            # 将子块 pad 到与参考帧相同尺寸，保持尺度一致
            th, tw = tile.shape[:2]
            if th < ref_h or tw < ref_w:
                padded = np.zeros((ref_h, ref_w, tile.shape[2] if tile.ndim == 3 else 1),
                                  dtype=tile.dtype)
                if tile.ndim == 3:
                    padded[:th, :tw, :] = tile
                else:
                    padded[:th, :tw, 0] = tile
                tile = padded if tile.ndim == 3 else padded[:, :, 0]

            # 子块太小则跳过
            if tile.shape[0] < 100 or tile.shape[1] < 100:
                x += step_w
                continue

            tile_idx += 1

            # 准备 LoFTR 输入
            ortho_tensor, ortho_scales, ortho_mask = prepare_loftr_input(tile, max_dim=max_dim, mode=mode)

            # LoFTR 匹配
            pts0_raw, pts1_raw, conf = run_loftr(
                ref_tensor, ortho_tensor,
                confidence_threshold=loftr_conf_thresh,
                mask0=ref_mask, mask1=ortho_mask,
                device=device
            )

            n_matches = len(pts0_raw)
            if n_matches == 0:
                x += step_w
                continue

            # 坐标还原到原图尺度
            sx0, sy0 = ref_scales
            sx1, sy1 = ortho_scales
            pts0 = pts0_raw * np.array([sx0, sy0])
            # 正射图坐标需要加上子块偏移
            pts1 = pts1_raw * np.array([sx1, sy1]) + np.array([x, y])

            # 快速 MAGSAC 过滤
            if n_matches >= 8:
                _, mask = cv2.findHomography(
                    pts0.astype(np.float64), pts1.astype(np.float64),
                    method=cv2.USAC_MAGSAC,
                    ransacReprojThreshold=5.0,
                    maxIters=3000, confidence=0.99
                )
                if mask is not None:
                    inlier_mask = mask.ravel().astype(bool)
                    n_inliers = int(inlier_mask.sum())
                    print(f"  tile[{tile_idx}] pos=({x},{y}) size={tile.shape[1]}x{tile.shape[0]}: "
                          f"{n_matches} matches, {n_inliers} inliers")
                    if n_inliers >= 4:
                        all_pts0.append(pts0[inlier_mask])
                        all_pts1.append(pts1[inlier_mask])
                        all_conf.append(conf[inlier_mask])
                    x += step_w
                    continue

            # 不足 8 对直接加入
            print(f"  tile[{tile_idx}] pos=({x},{y}) size={tile.shape[1]}x{tile.shape[0]}: "
                  f"{n_matches} matches (too few for MAGSAC)")
            if n_matches >= 4:
                all_pts0.append(pts0)
                all_pts1.append(pts1)
                all_conf.append(conf)

            x += step_w
        y += step_h

    if all_pts0:
        all_pts0 = np.vstack(all_pts0)
        all_pts1 = np.vstack(all_pts1)
        all_conf = np.concatenate(all_conf)
    else:
        all_pts0 = np.empty((0, 2))
        all_pts1 = np.empty((0, 2))
        all_conf = np.empty(0)

    print(f"[tiling] 合计: {len(all_pts0)} inlier 匹配 (来自 {tile_idx} 个子块)")
    return all_pts0, all_pts1, all_conf


# ---------------------------------------------------------------------------
# 5. 空间分布检查
# ---------------------------------------------------------------------------

def check_spatial_distribution(pts, image_size, grid=(3, 3),
                               min_points_per_cell=3, max_ratio_per_cell=0.5):
    """检查匹配点在图像中的空间分布是否均匀。

    Parameters
    ----------
    pts : ndarray, shape (M, 2)
        匹配点坐标 (x, y)。
    image_size : tuple (W, H)
        图像宽高。
    grid : tuple (rows, cols)
        网格划分，默认 3x3。
    min_points_per_cell : int
        每个有效格至少的匹配点数，默认 3。
    max_ratio_per_cell : float
        单个格最大允许的匹配点占比，默认 0.5。

    Returns
    -------
    result : dict
    """
    rows, cols = grid
    w, h = image_size

    cell_w = w / cols
    cell_h = h / rows

    col_idx = np.clip((pts[:, 0] / cell_w).astype(int), 0, cols - 1)
    row_idx = np.clip((pts[:, 1] / cell_h).astype(int), 0, rows - 1)

    grid_counts = np.zeros((rows, cols), dtype=int)
    for r, c in zip(row_idx, col_idx):
        grid_counts[r, c] += 1

    cells_with_matches = np.sum(grid_counts >= min_points_per_cell)
    required_coverage = 6 if grid == (3, 3) else int(rows * cols * 0.6)

    total_matches = len(pts)
    max_cell_count = grid_counts.max()
    max_cell_ratio = max_cell_count / max(total_matches, 1)

    passed = True
    reasons = []

    if cells_with_matches < required_coverage:
        passed = False
        reasons.append(
            f"覆盖不足：仅 {cells_with_matches}/{rows * cols} 格 "
            f"有 >={min_points_per_cell} 个匹配（需 >={required_coverage}）"
        )

    if max_cell_ratio > max_ratio_per_cell:
        passed = False
        reasons.append(
            f"分布不均：最大格占比 {max_cell_ratio:.1%} "
            f"（阈值 {max_ratio_per_cell:.0%}）"
        )

    details = "通过" if passed else "未通过：" + "；".join(reasons)
    print(f"[spatial_check] {details}")
    print(f"  grid_counts:\n{grid_counts}")

    return {
        'pass': passed,
        'grid_counts': grid_counts,
        'coverage': int(cells_with_matches),
        'details': details,
    }


# ---------------------------------------------------------------------------
# 6. MAGSAC++ Homography 估计
# ---------------------------------------------------------------------------

def estimate_homography_magsac(pts0, pts1, reproj_thresh=5.0,
                               max_iters=10000, confidence=0.9999):
    """使用 MAGSAC++ 估计 Homography 矩阵。

    Parameters
    ----------
    pts0 : ndarray, shape (M, 2)
        参考帧中的匹配点坐标 (x, y)。
    pts1 : ndarray, shape (M, 2)
        正射图中的匹配点坐标 (x, y)。
    reproj_thresh : float
        重投影误差阈值（像素），默认 5.0。MAGSAC 会自适应调整。
    max_iters : int
        最大迭代次数，默认 10000。
    confidence : float
        置信度，默认 0.9999。

    Returns
    -------
    result : dict
    """
    n_pts = pts0.shape[0]

    if n_pts < 4:
        print(f"[magsac] 错误：匹配点不足 4 对（仅 {n_pts} 对），无法估计 Homography")
        return {
            'H': None,
            'mask': np.zeros(n_pts, dtype=np.uint8),
            'inlier_count': 0,
            'inlier_ratio': 0.0,
            'stats': {'error': 'insufficient_points', 'n_input': n_pts},
        }

    H, mask = cv2.findHomography(
        pts0.astype(np.float64),
        pts1.astype(np.float64),
        method=cv2.USAC_MAGSAC,
        ransacReprojThreshold=reproj_thresh,
        maxIters=max_iters,
        confidence=confidence,
    )

    inlier_count = int(mask.sum()) if mask is not None else 0
    inlier_ratio = inlier_count / n_pts if n_pts > 0 else 0.0

    stats = {
        'n_input': n_pts,
        'method': 'MAGSAC++',
        'reproj_thresh': reproj_thresh,
        'max_iters': max_iters,
        'confidence': confidence,
    }

    if H is not None and inlier_count > 0:
        inlier_pts0 = pts0[mask.ravel() == 1]
        inlier_pts1 = pts1[mask.ravel() == 1]

        pts0_h = np.hstack([inlier_pts0, np.ones((inlier_count, 1))])
        projected = (H @ pts0_h.T).T
        projected = projected[:, :2] / projected[:, 2:3]
        errors = np.linalg.norm(projected - inlier_pts1, axis=1)

        stats['reproj_mean'] = float(errors.mean())
        stats['reproj_median'] = float(np.median(errors))
        stats['reproj_std'] = float(errors.std())
        stats['reproj_max'] = float(errors.max())
    else:
        stats['error'] = 'homography_estimation_failed'

    print(f"[magsac] 内点 {inlier_count}/{n_pts} ({inlier_ratio:.1%})")
    if 'reproj_mean' in stats:
        print(f"  重投影误差: mean={stats['reproj_mean']:.3f}px, "
              f"median={stats['reproj_median']:.3f}px, "
              f"max={stats['reproj_max']:.3f}px")

    return {
        'H': H,
        'mask': mask,
        'inlier_count': inlier_count,
        'inlier_ratio': inlier_ratio,
        'stats': stats,
    }


# ---------------------------------------------------------------------------
# 6b. 残差分析 + TPS 非线性校正
# ---------------------------------------------------------------------------

def compute_residuals(pts_ref, pts_ortho, H, inlier_mask=None):
    """计算 Homography 的逐点残差：实际位置 - H 预测位置。

    Parameters
    ----------
    pts_ref : ndarray (N, 2)
        参考帧匹配点。
    pts_ortho : ndarray (N, 2)
        正射图匹配点。
    H : ndarray (3, 3)
        Homography 矩阵（ref → ortho）。
    inlier_mask : ndarray (N,) bool, optional
        仅计算内点的残差。

    Returns
    -------
    result : dict
    """
    if inlier_mask is not None:
        mask = inlier_mask.ravel().astype(bool)
        pts_ref = pts_ref[mask]
        pts_ortho = pts_ortho[mask]

    n = len(pts_ref)
    if n == 0:
        return {
            'pts_ref': np.empty((0, 2)),
            'pts_ortho': np.empty((0, 2)),
            'pts_predicted': np.empty((0, 2)),
            'residuals': np.empty((0, 2)),
            'residual_norms': np.empty(0),
            'mean': 0.0, 'median': 0.0, 'max': 0.0, 'rmse': 0.0,
        }

    # H 投影
    ones = np.ones((n, 1))
    pts_h = np.hstack([pts_ref, ones])
    projected = (H @ pts_h.T).T
    pts_predicted = projected[:, :2] / projected[:, 2:3]

    residuals = pts_ortho - pts_predicted
    norms = np.linalg.norm(residuals, axis=1)

    print(f"[residuals] {n} 点: mean={norms.mean():.3f}px, "
          f"median={np.median(norms):.3f}px, "
          f"max={norms.max():.3f}px, RMSE={np.sqrt((norms**2).mean()):.3f}px")

    return {
        'pts_ref': pts_ref,
        'pts_ortho': pts_ortho,
        'pts_predicted': pts_predicted,
        'residuals': residuals,
        'residual_norms': norms,
        'mean': float(norms.mean()),
        'median': float(np.median(norms)),
        'max': float(norms.max()),
        'rmse': float(np.sqrt((norms ** 2).mean())),
    }


def fit_tps_correction(pts_at, residuals, regularization=0.0):
    """用薄板样条拟合残差位移场。

    Parameters
    ----------
    pts_at : ndarray (M, 2)
        残差所在的坐标位置（H 预测位置，在 ortho_roi 空间）。
    residuals : ndarray (M, 2)
        各点残差向量。
    regularization : float
        TPS 平滑参数，0=精确插值。

    Returns
    -------
    tps_model : dict
    """
    interp_dx = RBFInterpolator(
        pts_at, residuals[:, 0],
        kernel='thin_plate_spline',
        smoothing=regularization,
    )
    interp_dy = RBFInterpolator(
        pts_at, residuals[:, 1],
        kernel='thin_plate_spline',
        smoothing=regularization,
    )

    print(f"[tps] 拟合完成: {len(pts_at)} 控制点, smoothing={regularization}")

    return {
        'interp_dx': interp_dx,
        'interp_dy': interp_dy,
        'control_points': pts_at.copy(),
        'residuals': residuals.copy(),
    }


def generate_dense_correction_field(tps_model, shape, roi_offset=(0, 0), step=4):
    """从 TPS 模型生成稠密位移校正场。

    Parameters
    ----------
    tps_model : dict
        fit_tps_correction() 的输出。
    shape : tuple (H, W)
        ortho_crop 的尺寸。
    roi_offset : tuple (ox, oy)
        ROI 在 ortho_crop 中的偏移。
    step : int
        网格步长（降采样），降低计算量。

    Returns
    -------
    map_dx : ndarray (H, W) float32
    map_dy : ndarray (H, W) float32
    """
    H_img, W_img = shape
    ox, oy = roi_offset

    # 粗网格
    ys_coarse = np.arange(0, H_img, step, dtype=np.float64)
    xs_coarse = np.arange(0, W_img, step, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs_coarse, ys_coarse)

    # 转到 ortho_roi 坐标
    pts_coarse = np.column_stack([grid_x.ravel() - ox, grid_y.ravel() - oy])

    dx_coarse = tps_model['interp_dx'](pts_coarse).reshape(grid_x.shape)
    dy_coarse = tps_model['interp_dy'](pts_coarse).reshape(grid_y.shape)

    # 上采样到全分辨率
    map_dx = cv2.resize(dx_coarse.astype(np.float32), (W_img, H_img),
                        interpolation=cv2.INTER_LINEAR)
    map_dy = cv2.resize(dy_coarse.astype(np.float32), (W_img, H_img),
                        interpolation=cv2.INTER_LINEAR)

    print(f"[correction_field] {W_img}x{H_img}, step={step}, "
          f"范围 dx=[{map_dx.min():.2f}, {map_dx.max():.2f}], "
          f"dy=[{map_dy.min():.2f}, {map_dy.max():.2f}]")

    return map_dx, map_dy


def save_correction_data(output_path, tps_model, map_dx, map_dy,
                         roi_offset, ortho_crop_shape, stats):
    """保存 TPS 校正数据到 .npz 文件。"""
    np.savez(str(output_path),
             control_points=tps_model['control_points'],
             residuals=tps_model['residuals'],
             map_dx=map_dx,
             map_dy=map_dy,
             roi_offset=np.array(roi_offset),
             ortho_crop_shape=np.array(ortho_crop_shape),
             mean_residual=stats.get('mean', 0.0),
             median_residual=stats.get('median', 0.0),
             rmse_residual=stats.get('rmse', 0.0))
    print(f"[save_correction] 已保存: {output_path}")


def load_correction_data(npz_path):
    """加载 TPS 校正数据。"""
    npz_path = Path(npz_path)
    if not npz_path.exists():
        return None
    data = np.load(str(npz_path))
    return {k: data[k] for k in data.files}


def apply_tps_overlay(ref_img, H_refined_crop, ortho_crop, map_dx, map_dy,
                      save_debug=True, debug_dir=None):
    """用全局 H + TPS 校正生成精调叠加图。

    步骤：
    1. warpPerspective(ref, H) → warped（全局 H）
    2. 构建 remap 网格：base - correction
    3. cv2.remap(warped) → corrected（H + TPS）
    4. 混合叠加

    Returns
    -------
    overlay_corrected : ndarray
    """
    ortho_h, ortho_w = ortho_crop.shape[:2]

    # Step 1: 全局 H warp
    warped = cv2.warpPerspective(
        ref_img, H_refined_crop, (ortho_w, ortho_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    # Step 2: 构建 remap 网格
    # correction > 0 表示 warped 像素应该往正方向挪，
    # 所以 corrected(x,y) = warped(x - dx, y - dy)
    base_x, base_y = np.meshgrid(
        np.arange(ortho_w, dtype=np.float32),
        np.arange(ortho_h, dtype=np.float32),
    )
    remap_x = base_x - map_dx
    remap_y = base_y - map_dy

    # Step 3: remap
    corrected = cv2.remap(
        warped, remap_x, remap_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    # Step 4: 混合叠加
    overlay = cv2.addWeighted(ortho_crop, 0.5, corrected, 0.5, 0)

    if save_debug and debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)

        tps_path = debug_dir / "level2_gps_tps_overlay.png"
        cv2.imwrite(str(tps_path), overlay)
        print(f"[tps_overlay] TPS 校正叠加图已保存: {tps_path}")

        # 差异图：校正前 vs 校正后
        diff = cv2.absdiff(warped, corrected)
        diff_color = cv2.applyColorMap(diff.max(axis=2).astype(np.uint8), cv2.COLORMAP_JET)
        diff_path = debug_dir / "level2_gps_tps_diff.png"
        cv2.imwrite(str(diff_path), diff_color)
        print(f"[tps_overlay] 校正差异图已保存: {diff_path}")

    return overlay


def estimate_distortion_coefficients(residuals, pts_ref_roi, H_residual_roi,
                                     roi_offset, H_coarse_crop,
                                     photo_calibration, video_resolution):
    """从 TPS 残差反推修正的径向畸变系数（路线 A）。

    Parameters
    ----------
    residuals : ndarray (M, 2)
        残差向量（在 ortho_roi 坐标系）。
    pts_ref_roi : ndarray (M, 2)
        参考帧匹配点（ROI 坐标）。
    H_residual_roi : ndarray (3, 3)
        ROI 空间内的全局 H。
    roi_offset : tuple (ox, oy)
        ROI 在 ortho_crop 中的偏移。
    H_coarse_crop : ndarray (3, 3)
        视频→ortho_crop 粗单应性。
    photo_calibration : dict
        照片模式标定参数。
    video_resolution : tuple (W, H)
        视频分辨率。

    Returns
    -------
    result : dict
    """
    # 1. 将残差从 ortho_roi 转换到视频帧空间
    # pts_ref_roi → 通过 H_residual_roi 投影到 ortho_roi 预测位置
    # 预测位置 + roi_offset → ortho_crop 位置
    # 通过 H_coarse_crop_inv → 视频帧位置
    ox, oy = roi_offset
    n = len(pts_ref_roi)
    ones = np.ones((n, 1))

    # ortho_roi 预测位置
    pts_pred_h = (H_residual_roi @ np.hstack([pts_ref_roi, ones]).T).T
    pts_pred_ortho_roi = pts_pred_h[:, :2] / pts_pred_h[:, 2:3]

    # ortho_crop 位置
    pts_ortho_crop = pts_pred_ortho_roi + np.array([ox, oy])

    # 视频帧位置（通过 H_coarse_crop 逆变换）
    H_inv = np.linalg.inv(H_coarse_crop.astype(np.float64))
    pts_video_h = (H_inv @ np.hstack([pts_ortho_crop, ones]).T).T
    pts_video = pts_video_h[:, :2] / pts_video_h[:, 2:3]

    # 残差转到视频帧空间（近似：取 H_inv 的 2x2 线性部分）
    J = H_inv[:2, :2]
    residuals_video = (J @ residuals.T).T

    # 2. 归一化相机坐标
    photo_w, photo_h = photo_calibration['image_size']
    s = video_resolution[0] / photo_w
    fx = photo_calibration['fx'] * s
    fy = photo_calibration['fy'] * s
    cx = photo_calibration['cx'] * s
    cy = photo_calibration['cy'] * s

    x_n = (pts_video[:, 0] - cx) / fx
    y_n = (pts_video[:, 1] - cy) / fy
    r_sq = x_n ** 2 + y_n ** 2
    r_4 = r_sq ** 2
    r_6 = r_sq ** 3

    # 残差归一化
    delta_x = residuals_video[:, 0] / fx
    delta_y = residuals_video[:, 1] / fy

    # 3. 最小二乘拟合 Δk1, Δk2, Δk3
    A = np.zeros((2 * n, 3))
    A[0::2, 0] = x_n * r_sq
    A[0::2, 1] = x_n * r_4
    A[0::2, 2] = x_n * r_6
    A[1::2, 0] = y_n * r_sq
    A[1::2, 1] = y_n * r_4
    A[1::2, 2] = y_n * r_6

    b = np.zeros(2 * n)
    b[0::2] = delta_x
    b[1::2] = delta_y

    result_lstsq = np.linalg.lstsq(A, b, rcond=None)
    dk = result_lstsq[0]

    # 拟合质量
    predicted = A @ dk
    residual_fit = b - predicted
    ss_res = np.sum(residual_fit ** 2)
    ss_tot = np.sum((b - b.mean()) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    fit_rmse = np.sqrt(ss_res / len(b))

    # 原始系数
    original_k = np.array(photo_calibration['dist_coeffs'][:3])
    suggested_k = original_k + dk

    print(f"[distortion_refine] 原始 [k1,k2,k3] = [{original_k[0]:.6f}, {original_k[1]:.6f}, {original_k[2]:.6f}]")
    print(f"[distortion_refine] 修正 [dk1,dk2,dk3] = [{dk[0]:+.6f}, {dk[1]:+.6f}, {dk[2]:+.6f}]")
    print(f"[distortion_refine] 建议 [k1,k2,k3] = [{suggested_k[0]:.6f}, {suggested_k[1]:.6f}, {suggested_k[2]:.6f}]")
    print(f"[distortion_refine] 拟合 RMSE={fit_rmse:.6f}, R²={r_squared:.3f}")

    if r_squared < 0.5:
        print(f"[distortion_refine] 警告: R² < 0.5, 残差可能不完全是径向畸变")

    return {
        'dk1': float(dk[0]), 'dk2': float(dk[1]), 'dk3': float(dk[2]),
        'k1_suggested': float(suggested_k[0]),
        'k2_suggested': float(suggested_k[1]),
        'k3_suggested': float(suggested_k[2]),
        'fit_rmse': float(fit_rmse),
        'r_squared': float(r_squared),
        'n_points': n,
    }


# ---------------------------------------------------------------------------
# 7. 坐标映射回原始正射图
# ---------------------------------------------------------------------------

def map_h_to_full_ortho(H_half, crop_offset, crop_scale, video_ds_factor=2,
                         rotation_matrix=None, content_crop_offset=(0, 0)):
    """将匹配分辨率下的 Homography 映射到原始正射图坐标系。

    变换链推导：
      H_half 将降采样视频帧像素映射到内容裁剪后的正射图像素。
      需要依次还原：
        (a) 视频降采样因子 S_video
        (b) 内容裁剪偏移 T_content（裁掉黑色填充时引入的偏移）
        (c) 预旋转 R_inv
        (d) 正射图裁剪偏移 + 降采样因子 crop_scale

    Parameters
    ----------
    H_half : ndarray, shape (3, 3)
        匹配分辨率下的 Homography。
    crop_offset : tuple (dx, dy)
        裁剪区域在原始正射图中的左上角偏移（像素）。
    crop_scale : float
        正射图区块的降采样缩放因子。
    video_ds_factor : int
        视频帧降采样因子。
    rotation_matrix : ndarray (3, 3) or None
        正射图预旋转矩阵。
    content_crop_offset : tuple (cx, cy)
        内容裁剪区域在旋转后完整画布中的左上角偏移。

    Returns
    -------
    H_ref_to_ortho_full : ndarray, shape (3, 3)
    """
    dx, dy = crop_offset
    ds = float(video_ds_factor)
    s = float(crop_scale)
    cx, cy = content_crop_offset

    S_video_inv = np.array([
        [1.0 / ds, 0.0,       0.0],
        [0.0,       1.0 / ds, 0.0],
        [0.0,       0.0,       1.0],
    ], dtype=np.float64)

    T_content_inv = np.array([
        [1.0, 0.0, float(cx)],
        [0.0, 1.0, float(cy)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    T_crop_to_full = np.array([
        [1.0 / s, 0.0,       float(dx)],
        [0.0,       1.0 / s, float(dy)],
        [0.0,       0.0,       1.0],
    ], dtype=np.float64)

    H_full = T_content_inv @ S_video_inv @ H_half.astype(np.float64)

    if rotation_matrix is not None:
        R_inv = np.linalg.inv(rotation_matrix)
        H_full = R_inv @ H_full

    H_ref_to_ortho_full = T_crop_to_full @ H_full

    print(f"[map_h_to_full_ortho] 变换链合成完成")
    print(f"  video_ds_factor={video_ds_factor}, crop_scale={crop_scale}, "
          f"crop_offset=({dx}, {dy})")
    if rotation_matrix is not None:
        print(f"  预旋转补偿: 已应用 R_inv")
    if cx != 0 or cy != 0:
        print(f"  内容裁剪补偿: offset=({cx}, {cy})")
    print(f"  H_ref_to_ortho_full:\n{H_ref_to_ortho_full}")

    return H_ref_to_ortho_full


# ---------------------------------------------------------------------------
# 8. 旋转/裁剪工具
# ---------------------------------------------------------------------------

def rotate_image(image, angle_deg):
    """对图像做顺时针旋转，返回旋转后的图像和 3x3 旋转矩阵。

    Parameters
    ----------
    image : ndarray (H, W, ...) or (H, W)
    angle_deg : float
        顺时针旋转角度（度）。

    Returns
    -------
    rotated : ndarray
    R : ndarray (3, 3)
    """
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)

    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)

    M[0, 2] += (new_w - w) / 2.0
    M[1, 2] += (new_h - h) / 2.0

    rotated = cv2.warpAffine(image, M, (new_w, new_h),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=0)

    R = np.eye(3, dtype=np.float64)
    R[:2, :] = M

    print(f"[rotate_image] {w}x{h} -> {new_w}x{new_h}, "
          f"顺时针旋转 {angle_deg:.1f}°")

    return rotated, R


def crop_to_content(image, black_thresh=5, pad_pixels=10):
    """裁剪图像到非黑色内容区域，去除旋转后产生的大面积黑色填充。

    Parameters
    ----------
    image : ndarray (H, W) or (H, W, C)
    black_thresh : int
    pad_pixels : int

    Returns
    -------
    cropped : ndarray
    offset : (ox, oy)
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    mask = (gray > black_thresh).astype(np.uint8)

    if pad_pixels > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * pad_pixels + 1, 2 * pad_pixels + 1))
        mask = cv2.dilate(mask, kernel)

    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        print("[crop_to_content] 警告：未找到非黑色内容")
        return image, (0, 0)

    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()

    h, w = image.shape[:2]
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(w - 1, x_max)
    y_max = min(h - 1, y_max)

    cropped = image[y_min:y_max + 1, x_min:x_max + 1]

    print(f"[crop_to_content] {w}x{h} -> {x_max - x_min + 1}x{y_max - y_min + 1}, "
          f"偏移 ({x_min}, {y_min})")

    return cropped, (x_min, y_min)


# ---------------------------------------------------------------------------
# 9. 自动粗平移搜索
# ---------------------------------------------------------------------------

def _gradient_image(image):
    """将图像转为 Sobel 梯度幅值图 (float32, 归一化到 0-1)。"""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    mag_max = mag.max()
    if mag_max > 1e-6:
        mag = mag / mag_max
    return mag


def _valid_mask(image, thresh=5):
    """返回非黑色区域掩膜 (bool)。"""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return gray > thresh


def estimate_coarse_translation_template_match(
        warped_ref, ortho_crop,
        search_range_px=300,
        black_thresh=5):
    """用梯度图模板匹配估计 warped_ref 与 ortho_crop 之间的粗平移偏移。

    从 ortho_crop 的有效区域中心取模板，在 warped_ref 上搜索最佳匹配位置。

    Parameters
    ----------
    warped_ref : ndarray (H, W, 3)
        H_coarse warp 后的参考帧。
    ortho_crop : ndarray (H, W, 3)
        正射图裁剪区块（与 warped_ref 同尺寸）。
    search_range_px : int
        最大搜索平移范围 (像素)。
    black_thresh : int
        黑色像素阈值。

    Returns
    -------
    dict: offset_x, offset_y, confidence, success
    """
    h, w = warped_ref.shape[:2]
    assert warped_ref.shape[:2] == ortho_crop.shape[:2], "两图尺寸必须相同"

    # 梯度图
    grad_ref = _gradient_image(warped_ref)
    grad_ortho = _gradient_image(ortho_crop)

    # 有效区域掩膜
    mask_ref = _valid_mask(warped_ref, black_thresh)
    mask_ortho = _valid_mask(ortho_crop, black_thresh)
    mask_both = mask_ref & mask_ortho

    # 找公共有效区域的外接矩形
    coords = np.where(mask_both)
    if len(coords[0]) < 100:
        print("[template_match] 有效重叠区域太小，无法估计平移")
        return {'offset_x': 0.0, 'offset_y': 0.0, 'confidence': 0.0, 'success': False}

    y_min, y_max = coords[0].min(), coords[0].max() + 1
    x_min, x_max = coords[1].min(), coords[1].max() + 1
    roi_h, roi_w = y_max - y_min, x_max - x_min

    # 从 ortho_crop 的有效区域中心取模板
    template_size = min(roi_w, roi_h, 300)
    if template_size < 80:
        print(f"[template_match] 模板太小 ({template_size}px)，无法估计平移")
        return {'offset_x': 0.0, 'offset_y': 0.0, 'confidence': 0.0, 'success': False}

    # 模板中心 = 有效区域中心
    cx = (x_min + x_max) // 2
    cy = (y_min + y_max) // 2
    t_half = template_size // 2
    t_x0 = max(cx - t_half, 0)
    t_y0 = max(cy - t_half, 0)
    t_x1 = min(t_x0 + template_size, w)
    t_y1 = min(t_y0 + template_size, h)

    # 确保模板不超出图像边界
    actual_tw = t_x1 - t_x0
    actual_th = t_y1 - t_y0
    if actual_tw < 80 or actual_th < 80:
        return {'offset_x': 0.0, 'offset_y': 0.0, 'confidence': 0.0, 'success': False}

    template = grad_ortho[t_y0:t_y1, t_x0:t_x1].astype(np.float32)

    # 在 warped_ref 的梯度图上搜索
    # matchTemplate 返回的图尺寸 = (W - tw + 1, H - th + 1)
    result = cv2.matchTemplate(grad_ref.astype(np.float32), template,
                               cv2.TM_CCOEFF_NORMED)

    # 找最佳匹配位置
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
    # max_loc 是匹配结果图的左上角坐标 → 对应 ref 中模板位置的左上角
    # ortho 中模板左上角 = (t_x0, t_y0)
    # 所以 ref 中模板左上角 = max_loc
    # 偏移 = ortho模板位置 - ref匹配位置
    match_x, match_y = max_loc
    offset_x = float(t_x0 - match_x)
    offset_y = float(t_y0 - match_y)

    # 限制搜索范围
    if abs(offset_x) > search_range_px or abs(offset_y) > search_range_px:
        print(f"[template_match] 偏移 ({offset_x:.0f}, {offset_y:.0f}) 超出搜索范围 "
              f"({search_range_px}px)，可能不可靠")
        return {'offset_x': offset_x, 'offset_y': offset_y,
                'confidence': float(max_val), 'success': False}

    success = max_val >= 0.3
    print(f"[template_match] 偏移 ({offset_x:.1f}, {offset_y:.1f}), "
          f"置信度={max_val:.3f}, {'成功' if success else '不可靠'}")
    return {'offset_x': offset_x, 'offset_y': offset_y,
            'confidence': float(max_val), 'success': success}


def refine_translation_ecc(warped_ref, ortho_crop,
                           initial_offset=(0.0, 0.0),
                           motion_type=cv2.MOTION_TRANSLATION,
                           max_iters=500, termination_eps=1e-6):
    """用 ECC (Enhanced Correlation Coefficient) 精调平移。

    在梯度图上运行，支持粗到细两级金字塔。

    Parameters
    ----------
    warped_ref, ortho_crop : ndarray (H, W, 3)
        两张同尺寸图像。
    initial_offset : tuple (tx, ty)
        初始平移估计（来自模板匹配）。
    motion_type : int
        cv2.MOTION_TRANSLATION 或 cv2.MOTION_EUCLIDEAN。
    max_iters : int
        最大迭代次数。
    termination_eps : float
        收敛阈值。

    Returns
    -------
    dict: offset_x, offset_y, correlation, success, warp_matrix
    """
    # 梯度图 + 掩膜
    grad_ref = _gradient_image(warped_ref)
    grad_ortho = _gradient_image(ortho_crop)
    mask_ref = _valid_mask(warped_ref, 5)
    mask_ortho = _valid_mask(ortho_crop, 5)
    mask_both = (mask_ref & mask_ortho).astype(np.uint8) * 255

    if mask_both.sum() < 1000:
        print("[ecc] 有效区域太小，跳过")
        return {'offset_x': initial_offset[0], 'offset_y': initial_offset[1],
                'correlation': 0.0, 'success': False, 'warp_matrix': None}

    # 将黑色区域的梯度设为 0
    grad_ref[mask_both == 0] = 0
    grad_ortho[mask_both == 0] = 0

    img1 = grad_ortho.astype(np.float32)  # template
    img2 = grad_ref.astype(np.float32)    # image to warp

    # 初始 warp 矩阵
    if motion_type == cv2.MOTION_TRANSLATION:
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        warp_matrix[0, 2] = initial_offset[0]
        warp_matrix[1, 2] = initial_offset[1]
    else:
        warp_matrix = np.eye(3, 3, dtype=np.float32)
        warp_matrix[0, 2] = initial_offset[0]
        warp_matrix[1, 2] = initial_offset[1]

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                max_iters, termination_eps)

    try:
        # Level 0: 半分辨率，更宽的收敛域
        scale = 2
        small1 = cv2.resize(img1, (img1.shape[1] // scale, img1.shape[0] // scale))
        small2 = cv2.resize(img2, (img2.shape[1] // scale, img2.shape[0] // scale))
        small_mask = cv2.resize(mask_both, (mask_both.shape[1] // scale, mask_both.shape[0] // scale),
                                interpolation=cv2.INTER_NEAREST)

        warp_small = warp_matrix.copy()
        warp_small[0, 2] /= scale
        warp_small[1, 2] /= scale

        cc_small, _ = cv2.findTransformECC(
            small1, small2, warp_small, motion_type, criteria,
            small_mask, 5)

        # 将粗结果作为精匹配的初始值
        warp_fine = warp_matrix.copy()
        warp_fine[0, 2] = warp_small[0, 2] * scale
        warp_fine[1, 2] = warp_small[1, 2] * scale

        cc, _ = cv2.findTransformECC(
            img1, img2, warp_fine, motion_type, criteria,
            mask_both, 5)
    except cv2.error as e:
        # ECC 可能因图像内容不够丰富而失败
        print(f"[ecc] 失败: {e}")
        return {'offset_x': initial_offset[0], 'offset_y': initial_offset[1],
                'correlation': 0.0, 'success': False, 'warp_matrix': None}

    tx = float(warp_fine[0, 2])
    ty = float(warp_fine[1, 2])
    correlation = float(cc)
    success = correlation >= 0.4

    print(f"[ecc] 平移 ({tx:.1f}, {ty:.1f}), 相关系数={correlation:.3f}, "
          f"{'成功' if success else '不可靠'}")
    return {'offset_x': tx, 'offset_y': ty,
            'correlation': correlation, 'success': success,
            'warp_matrix': warp_fine}


def search_best_translation(ref_img_bgr, ortho_crop_bgr, H_coarse_crop,
                            search_range_px=300, step_px=100,
                            center_offsets=None,
                            max_dim=1200, mode='clahe',
                            loftr_conf_thresh=0.2, device='cuda'):
    """网格搜索最佳平移偏移量，用特征匹配内点数评估。

    LoFTR 不可用时自动回退到 OpenCV SIFT。

    Returns
    -------
    best_offset : tuple (tx, ty)
    best_inliers : int
    results : list of ((tx, ty), inlier_count)
    """
    best_offset = (0.0, 0.0)
    best_inliers = 0
    results = []

    ortho_h, ortho_w = ortho_crop_bgr.shape[:2]

    # 检测是否可用 LoFTR
    use_loftr = False
    try:
        import torch
        from kornia.feature import LoFTR as _LoFTR  # noqa: F401
        use_loftr = True
    except ImportError:
        pass

    if use_loftr:
        ortho_tensor, ortho_scales, ortho_mask = prepare_loftr_input(
            ortho_crop_bgr, max_dim=max_dim, mode=mode)

    if center_offsets is not None:
        candidates = center_offsets
    else:
        offsets = np.arange(-search_range_px, search_range_px + 1, step_px)
        candidates = [(float(dx), float(dy)) for dx in offsets for dy in offsets]

    for tx, ty in candidates:
        tx, ty = round(tx, 1), round(ty, 1)
        try:
            T_shift = np.array([
                [1.0, 0.0, tx],
                [0.0, 1.0, ty],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            H_shifted = T_shift @ H_coarse_crop.astype(np.float64)

            warped = cv2.warpPerspective(
                ref_img_bgr, H_shifted, (ortho_w, ortho_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            overlap = compute_overlap_crop(warped, ortho_crop_bgr)
            ref_roi = overlap["roi_a"]
            ortho_roi = overlap["roi_b"]

            if ref_roi.shape[0] < 100 or ref_roi.shape[1] < 100:
                results.append(((tx, ty), 0))
                continue

            if use_loftr:
                ref_tensor, ref_scales, ref_mask = prepare_loftr_input(
                    ref_roi, max_dim=max_dim, mode=mode)
                ortho_roi_tensor, ortho_roi_scales, ortho_roi_mask = prepare_loftr_input(
                    ortho_roi, max_dim=max_dim, mode=mode)

                pts0, pts1, _ = run_loftr(
                    ref_tensor, ortho_roi_tensor,
                    confidence_threshold=loftr_conf_thresh,
                    mask0=ref_mask, mask1=ortho_roi_mask,
                    device=device)

                n_matches = len(pts0)
                if n_matches < 4:
                    results.append(((tx, ty), 0))
                    continue

                sx0, sy0 = ref_scales
                pts0_full = pts0 * np.array([sx0, sy0])
                sx1, sy1 = ortho_roi_scales
                pts1_full = pts1 * np.array([sx1, sy1])
            else:
                # 使用 OpenCV SIFT
                _, pts0_full, pts1_full = match_with_opencv_features(
                    ref_roi, ortho_roi, max_features=8000,
                    ratio_thresh=0.75, ransac_thresh=5.0)
                n_matches = len(pts0_full)
                if n_matches < 4:
                    results.append(((tx, ty), n_matches))
                    continue

            _, mask = cv2.findHomography(
                pts0_full.astype(np.float64), pts1_full.astype(np.float64),
                method=cv2.USAC_MAGSAC,
                ransacReprojThreshold=5.0, maxIters=5000, confidence=0.999)
            inliers = int(mask.sum()) if mask is not None else 0

        except Exception as e:
            print(f"[translation_search] offset=({tx:.0f},{ty:.0f}) 异常: {e}")
            inliers = 0

        results.append(((tx, ty), inliers))
        if inliers > best_inliers:
            best_inliers = inliers
            best_offset = (tx, ty)

    print(f"[translation_search] 最佳: ({best_offset[0]:.0f}, {best_offset[1]:.0f}), "
          f"内点={best_inliers}, 候选数={len(candidates)}")
    return best_offset, best_inliers, results


def auto_coarse_translation_search(warped_ref, ortho_crop, ref_img_bgr,
                                   H_coarse_crop,
                                   search_range_px=300,
                                   template_match_conf_thresh=0.3,
                                   ecc_corr_thresh=0.5,
                                   loftr_validation_thresh=15,
                                   grid_search_step_px=100,
                                   grid_search_range_px=150,
                                   max_dim=1200, mode='clahe',
                                   loftr_conf_thresh=0.2, device='cuda',
                                   save_debug=True, debug_dir=None):
    """自动粗平移搜索: 模板匹配 → ECC → LoFTR 验证 → 网格回退。

    Parameters
    ----------
    warped_ref : ndarray (H, W, 3)
        当前 warp 后的参考帧。
    ortho_crop : ndarray (H, W, 3)
        正射图裁剪。
    ref_img_bgr : ndarray (H, W, 3)
        原始未 warp 的参考帧。
    H_coarse_crop : ndarray (3, 3)
        当前粗单应性。
    search_range_px, template_match_conf_thresh, ecc_corr_thresh, ...
        策略参数。

    Returns
    -------
    dict: offset_x, offset_y, method, confidence, validation_inliers, debug_info
    """
    offset_x, offset_y = 0.0, 0.0
    method = 'none'
    confidence = 0.0
    debug_info = {}

    # --- Step 1: 模板匹配 ---
    print("\n[auto_translation] Step 1: 模板匹配估计粗偏移")
    tm_result = estimate_coarse_translation_template_match(
        warped_ref, ortho_crop, search_range_px=search_range_px)

    debug_info['template_match'] = tm_result

    if tm_result['success']:
        offset_x, offset_y = tm_result['offset_x'], tm_result['offset_y']
        confidence = tm_result['confidence']
        method = 'template_match'
        print(f"  模板匹配: ({offset_x:.1f}, {offset_y:.1f}), conf={confidence:.3f}")

        # --- Step 2: ECC 精调 ---
        print("[auto_translation] Step 2: ECC 精调")
        ecc_result = refine_translation_ecc(
            warped_ref, ortho_crop,
            initial_offset=(offset_x, offset_y))
        debug_info['ecc'] = ecc_result

        if ecc_result['success']:
            offset_x, offset_y = ecc_result['offset_x'], ecc_result['offset_y']
            confidence = ecc_result['correlation']
            method = 'template_match+ecc'
            print(f"  ECC: ({offset_x:.1f}, {offset_y:.1f}), corr={confidence:.3f}")
    else:
        # 即使不可靠也使用模板匹配的偏移作为网格搜索中心
        offset_x, offset_y = tm_result['offset_x'], tm_result['offset_y']
        print(f"  模板匹配不可靠 (conf={tm_result['confidence']:.3f}), "
              f"仍使用 ({offset_x:.0f}, {offset_y:.0f}) 作为网格搜索中心")

    # --- Step 3: LoFTR 验证 ---
    if method != 'none':
        print(f"[auto_translation] Step 3: LoFTR 验证 (偏移 {offset_x:.1f}, {offset_y:.1f})")
        validation_inliers = _validate_translation_with_loftr(
            ref_img_bgr, ortho_crop, H_coarse_crop,
            offset_x, offset_y,
            max_dim=max_dim, mode=mode,
            loftr_conf_thresh=loftr_conf_thresh, device=device)
        debug_info['validation_inliers'] = validation_inliers

        if validation_inliers >= loftr_validation_thresh:
            print(f"  LoFTR 验证通过: {validation_inliers} 内点 (阈值 {loftr_validation_thresh})")
            return _make_translation_result(
                offset_x, offset_y, method, confidence,
                validation_inliers, debug_info)

        print(f"  LoFTR 验证失败: {validation_inliers} 内点 < {loftr_validation_thresh}")

    # --- Step 4: 网格搜索回退 ---
    print(f"[auto_translation] Step 4: 网格搜索回退 "
          f"(中心=({offset_x:.0f},{offset_y:.0f}), 范围=±{grid_search_range_px}, 步长={grid_search_step_px})")

    # 生成以当前估计为中心的候选偏移
    offsets_x = np.arange(offset_x - grid_search_range_px,
                          offset_x + grid_search_range_px + 1,
                          grid_search_step_px)
    offsets_y = np.arange(offset_y - grid_search_range_px,
                          offset_y + grid_search_range_px + 1,
                          grid_search_step_px)
    candidates = [(float(dx), float(dy)) for dx in offsets_x for dy in offsets_y]

    best_offset, best_inliers, grid_results = search_best_translation(
        ref_img_bgr, ortho_crop, H_coarse_crop,
        center_offsets=candidates,
        max_dim=max_dim, mode=mode,
        loftr_conf_thresh=loftr_conf_thresh, device=device)
    debug_info['grid_results'] = grid_results

    if best_inliers >= loftr_validation_thresh:
        offset_x, offset_y = best_offset
        confidence = float(best_inliers)
        method = 'grid_search'
        print(f"  网格搜索成功: ({offset_x:.0f}, {offset_y:.0f}), 内点={best_inliers}")
    else:
        print(f"  网格搜索也未找到足够内点 (最佳={best_inliers})")
        # 使用网格搜索的最佳结果，即使未达阈值
        if best_inliers > 0:
            offset_x, offset_y = best_offset
            method = 'grid_search_low_confidence'

    return _make_translation_result(
        offset_x, offset_y, method, confidence,
        best_inliers if method.startswith('grid') else debug_info.get('validation_inliers', 0),
        debug_info)


def _validate_translation_with_loftr(ref_img_bgr, ortho_crop, H_coarse_crop,
                                     offset_x, offset_y,
                                     max_dim=1200, mode='clahe',
                                     loftr_conf_thresh=0.2, device='cuda'):
    """用特征匹配验证给定平移偏移的效果，返回内点数。LoFTR 不可用时回退 SIFT。"""
    ortho_h, ortho_w = ortho_crop.shape[:2]

    T_shift = np.array([
        [1.0, 0.0, float(offset_x)],
        [0.0, 1.0, float(offset_y)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    H_shifted = T_shift @ H_coarse_crop.astype(np.float64)

    warped = cv2.warpPerspective(
        ref_img_bgr, H_shifted, (ortho_w, ortho_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    overlap = compute_overlap_crop(warped, ortho_crop)
    ref_roi = overlap["roi_a"]
    ortho_roi = overlap["roi_b"]

    if ref_roi.shape[0] < 100 or ref_roi.shape[1] < 100:
        return 0

    # 检测是否可用 LoFTR
    use_loftr = False
    try:
        import torch
        from kornia.feature import LoFTR as _LoFTR  # noqa: F401
        use_loftr = True
    except ImportError:
        pass

    if use_loftr:
        ref_tensor, ref_scales, ref_mask = prepare_loftr_input(ref_roi, max_dim=max_dim, mode=mode)
        ortho_tensor, ortho_scales, ortho_mask = prepare_loftr_input(ortho_roi, max_dim=max_dim, mode=mode)

        pts0, pts1, _ = run_loftr(ref_tensor, ortho_tensor,
                                  confidence_threshold=loftr_conf_thresh,
                                  mask0=ref_mask, mask1=ortho_mask, device=device)

        if len(pts0) < 4:
            return 0

        sx0, sy0 = ref_scales
        sx1, sy1 = ortho_scales
        pts0_full = pts0 * np.array([sx0, sy0])
        pts1_full = pts1 * np.array([sx1, sy1])
    else:
        _, pts0_full, pts1_full = match_with_opencv_features(
            ref_roi, ortho_roi, max_features=8000,
            ratio_thresh=0.75, ransac_thresh=5.0)
        if len(pts0_full) < 4:
            return len(pts0_full)

    _, mask = cv2.findHomography(
        pts0_full.astype(np.float64), pts1_full.astype(np.float64),
        method=cv2.USAC_MAGSAC,
        ransacReprojThreshold=5.0, maxIters=5000, confidence=0.999)

    return int(mask.sum()) if mask is not None else 0


def _make_translation_result(offset_x, offset_y, method, confidence,
                             validation_inliers, debug_info):
    """构造平移搜索结果字典。"""
    return {
        'offset_x': offset_x,
        'offset_y': offset_y,
        'method': method,
        'confidence': confidence,
        'validation_inliers': validation_inliers,
        'debug_info': debug_info,
    }


def _search_fine_rotation_gps(ref_img, ortho_crop, H_coarse_crop,
                               range_deg=10.0, step_deg=0.1,
                               max_features=8000, ratio_thresh=0.75,
                               ransac_thresh=8.0):
    """在已平移修正的 H_coarse_crop 上搜索微小旋转修正。

    旋转在视频帧（输入）空间施加，与 80.5° 粗旋转补偿一致。
    用 SIFT 内点数评估每个旋转角度。

    参数
    ----------
    ref_img : ndarray (H, W, 3)
        原始参考帧
    ortho_crop : ndarray
        正射图裁剪区块
    H_coarse_crop : ndarray (3, 3)
        已含平移修正的 H_coarse_crop
    range_deg : float
        搜索范围 ±度
    step_deg : float
        搜索步长（度）

    返回
    -------
    best_angle : float
        最佳旋转角度修正（度）
    results : list of (angle, inliers)
    """
    ref_h, ref_w = ref_img.shape[:2]
    ortho_h, ortho_w = ortho_crop.shape[:2]

    best_angle = 0.0
    best_inliers = 0
    results = []

    # 基准内点数（当前 H，无旋转修正）
    warped = cv2.warpPerspective(
        ref_img, H_coarse_crop, (ortho_w, ortho_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    overlap = compute_overlap_crop(warped, ortho_crop)
    roi_a, roi_b = overlap["roi_a"], overlap["roi_b"]
    if roi_a.shape[0] < 100 or roi_a.shape[1] < 100:
        print("[rotation_search_gps] 重叠区域太小，跳过旋转搜索")
        return 0.0, [(0.0, 0)]

    _, pts_a, pts_b = match_with_opencv_features(
        roi_a, roi_b, max_features=max_features,
        ratio_thresh=ratio_thresh, ransac_thresh=ransac_thresh)
    baseline_inliers = len(pts_a)
    best_inliers = baseline_inliers
    results.append((0.0, baseline_inliers))
    print(f"[rotation_search_gps] 基准: angle=0.0°, inliers={baseline_inliers}")

    angles = np.arange(-range_deg, range_deg + step_deg * 0.1, step_deg)
    angles = angles[np.abs(angles) > 0.01]  # 跳过 0°（已测）

    for angle in angles:
        angle = round(float(angle), 2)
        try:
            # 在输入空间（视频帧）施加小旋转
            theta = np.deg2rad(angle)
            cx, cy = ref_w / 2.0, ref_h / 2.0
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            R_delta = np.array([
                [cos_t, -sin_t, cx * (1 - cos_t) + cy * sin_t],
                [sin_t,  cos_t, -cx * sin_t + cy * (1 - cos_t)],
                [0.0,    0.0,    1.0],
            ], dtype=np.float64)

            H_test = H_coarse_crop @ R_delta

            warped = cv2.warpPerspective(
                ref_img, H_test, (ortho_w, ortho_h),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            overlap = compute_overlap_crop(warped, ortho_crop)
            roi_a, roi_b = overlap["roi_a"], overlap["roi_b"]

            if roi_a.shape[0] < 100 or roi_a.shape[1] < 100:
                results.append((angle, 0))
                continue

            _, pts_a, pts_b = match_with_opencv_features(
                roi_a, roi_b, max_features=max_features,
                ratio_thresh=ratio_thresh, ransac_thresh=ransac_thresh)
            inliers = len(pts_a)

        except Exception as e:
            print(f"[rotation_search_gps] angle={angle:.2f}° 异常: {e}")
            inliers = 0

        results.append((angle, inliers))
        print(f"  angle={angle:+.2f}°: inliers={inliers}")

        if inliers > best_inliers:
            best_inliers = inliers
            best_angle = angle

    improvement = best_inliers - baseline_inliers
    print(f"[rotation_search_gps] 最佳: {best_angle:+.2f}° ({best_inliers} inliers, "
          f"基准={baseline_inliers}, 提升={improvement})")
    return best_angle, results


# ---------------------------------------------------------------------------
# 10. HSV 道路掩膜（保留，供 phase_minus1_road_roi.py 使用）
# ---------------------------------------------------------------------------

def create_road_mask_hsv(image, downsample_factor=1):
    """使用 HSV 色彩空间分割道路区域。

    Parameters
    ----------
    image : ndarray, shape (H, W, 3), dtype uint8
        输入 BGR 图像。
    downsample_factor : int
        对掩膜做降采样因子。

    Returns
    -------
    mask : ndarray, shape (H', W'), dtype uint8
        道路区域掩膜（255=道路, 0=非道路）。
    """
    h, w = image.shape[:2]

    if downsample_factor > 1:
        new_w, new_h = w // downsample_factor, h // downsample_factor
        img = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        img = image

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    vegetation = ((h_ch >= 30) & (h_ch <= 90) & (s_ch > 50)).astype(np.uint8) * 255
    veg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    vegetation = cv2.dilate(vegetation, veg_kernel, iterations=1)

    non_veg = (vegetation == 0)
    road_mask = (non_veg & (v_ch >= 60) & (v_ch <= 220)).astype(np.uint8) * 255

    clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, clean_kernel)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, close_kernel)

    n_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(
        road_mask, connectivity=8
    )
    min_area = (img.shape[0] * img.shape[1]) * 0.005
    filtered = np.zeros_like(road_mask)
    for i in range(1, n_labels):
        if stats_cc[i, cv2.CC_STAT_AREA] >= min_area:
            filtered[labels == i] = 255

    road_pct = (filtered > 0).sum() / filtered.size * 100
    print(f"[road_mask_hsv] 道路占比: {road_pct:.1f}% "
          f"({(filtered > 0).sum()}/{filtered.size} 像素), "
          f"输入 {w}x{h} → 输出 {filtered.shape[1]}x{filtered.shape[0]}")

    return filtered


# ---------------------------------------------------------------------------
# 10. 完整 Level 2 管线
# ---------------------------------------------------------------------------

def run_level2(ref_frame_path, ortho_crop, crop_offset, crop_scale,
               video_resolution, config=None):
    """执行完整 Level 2 配准管线（LoFTR + MAGSAC++）。

    Parameters
    ----------
    ref_frame_path : str or Path
        参考帧图像路径。
    ortho_crop : ndarray, shape (H, W) or (H, W, 3)
        裁剪降采样后的正射图区块。
    crop_offset : tuple (dx, dy)
        裁剪区域在原始正射图中的左上角偏移。
    crop_scale : float
        正射图区块的降采样缩放因子。
    video_resolution : tuple (W, H)
        原始视频分辨率。
    config : dict or None
        可选参数覆盖。

    Returns
    -------
    result : dict
        H_ref_to_ortho_full : ndarray (3, 3) or None
        matches : ndarray (M, 2) or None
        stats : dict
    """
    print("=" * 60)
    print("[level2] 开始 Level 2 精对齐管线 (LoFTR + MAGSAC++)")
    print("=" * 60)

    # ---- 默认参数 ----
    cfg = {
        'max_dim': 1200,
        'appearance_mode': 'clahe',
        'clahe_clip_limit': 3.0,
        'clahe_tile_grid_size': (8, 8),
        'gaussian_blur_ksize': 3,
        'rotation_search_enabled': True,
        'rotation_search_range_deg': 5.0,
        'rotation_search_step_deg': 1.0,
        'loftr_confidence_threshold': 0.2,
        'magsac_reproj_threshold': 5.0,
        'magsac_max_iters': 10000,
        'magsac_confidence': 0.9999,
        'min_inlier_count': 30,
        'min_inlier_ratio': 0.3,
        'spatial_grid': (3, 3),
        'min_points_per_cell': 3,
        'max_ratio_per_cell': 0.5,
        'coarse_rotation_deg': 0.0,
        'device': 'cuda',
    }
    if config is not None:
        cfg.update(config)

    # 处理 list→tuple 的配置
    if isinstance(cfg.get('spatial_grid'), list):
        cfg['spatial_grid'] = tuple(cfg['spatial_grid'])
    if isinstance(cfg.get('clahe_tile_grid_size'), list):
        cfg['clahe_tile_grid_size'] = tuple(cfg['clahe_tile_grid_size'])

    stats = {}
    rotation_matrix = None
    content_crop_offset = (0, 0)

    # ===== Step 0: 正射图预旋转 + 裁掉黑色填充 =====
    coarse_rot = cfg.get('coarse_rotation_deg', 0.0)
    if abs(coarse_rot) > 0.1:
        print(f"\n[level2] Step 0: 正射图预旋转 {coarse_rot:.1f}°")
        ortho_crop, rotation_matrix = rotate_image(ortho_crop, coarse_rot)
        ortho_crop, content_crop_offset = crop_to_content(
            ortho_crop, black_thresh=5, pad_pixels=10
        )

    # ===== Step 0b: 多角度旋转搜索 =====
    if cfg.get('rotation_search_enabled', False) and abs(coarse_rot) > 0.1:
        print(f"\n[level2] Step 0b: 多角度旋转搜索 "
              f"({coarse_rot:.1f}° ± {cfg['rotation_search_range_deg']:.1f}°, "
              f"步长 {cfg['rotation_search_step_deg']:.1f}°)")

        # 需要先加载参考帧用于搜索
        ref_frame_path = Path(ref_frame_path)
        if ref_frame_path.exists():
            ref_img_raw = cv2.imread(str(ref_frame_path))
            if ref_img_raw is not None:
                best_angle, rot_results = search_best_rotation(
                    ref_img_raw, ortho_crop,
                    center_angle=0.0,  # 已经预旋转过，在0°附近搜索微调
                    range_deg=cfg['rotation_search_range_deg'],
                    step_deg=cfg['rotation_search_step_deg'],
                    max_dim=cfg['max_dim'],
                    mode=cfg['appearance_mode'],
                    loftr_conf_thresh=cfg['loftr_confidence_threshold'],
                    device=cfg['device'],
                )
                stats['rotation_search_results'] = rot_results
                stats['rotation_search_best_angle'] = best_angle

                # 用最佳角度重新旋转原始正射图（撤销预旋转后再旋转到最佳角度）
                if abs(best_angle) > 0.1:
                    print(f"[level2] 用最佳角度 {best_angle:.1f}° 重新旋转正射图")
                    # 需要从原始ortho_crop重新开始
                    # 但ortho_crop已被修改，这里直接对当前ortho_crop做微调旋转
                    ortho_crop, R_delta = rotate_image(ortho_crop, best_angle)
                    ortho_crop, delta_offset = crop_to_content(ortho_crop)

                    # 更新旋转矩阵链
                    if rotation_matrix is not None:
                        rotation_matrix = R_delta @ rotation_matrix
                    else:
                        rotation_matrix = R_delta

                    # 更新内容裁剪偏移（叠加偏移）
                    ox, oy = content_crop_offset
                    dx_delta, dy_delta = delta_offset
                    content_crop_offset = (ox + dx_delta, oy + dy_delta)

    # ===== Step 1: 加载参考帧 =====
    print("\n[level2] Step 1: 加载参考帧")
    ref_frame_path = Path(ref_frame_path)
    if not ref_frame_path.exists():
        print(f"[level2] 错误：参考帧文件不存在: {ref_frame_path}")
        return {
            'H_ref_to_ortho_full': None,
            'matches': None,
            'stats': {'error': f'ref_frame_not_found: {ref_frame_path}'},
        }

    ref_img = cv2.imread(str(ref_frame_path))
    if ref_img is None:
        print(f"[level2] 错误：无法读取参考帧: {ref_frame_path}")
        return {
            'H_ref_to_ortho_full': None,
            'matches': None,
            'stats': {'error': f'cannot_read_ref_frame: {ref_frame_path}'},
        }

    ref_h_orig, ref_w_orig = ref_img.shape[:2]
    stats['ref_size'] = (ref_w_orig, ref_h_orig)

    # ===== Step 1b: GSD 归一化（统一地面分辨率） =====
    # 正射图可能比视频帧的 GSD 更精细，导致同一物理特征在两图中尺度不同
    # 将正射图降采样到与视频帧相同的 GSD，使 LoFTR 能正确匹配
    video_altitude = cfg.get('video_altitude', None)
    ortho_gsd = cfg.get('ortho_gsd', None)  # 正射图原始 GSD (m/px)
    gsd_scale = 1.0  # 正射图的额外缩放因子

    if video_altitude is not None and ortho_gsd is not None and ortho_gsd is not None:
        # 视频帧 GSD 计算（与 phase0_preprocess.py 公式一致）
        # pixel_size_um * altitude / focal_length_mm → m/px (at photo resolution)
        pixel_size_um = 3.39449
        focal_mm = 12.5007
        photo_w, photo_h = 5280, 2970
        gsd_photo = pixel_size_um * 1e-6 * video_altitude / (focal_mm * 1e-3)
        # 区分裁切/缩放模式计算视频帧 GSD
        frame_scale = ref_w_orig / photo_w
        ratio_video = ref_w_orig / ref_h_orig
        ratio_photo = photo_w / photo_h
        if abs(ratio_video - ratio_photo) < 0.01:
            # 缩放模式 (4K): 像素尺寸按比例放大
            video_gsd = gsd_photo / frame_scale
        else:
            # 裁切模式 (5.1K): 像素尺寸不变
            video_gsd = gsd_photo

        # 正射图裁剪的有效 GSD
        ortho_eff_gsd = ortho_gsd / crop_scale

        # 尺度比: video_gsd / ortho_gsd > 1 表示正射图更精细，需要降采样
        gsd_ratio = video_gsd / ortho_eff_gsd
        gsd_scale = gsd_ratio

        ortho_h0, ortho_w0 = ortho_crop.shape[:2]
        # 除以 gsd_ratio：正射图降采样到与视频帧相同的 GSD
        new_w = max(int(round(ortho_w0 / gsd_ratio)), 100)
        new_h = max(int(round(ortho_h0 / gsd_ratio)), 100)

        print(f"\n[level2] Step 1b: GSD 归一化")
        print(f"  视频帧 GSD: {video_gsd*100:.2f} cm/px (alt={video_altitude}m)")
        print(f"  正射图 GSD: {ortho_gsd*100:.2f} cm/px → 有效 {ortho_eff_gsd*100:.2f} cm/px")
        print(f"  尺度比: {gsd_ratio:.2f}x → 正射图 {ortho_w0}x{ortho_h0} → {new_w}x{new_h}")

        ortho_crop = cv2.resize(ortho_crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        print(f"\n[level2] Step 1b: GSD 归一化 — 未提供 altitude/ortho_gsd，跳过")
        print(f"  提示: 添加 --video-altitude 和 --ortho-gsd 参数可显著提升匹配效果")

    stats['ortho_size'] = (ortho_crop.shape[1], ortho_crop.shape[0])
    stats['gsd_scale'] = gsd_scale

    # ===== Step 2+3: 分块 LoFTR 匹配 =====
    print("\n[level2] Step 2+3: 分块 LoFTR 稠密匹配")
    device = cfg['device']

    pts_ref, pts_ortho, match_conf = match_with_tiling(
        ref_img, ortho_crop,
        max_dim=cfg['max_dim'],
        mode=cfg['appearance_mode'],
        loftr_conf_thresh=cfg['loftr_confidence_threshold'],
        tile_overlap=cfg.get('tile_overlap', 0.25),
        device=device,
    )

    n_raw_matches = len(pts_ref)
    stats['loftr_match_count'] = n_raw_matches

    if n_raw_matches < 4:
        print(f"[level2] 错误：LoFTR 匹配数量不足 ({n_raw_matches} 对)")
        return {
            'H_ref_to_ortho_full': None,
            'matches': np.empty((0, 2)),
            'stats': stats,
        }

    print(f"[level2] 坐标范围: ref {pts_ref.min(axis=0)}~{pts_ref.max(axis=0)}, "
          f"ortho {pts_ortho.min(axis=0)}~{pts_ortho.max(axis=0)}")

    # ===== Step 4: 空间分布检查 =====
    print("\n[level2] Step 4: 空间分布检查")
    spatial_result = check_spatial_distribution(
        pts_ref,
        image_size=(ref_w_orig, ref_h_orig),
        grid=cfg['spatial_grid'],
        min_points_per_cell=cfg['min_points_per_cell'],
        max_ratio_per_cell=cfg['max_ratio_per_cell'],
    )

    stats['spatial_pass'] = spatial_result['pass']
    stats['spatial_coverage'] = spatial_result['coverage']
    stats['spatial_details'] = spatial_result['details']

    # ===== Step 5: MAGSAC++ Homography =====
    print("\n[level2] Step 5: MAGSAC++ Homography 估计")

    magsac_result = estimate_homography_magsac(
        pts_ref,
        pts_ortho,
        reproj_thresh=cfg['magsac_reproj_threshold'],
        max_iters=cfg['magsac_max_iters'],
        confidence=cfg['magsac_confidence'],
    )

    H_half = magsac_result['H']
    stats['inlier_count'] = magsac_result['inlier_count']
    stats['inlier_ratio'] = magsac_result['inlier_ratio']
    stats['magsac_stats'] = magsac_result['stats']

    if H_half is None:
        print("[level2] 错误：Homography 估计失败")
        return {
            'H_ref_to_ortho_full': None,
            'matches': np.column_stack([pts_ref, pts_ortho]) if n_raw_matches > 0 else np.empty((0, 2)),
            'stats': stats,
        }

    # 质量检查
    min_inliers = cfg.get('min_inlier_count', 30)
    min_ratio = cfg.get('min_inlier_ratio', 0.3)

    if magsac_result['inlier_count'] < min_inliers:
        print(f"[level2] 警告：内点数量过少 ({magsac_result['inlier_count']}), "
              f"结果可能不可靠（建议 >= {min_inliers}）")

    if magsac_result['inlier_ratio'] < min_ratio:
        print(f"[level2] 警告：内点比例过低 ({magsac_result['inlier_ratio']:.1%}), "
              f"可能存在大量误匹配（建议 >= {min_ratio:.0%}）")

    # ===== Step 6: 坐标映射回原始正射图 =====
    print("\n[level2] Step 6: 坐标映射回原始正射图")

    # LoFTR 在 target_size 下匹配，需要将坐标映射到原图
    # H_half 是原图坐标系的 Homography（已还原 scale）
    # 但 LoFTR 输出的 pts_ref 是原始帧坐标，pts_ortho 是正射图区块坐标
    # 所以 H_half 是：原始帧 → 正射图区块坐标
    #
    # 与旧管线不同，这里不需要 video_ds_factor 和 crop_scale/ds_factor 的复合
    # H_half 直接就是原始帧→正射图区块坐标的映射
    # 只需要补偿：内容裁剪偏移、预旋转、裁剪区块→完整正射图

    # 构建简化变换链
    # H_half: 原始帧坐标 → GSD归一化后的正射图区块坐标
    # T_gsd_inv: GSD归一化后坐标 → GSD归一化前（原始裁剪区块内容）坐标
    # T_content_inv: 内容裁剪后坐标 → 旋转后画布坐标
    # R_inv: 旋转后画布坐标 → 原始裁剪区块坐标
    # T_crop_to_full: 裁剪区块坐标 → 完整正射图坐标

    cx, cy = content_crop_offset
    dx, dy = crop_offset
    s = float(crop_scale)

    # GSD 归一化补偿：缩放后的坐标除以 gsd_scale 还原
    T_gsd_inv = np.array([
        [1.0 / gsd_scale, 0.0,              0.0],
        [0.0,              1.0 / gsd_scale,  0.0],
        [0.0,              0.0,              1.0],
    ], dtype=np.float64)

    T_content_inv = np.array([
        [1.0, 0.0, float(cx)],
        [0.0, 1.0, float(cy)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    T_crop_to_full = np.array([
        [1.0 / s, 0.0,       float(dx)],
        [0.0,       1.0 / s, float(dy)],
        [0.0,       0.0,       1.0],
    ], dtype=np.float64)

    H_full = T_content_inv @ T_gsd_inv @ H_half.astype(np.float64)

    if rotation_matrix is not None:
        R_inv = np.linalg.inv(rotation_matrix)
        H_full = R_inv @ H_full

    H_ref_to_ortho_full = T_crop_to_full @ H_full

    print(f"[map_h_to_full_ortho] 变换链合成完成")
    print(f"  crop_scale={crop_scale}, crop_offset=({dx}, {dy})")
    if rotation_matrix is not None:
        print(f"  预旋转补偿: 已应用 R_inv")
    if cx != 0 or cy != 0:
        print(f"  内容裁剪补偿: offset=({cx}, {cy})")
    print(f"  H_ref_to_ortho_full:\n{H_ref_to_ortho_full}")

    # ===== 汇总输出 =====
    print("\n" + "=" * 60)
    print("[level2] Level 2 管线完成 (LoFTR + MAGSAC++)")
    print(f"  LoFTR 匹配:  {stats['loftr_match_count']}")
    print(f"  内点数:       {stats['inlier_count']}")
    print(f"  内点比例:     {stats['inlier_ratio']:.1%}")
    print(f"  空间分布:     {'通过' if stats['spatial_pass'] else '未通过'}")
    if 'rotation_search_best_angle' in stats:
        print(f"  旋转搜索:     最佳 {stats['rotation_search_best_angle']:.1f}°")
    print("=" * 60)

    matches_out = np.column_stack([pts_ref, pts_ortho]) if n_raw_matches > 0 else np.empty((0, 2))

    return {
        'H_ref_to_ortho_full': H_ref_to_ortho_full,
        'matches': matches_out,
        'stats': stats,
    }


# ===========================================================================
# GPS 模式辅助函数
# ===========================================================================

def warp_ref_to_crop_space(ref_frame, ortho_crop, H_coarse,
                            crop_offset, crop_scale, video_resolution,
                            gsd_scale=1.0, coarse_rotation_deg=0.0,
                            coarse_offset_x=None, coarse_offset_y=None,
                            save_debug=True, debug_dir=None):
    """用 H_coarse 将视频帧 warp 到裁剪降采样后正射图的坐标系。

    参数
    ----------
    ref_frame : ndarray
        参考帧 (H, W, 3) BGR
    ortho_crop : ndarray
        裁剪降采样后的正射图区块
    H_coarse : ndarray (3, 3)
        Level 1 产出的粗对齐矩阵（视频像素 → 原始正射图像素）
    crop_offset : tuple (dx, dy)
        裁剪区域在原始正射图中的左上角偏移
    crop_scale : float
        降采样缩放因子
    video_resolution : tuple (W, H)
        H_coarse 计算时使用的视频分辨率（用于修正分辨率不匹配）
    gsd_scale : float
        GSD 归一化额外缩放（ortho_crop 可能被进一步降采样）
    photo_image_size : tuple (W, H), optional
        照片模式图像尺寸，用于判断视频是裁切/缩放模式。
        默认 (5280, 2970) 即 DJI Mavic 3 Hasselblad 传感器。
    save_debug : bool
        是否保存叠加可视化

    返回
    -------
    dict
        warped_ref    : ndarray  warp 后的参考帧
        H_coarse_crop : ndarray (3,3)  视频像素 → 裁剪降采样后正射图像素
    """
    dx, dy = crop_offset
    s = float(crop_scale)

    # ===== 修正分辨率不匹配 =====
    # H_coarse 基于 video_resolution (如 3840x2160) 计算，
    # 但实际 ref_frame 可能是不同分辨率 (如 1920x1080)
    # 需要预缩放: H_corrected = H_coarse @ T_video_scale
    ref_h, ref_w = ref_frame.shape[:2]
    vid_w, vid_h = video_resolution
    scale_x = vid_w / ref_w
    scale_y = vid_h / ref_h

    H_work = H_coarse.astype(np.float64)
    if abs(scale_x - 1.0) > 1e-3 or abs(scale_y - 1.0) > 1e-3:
        T_video_scale = np.array([
            [scale_x, 0.0,     0.0],
            [0.0,     scale_y, 0.0],
            [0.0,     0.0,     1.0],
        ], dtype=np.float64)
        H_work = H_work @ T_video_scale
        print(f"[warp_ref_to_crop_space] 分辨率修正: "
              f"H_coarse假设 {vid_w}x{vid_h}, 实际 {ref_w}x{ref_h}, "
              f"scale=({scale_x:.3f}, {scale_y:.3f})")

    # ===== 补偿 SRT 缺失的 gb_yaw =====
    # DJI Mavic 3 SRT 可能不包含 gb_yaw 字段，导致 H_coarse 的旋转角=0°
    # 用配置文件中的 coarse_rotation_deg 作为补偿
    if abs(coarse_rotation_deg) > 0.1:
        theta = np.deg2rad(-coarse_rotation_deg)
        cx, cy = ref_w / 2.0, ref_h / 2.0
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        # R_around_center = T(center) @ R(θ) @ T(-center)
        # 保持中心点不变，旋转其他像素
        R_around_center = np.array([
            [cos_t, -sin_t, cx * (1 - cos_t) + cy * sin_t],
            [sin_t,  cos_t, -cx * sin_t + cy * (1 - cos_t)],
            [0.0,    0.0,    1.0],
        ], dtype=np.float64)
        H_work = H_work @ R_around_center
        print(f"[warp_ref_to_crop_space] 旋转补偿: {coarse_rotation_deg:.1f}° "
              f"(中心=({cx:.0f},{cy:.0f}))")

    # ===== 修正 GSD 比例误差 =====
    # compute_h_coarse() 内部用 photo pixel_size 计算 GSD，
    # 对于 4K（缩放模式），photo pixel_size ≠ video pixel_size，需要校正。
    # 对于 5.1K（裁切模式），pixel_size 不变，无需校正。
    # 通过宽高比判断模式：4K(16:9) 与 photo(5280:2970=16:8.97) 一致 → 缩放
    # 5.1K(5120:2700=16:8.44) 与 photo 不一致 → 裁切
    photo_w, photo_h = 5280, 2970
    ratio_video = vid_w / vid_h
    ratio_photo = photo_w / photo_h
    if abs(ratio_video - ratio_photo) < 0.01:
        # 宽高比一致 → 缩放模式 (如 4K) → H_coarse 的 scale 偏小，需要校正
        gsd_correction_r = photo_w / vid_w
    else:
        # 宽高比不一致 → 裁切模式 (如 5.1K) → pixel_size 不变，无需校正
        gsd_correction_r = 1.0
    if abs(gsd_correction_r - 1.0) > 1e-3:
        # 计算当前 H_work 把视频帧中心映射到正射图中的位置
        vid_center_h = np.array([ref_w / 2.0, ref_h / 2.0, 1.0])
        ortho_center_h = H_work @ vid_center_h
        ox_c = ortho_center_h[0] / ortho_center_h[2]
        oy_c = ortho_center_h[1] / ortho_center_h[2]

        # T(center) @ S(r) @ T(-center): 以 ortho_center 为中心缩放 r 倍
        T_scale_around_center = np.array([
            [gsd_correction_r, 0.0, ox_c * (1 - gsd_correction_r)],
            [0.0, gsd_correction_r, oy_c * (1 - gsd_correction_r)],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        H_work = T_scale_around_center @ H_work
        print(f"[warp_ref_to_crop_space] GSD 比例修正: r={gsd_correction_r:.4f}, "
              f"中心=({ox_c:.1f}, {oy_c:.1f})")

    # ===== 额外平移补偿（微调用） =====
    if coarse_offset_x is not None or coarse_offset_y is not None:
        tx = coarse_offset_x if coarse_offset_x is not None else 0.0
        ty = coarse_offset_y if coarse_offset_y is not None else 0.0
        T_offset = np.array([
            [1.0, 0.0, tx],
            [0.0, 1.0, ty],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        H_work = T_offset @ H_work
        print(f"[warp_ref_to_crop_space] 平移补偿: ({tx:.1f}, {ty:.1f}) 像素")

    # 原始正射图像素 → 裁剪降采样后正射图像素
    # 先平移到裁剪区域左上角，再缩放
    T_full_to_crop = np.array([
        [s, 0.0, -dx * s],
        [0.0, s, -dy * s],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    H_coarse_crop = T_full_to_crop @ H_work

    # 如果有额外 GSD 归一化，需将正射图坐标进一步缩放
    if abs(gsd_scale - 1.0) > 1e-6:
        T_gsd = np.array([
            [1.0 / gsd_scale, 0.0, 0.0],
            [0.0, 1.0 / gsd_scale, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        H_coarse_crop = T_gsd @ H_coarse_crop

    ortho_h, ortho_w = ortho_crop.shape[:2]
    warped_ref = cv2.warpPerspective(
        ref_frame, H_coarse_crop, (ortho_w, ortho_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    # 保存 debug overlay
    if save_debug:
        overlay = cv2.addWeighted(ortho_crop, 0.5, warped_ref, 0.5, 0)
        if debug_dir is None:
            debug_dir = Path("output")
        debug_path = Path(debug_dir) / "level2_gps_debug_overlay.png"
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_path), overlay)
        print(f"[warp_ref_to_crop_space] debug overlay 已保存: {debug_path}")

    return {
        "warped_ref": warped_ref,
        "H_coarse_crop": H_coarse_crop,
    }


def compute_overlap_crop(img_a, img_b, black_thresh=5, pad_pixels=10):
    """计算两张粗对齐图像的公共有效（非黑）区域，裁出相同范围。

    参数
    ----------
    img_a, img_b : ndarray
        两张相同尺寸的图像（通常是 warped_ref 和 ortho_crop）
    black_thresh : int
        低于此值视为黑色无效区域
    pad_pixels : int
        裁剪区域向外扩展的像素数

    返回
    -------
    dict
        roi_a      : ndarray  img_a 的裁剪区域
        roi_b      : ndarray  img_b 的裁剪区域
        offset     : tuple (x, y)  裁剪区域在原图中的左上角偏移
        crop_size  : tuple (w, h)  裁剪区域尺寸
    """
    h, w = img_a.shape[:2]
    assert img_a.shape[:2] == img_b.shape[:2], "两图尺寸必须相同"

    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY) if img_a.ndim == 3 else img_a
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY) if img_b.ndim == 3 else img_b

    mask_a = (gray_a > black_thresh).astype(np.uint8)
    mask_b = (gray_b > black_thresh).astype(np.uint8)
    mask_both = cv2.bitwise_and(mask_a, mask_b)

    # 用形态学膨胀稍微扩展有效区域
    if pad_pixels > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_pixels * 2 + 1, pad_pixels * 2 + 1))
        mask_both = cv2.dilate(mask_both, kernel, iterations=1)

    # 找外接矩形
    coords = np.where(mask_both > 0)
    if len(coords[0]) == 0:
        print("[compute_overlap_crop] 警告: 无有效重叠区域，使用全图")
        return {
            "roi_a": img_a,
            "roi_b": img_b,
            "offset": (0, 0),
            "crop_size": (w, h),
        }

    y_min, y_max = coords[0].min(), coords[0].max() + 1
    x_min, x_max = coords[1].min(), coords[1].max() + 1

    # 限制在图像范围内
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(w, x_max)
    y_max = min(h, y_max)

    roi_a = img_a[y_min:y_max, x_min:x_max].copy()
    roi_b = img_b[y_min:y_max, x_min:x_max].copy()

    print(f"[compute_overlap_crop] 重叠区域: ({x_min}, {y_min}) ~ ({x_max}, {y_max}), "
          f"尺寸: {x_max - x_min} x {y_max - y_min}")

    return {
        "roi_a": roi_a,
        "roi_b": roi_b,
        "offset": (x_min, y_min),
        "crop_size": (x_max - x_min, y_max - y_min),
    }


# ===========================================================================
# OpenCV 特征匹配 (LoFTR 替代方案, 不需要 torch)
# ===========================================================================

def match_with_opencv_features(img_a, img_b, max_features=8000,
                                ratio_thresh=0.75, ransac_thresh=5.0,
                                use_clahe=True):
    """使用 SIFT/ORB + RANSAC 估计两张图像间的残差 Homography。

    作为 LoFTR 的轻量替代方案，不需要 torch/kornia。
    适用于已粗对齐的图像对（残差旋转 <15°）。

    参数
    ----------
    img_a, img_b : ndarray (H, W, 3) or (H, W)
        两张尺寸相同的图像
    max_features : int
        最大特征点数
    ratio_thresh : float
        Lowe's ratio test 阈值
    ransac_thresh : float
        RANSAC 重投影阈值
    use_clahe : bool
        是否先做 CLAHE 增强再检测特征

    返回
    -------
    H_residual : ndarray (3,3) or None
        img_a → img_b 的 Homography
    pts_a : ndarray (N, 2)
        img_a 中的内点坐标
    pts_b : ndarray (N, 2)
        img_b 中的内点坐标
    """
    def _to_gray(img):
        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()
        if use_clahe:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        return gray

    gray_a = _to_gray(img_a)
    gray_b = _to_gray(img_b)

    # SIFT (专利已过期) 优先, ORB 兜底
    try:
        detector = cv2.SIFT_create(nfeatures=max_features)
        norm_type = cv2.NORM_L2
        feat_name = "SIFT"
    except Exception:
        detector = cv2.ORB_create(nfeatures=max_features)
        norm_type = cv2.NORM_HAMMING
        feat_name = "ORB"

    kp_a, desc_a = detector.detectAndCompute(gray_a, None)
    kp_b, desc_b = detector.detectAndCompute(gray_b, None)

    n_a = len(kp_a) if kp_a else 0
    n_b = len(kp_b) if kp_b else 0
    print(f"[opencv_match] {feat_name}: img_a={n_a} 特征, img_b={n_b} 特征")

    if desc_a is None or desc_b is None or n_a < 4 or n_b < 4:
        return None, np.empty((0, 2)), np.empty((0, 2))

    # BFMatcher + KNN
    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    matches = bf.knnMatch(desc_a, desc_b, k=2)

    # Lowe's ratio test
    good = []
    for m_n in matches:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < ratio_thresh * n.distance:
                good.append(m)

    print(f"[opencv_match] 匹配: {len(matches)} raw → {len(good)} good (ratio<{ratio_thresh})")

    if len(good) < 4:
        return None, np.empty((0, 2)), np.empty((0, 2))

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good])

    # MAGSAC++ 估计 Homography
    H, mask = cv2.findHomography(
        pts_a, pts_b,
        method=cv2.USAC_MAGSAC,
        ransacReprojThreshold=ransac_thresh,
        maxIters=10000,
        confidence=0.9999,
    )

    if H is None or mask is None:
        print("[opencv_match] Homography 估计失败")
        return None, pts_a, pts_b

    inlier_mask = mask.ravel().astype(bool)
    inlier_count = int(inlier_mask.sum())
    print(f"[opencv_match] MAGSAC++: {len(good)} 输入 → {inlier_count} inliers "
          f"({inlier_count / len(good):.1%})")

    return H, pts_a[inlier_mask], pts_b[inlier_mask]


# ---------------------------------------------------------------------------
# 11. 结构/几何一致性评价 + 偏移修正 (Step 7)
# ---------------------------------------------------------------------------

def detect_structural_edges(image, method='canny', config=None):
    """检测图像中的结构边缘（道路标线、车道线等）。

    Parameters
    ----------
    image : ndarray (H, W, 3) or (H, W)
        输入图像。
    method : str
        'canny' — Canny 边缘检测
        'gradient' — Sobel 梯度幅值 + Otsu 阈值
    config : dict or None
        canny_thresh1, canny_thresh2 等参数。

    Returns
    -------
    edges : ndarray (H, W), uint8, 0/255
        二值边缘图。
    """
    if config is None:
        config = {}

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if method == 'canny':
        thresh1 = config.get('canny_thresh1', 30)
        thresh2 = config.get('canny_thresh2', 80)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, thresh1, thresh2)
        # 形态学闭运算连接断裂边缘
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_k)
    else:  # gradient
        grad_img = _gradient_image(image)
        # Otsu 阈值
        grad_u8 = (grad_img * 255).astype(np.uint8)
        _, edges = cv2.threshold(grad_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    n_edge = cv2.countNonZero(edges)
    pct = n_edge / edges.size * 100
    print(f"[struct_edges] method={method}, 边缘像素={n_edge} ({pct:.1f}%)")
    return edges


def compute_bidirectional_chamfer(edges_a, edges_b, sample_step=2,
                                   huber_delta=5.0):
    """计算两张边缘图之间的双向 Chamfer 距离。

    Parameters
    ----------
    edges_a, edges_b : ndarray (H, W), uint8, 0/255
        两张边缘图。
    sample_step : int
        边缘点采样步长（降低计算量）。
    huber_delta : float
        Huber 损失阈值。

    Returns
    -------
    dict
    """
    h, w = edges_a.shape[:2]

    # 距离变换
    inv_b = cv2.bitwise_not(edges_b)
    dist_map_b = cv2.distanceTransform(inv_b, cv2.DIST_L2, 5)

    inv_a = cv2.bitwise_not(edges_a)
    dist_map_a = cv2.distanceTransform(inv_a, cv2.DIST_L2, 5)

    # 距离变换梯度（用于推断偏移方向）
    grad_bx = cv2.Sobel(dist_map_b, cv2.CV_64F, 1, 0, ksize=3)
    grad_by = cv2.Sobel(dist_map_b, cv2.CV_64F, 0, 1, ksize=3)

    # 采样 A 的边缘点
    pts_a = cv2.findNonZero(edges_a)
    if pts_a is None:
        return {
            'chamfer_ab': float('inf'), 'chamfer_ba': float('inf'),
            'chamfer_mean': float('inf'), 'chamfer_median': float('inf'),
            'n_points_a': 0, 'n_points_b': 0,
            'offset_dx': 0.0, 'offset_dy': 0.0,
        }

    pts_a = pts_a.reshape(-1, 2)  # (N, 2), [x, y]
    pts_a_sampled = pts_a[::sample_step]

    # A → B: A 的边缘点到 B 最近边缘的距离
    dists_ab = dist_map_b[pts_a_sampled[:, 1], pts_a_sampled[:, 0]]

    # 从距离场梯度推断偏移方向
    # dist_map_b 的梯度指向远离最近边缘的方向，取反得到趋近方向
    grad_x_vals = grad_bx[pts_a_sampled[:, 1], pts_a_sampled[:, 0]]
    grad_y_vals = grad_by[pts_a_sampled[:, 1], pts_a_sampled[:, 0]]
    # 只对距离较远的点（>1px）计算方向，近距离点方向不稳定
    far_mask = dists_ab > 1.0
    if far_mask.sum() > 5:
        # 梯度模归一化，取方向加权平均（用距离作为权重）
        weights = dists_ab[far_mask]
        dx_sum = -np.sum(grad_x_vals[far_mask] * weights)
        dy_sum = -np.sum(grad_y_vals[far_mask] * weights)
        norm = np.sqrt(dx_sum ** 2 + dy_sum ** 2)
        if norm > 1e-6:
            # 偏移量 = 加权平均方向 × 加权平均距离
            avg_dist = np.average(dists_ab[far_mask], weights=weights)
            offset_dx = dx_sum / norm * avg_dist
            offset_dy = dy_sum / norm * avg_dist
        else:
            offset_dx, offset_dy = 0.0, 0.0
    else:
        offset_dx, offset_dy = 0.0, 0.0

    # B → A: B 的边缘点到 A 最近边缘的距离
    pts_b = cv2.findNonZero(edges_b)
    if pts_b is None:
        return {
            'chamfer_ab': float(np.mean(dists_ab)),
            'chamfer_ba': float('inf'),
            'chamfer_mean': float('inf'), 'chamfer_median': float('inf'),
            'n_points_a': len(pts_a_sampled), 'n_points_b': 0,
            'offset_dx': float(offset_dx), 'offset_dy': float(offset_dy),
        }

    pts_b = pts_b.reshape(-1, 2)
    pts_b_sampled = pts_b[::sample_step]
    dists_ba = dist_map_a[pts_b_sampled[:, 1], pts_b_sampled[:, 0]]

    # Huber 鲁棒统计
    def _robust_mean(dists, delta):
        r = dists.astype(np.float64)
        abs_r = np.abs(r)
        quad = np.minimum(abs_r, delta)
        lin = abs_r - quad
        losses = 0.5 * quad ** 2 + delta * lin
        return float(np.mean(np.sqrt(2.0 * losses)))

    chamfer_ab = _robust_mean(dists_ab, huber_delta)
    chamfer_ba = _robust_mean(dists_ba, huber_delta)
    all_dists = np.concatenate([dists_ab, dists_ba])

    print(f"[chamfer] A→B={chamfer_ab:.2f}px, B→A={chamfer_ba:.2f}px, "
          f"mean={np.mean(all_dists):.2f}, median={np.median(all_dists):.2f}, "
          f"n_A={len(pts_a_sampled)}, n_B={len(pts_b_sampled)}, "
          f"gradient_offset=({offset_dx:.2f}, {offset_dy:.2f})")

    return {
        'chamfer_ab': chamfer_ab,
        'chamfer_ba': chamfer_ba,
        'chamfer_mean': float(np.mean(all_dists)),
        'chamfer_median': float(np.median(all_dists)),
        'n_points_a': len(pts_a_sampled),
        'n_points_b': len(pts_b_sampled),
        'offset_dx': float(offset_dx),
        'offset_dy': float(offset_dy),
        'dist_map_b': dist_map_b,
    }


def detect_offset_phase_correlation(image_a, image_b, upsample_factor=10):
    """用相位相关检测两张图之间的亚像素平移偏移。

    Parameters
    ----------
    image_a, image_b : ndarray (H, W, 3) or (H, W)
        两张图像（BGR 或灰度）。
    upsample_factor : int
        亚像素上采样因子（未使用，cv2.phaseCorrelate 自带亚像素精度）。

    Returns
    -------
    dict: {offset_x, offset_y, peak_value, success}
    """
    # 转为梯度幅值图（消除色调差异）
    grad_a = _gradient_image(image_a).astype(np.float32)
    grad_b = _gradient_image(image_b).astype(np.float32)

    # 相位相关
    try:
        retval, response = cv2.phaseCorrelate(grad_a, grad_b)
        dx, dy = float(retval[0]), float(retval[1])
    except cv2.error as e:
        print(f"[phase_corr] 失败: {e}")
        return {'offset_x': 0.0, 'offset_y': 0.0, 'peak_value': 0.0, 'success': False}

    magnitude = np.sqrt(dx ** 2 + dy ** 2)
    success = magnitude > 0.1  # 极小偏移视为成功但对齐已良好

    print(f"[phase_corr] 偏移=({dx:.2f}, {dy:.2f}), magnitude={magnitude:.2f}px, "
          f"{'检测到偏移' if magnitude > 0.5 else '对齐良好'}")

    return {
        'offset_x': float(dx),
        'offset_y': float(dy),
        'peak_value': float(magnitude),
        'success': success,
    }


def run_struct_eval_and_correction(ref_img, ortho_crop, H_refined_crop,
                                    struct_eval_cfg, debug_dir=None):
    """Step 7: 结构/几何一致性评价 + 偏移修正。

    Parameters
    ----------
    ref_img : ndarray
        原始参考帧 BGR。
    ortho_crop : ndarray
        正射图裁剪区块。
    H_refined_crop : ndarray (3, 3)
        Step 6 产出的精调单应性（视频像素 → ortho_crop 坐标）。
    struct_eval_cfg : dict
        struct_eval 配置节。
    debug_dir : str or Path or None
        debug 输出目录。

    Returns
    -------
    dict
    """
    edge_method = struct_eval_cfg.get('edge_method', 'canny')
    canny_cfg = {
        'canny_thresh1': struct_eval_cfg.get('canny_thresh1', 30),
        'canny_thresh2': struct_eval_cfg.get('canny_thresh2', 80),
    }
    sample_step = struct_eval_cfg.get('chamfer_sample_step', 2)
    huber_delta = struct_eval_cfg.get('chamfer_huber_delta', 5.0)
    bias_threshold = struct_eval_cfg.get('bias_threshold', 1.5)
    correction_method = struct_eval_cfg.get('correction_method', 'ecc')
    ecc_corr_thresh = struct_eval_cfg.get('ecc_corr_thresh', 0.4)
    max_iters = struct_eval_cfg.get('max_correction_iters', 2)
    save_debug = struct_eval_cfg.get('save_debug', True)

    ortho_h, ortho_w = ortho_crop.shape[:2]
    H_current = H_refined_crop.copy()
    total_tx, total_ty = 0.0, 0.0
    corrections_applied = 0
    eval_before = None

    for iteration in range(max_iters + 1):  # +1 for initial eval
        # Warp 参考帧
        warped = cv2.warpPerspective(
            ref_img, H_current, (ortho_w, ortho_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )

        # 计算重叠区域
        overlap = compute_overlap_crop(warped, ortho_crop)
        roi_w, roi_h = overlap["crop_size"]

        if roi_w < 100 or roi_h < 100:
            print(f"[struct_eval] iter={iteration}: 重叠区域太小 ({roi_w}x{roi_h})，跳过")
            break

        warped_roi = overlap["roi_a"]
        ortho_roi = overlap["roi_b"]
        roi_offset = overlap["offset"]

        # 检测边缘
        edges_warped = detect_structural_edges(warped_roi, method=edge_method, config=canny_cfg)
        edges_ortho = detect_structural_edges(ortho_roi, method=edge_method, config=canny_cfg)

        # 双向 Chamfer
        chamfer_result = compute_bidirectional_chamfer(
            edges_warped, edges_ortho,
            sample_step=sample_step, huber_delta=huber_delta,
        )

        # 相位相关检测偏移
        phase_result = detect_offset_phase_correlation(warped_roi, ortho_roi)

        eval_data = {
            'chamfer_mean': chamfer_result['chamfer_mean'],
            'chamfer_median': chamfer_result['chamfer_median'],
            'chamfer_ab': chamfer_result['chamfer_ab'],
            'chamfer_ba': chamfer_result['chamfer_ba'],
            'n_edge_points_warped': chamfer_result['n_points_a'],
            'n_edge_points_ortho': chamfer_result['n_points_b'],
            'phase_offset_x': phase_result['offset_x'],
            'phase_offset_y': phase_result['offset_y'],
            'phase_magnitude': phase_result['peak_value'],
            'gradient_offset_dx': chamfer_result['offset_dx'],
            'gradient_offset_dy': chamfer_result['offset_dy'],
            'roi_size': (roi_w, roi_h),
        }

        if iteration == 0:
            eval_before = eval_data
            print(f"[struct_eval] 初始评价: Chamfer_mean={chamfer_result['chamfer_mean']:.2f}px, "
                  f"Chamfer_median={chamfer_result['chamfer_median']:.2f}px, "
                  f"phase=({phase_result['offset_x']:.2f}, {phase_result['offset_y']:.2f})")
        else:
            print(f"[struct_eval] iter={iteration}: Chamfer_mean={chamfer_result['chamfer_mean']:.2f}px, "
                  f"phase=({phase_result['offset_x']:.2f}, {phase_result['offset_y']:.2f})")

        # 判断是否需要修正
        phase_mag = phase_result['peak_value']
        bias_detected = (chamfer_result['chamfer_mean'] > bias_threshold
                         or phase_mag > bias_threshold)

        eval_data['bias_detected'] = bias_detected

        if not bias_detected or iteration >= max_iters:
            # 无偏移或已达最大迭代次数
            if bias_detected and iteration >= max_iters:
                print(f"[struct_eval] 达到最大迭代次数 {max_iters}，仍有偏移")
            break

        # 确定修正偏移量（使用相位相关结果）
        correction_tx = phase_result['offset_x']
        correction_ty = phase_result['offset_y']
        method_used = 'phase_corr'

        if correction_method == 'ecc':
            # 用 ECC 精调
            ecc_result = refine_translation_ecc(
                warped, ortho_crop,
                initial_offset=(correction_tx, correction_ty),
                motion_type=cv2.MOTION_TRANSLATION,
            )
            if ecc_result['success']:
                correction_tx = ecc_result['offset_x']
                correction_ty = ecc_result['offset_y']
                method_used = 'phase_corr+ecc'
            else:
                print(f"[struct_eval] ECC 失败 (corr={ecc_result['correlation']:.3f})，"
                      f"使用相位相关结果")

        print(f"[struct_eval] 修正偏移: ({correction_tx:.2f}, {correction_ty:.2f}) "
              f"via {method_used}")

        # 应用平移修正（在 ortho_crop 坐标系中施加检测到的偏移）
        T_correction = np.array([
            [1.0, 0.0, correction_tx],
            [0.0, 1.0, correction_ty],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        H_current = T_correction @ H_current

        total_tx += correction_tx
        total_ty += correction_ty
        corrections_applied += 1

    # 最终评价
    if corrections_applied > 0:
        warped_final = cv2.warpPerspective(
            ref_img, H_current, (ortho_w, ortho_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        overlap_final = compute_overlap_crop(warped_final, ortho_crop)
        roi_final_w, roi_final_h = overlap_final["crop_size"]

        if roi_final_w >= 100 and roi_final_h >= 100:
            edges_w_final = detect_structural_edges(
                overlap_final["roi_a"], method=edge_method, config=canny_cfg)
            edges_o_final = detect_structural_edges(
                overlap_final["roi_b"], method=edge_method, config=canny_cfg)
            chamfer_final = compute_bidirectional_chamfer(
                edges_w_final, edges_o_final,
                sample_step=sample_step, huber_delta=huber_delta)
            phase_final = detect_offset_phase_correlation(
                overlap_final["roi_a"], overlap_final["roi_b"])

            eval_after = {
                'chamfer_mean': chamfer_final['chamfer_mean'],
                'chamfer_median': chamfer_final['chamfer_median'],
                'chamfer_ab': chamfer_final['chamfer_ab'],
                'chamfer_ba': chamfer_final['chamfer_ba'],
                'phase_offset_x': phase_final['offset_x'],
                'phase_offset_y': phase_final['offset_y'],
                'phase_magnitude': phase_final['peak_value'],
            }
        else:
            eval_after = eval_before
    else:
        eval_after = eval_before

    # Debug 可视化
    if save_debug and debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)

        # 边缘叠加图（修正后）
        warped_dbg = cv2.warpPerspective(
            ref_img, H_current, (ortho_w, ortho_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        edges_w_dbg = detect_structural_edges(warped_dbg, method=edge_method, config=canny_cfg)
        edges_o_dbg = detect_structural_edges(ortho_crop, method=edge_method, config=canny_cfg)

        # 绿=ortho 边缘，红=warped 边缘，重合=黄色
        overlay_edges = np.zeros((ortho_h, ortho_w, 3), dtype=np.uint8)
        overlay_edges[edges_o_dbg > 0] = [0, 255, 0]   # 绿
        red_mask = edges_w_dbg > 0
        overlay_edges[red_mask, 2] = np.clip(
            overlay_edges[red_mask, 2].astype(np.int32) + 255, 0, 255
        ).astype(np.uint8)

        # 半透明叠加到原始图
        bg = cv2.addWeighted(ortho_crop, 0.5, warped_dbg, 0.5, 0)
        mask_edge = (edges_o_dbg > 0) | (edges_w_dbg > 0)
        bg[mask_edge] = (bg[mask_edge].astype(np.float32) * 0.3
                         + overlay_edges[mask_edge].astype(np.float32) * 0.7).astype(np.uint8)
        edge_path = debug_dir / "level2_gps_struct_edges_overlay.png"
        cv2.imwrite(str(edge_path), bg)

        # Chamfer 距离热力图 (ROI 坐标空间，与边缘叠加图尺寸不同)
        if 'dist_map_b' in chamfer_result:
            dist_vis = chamfer_result['dist_map_b']
            dist_vis = np.clip(dist_vis, 0, 20)
            dist_vis = (dist_vis / 20.0 * 255).astype(np.uint8)
            heatmap = cv2.applyColorMap(dist_vis, cv2.COLORMAP_JET)
            chamfer_path = debug_dir / "level2_gps_struct_chamfer_heatmap.png"
            cv2.imwrite(str(chamfer_path), heatmap)

        # 修正前后对比 overlay
        if corrections_applied > 0 and eval_before is not None:
            overlay_after = cv2.addWeighted(ortho_crop, 0.5, warped_dbg, 0.5, 0)
            after_path = debug_dir / "level2_gps_struct_after.png"
            cv2.imwrite(str(after_path), overlay_after)

        print(f"[struct_eval] debug 可视化已保存至: {debug_dir}")

    print(f"[struct_eval] 完成: corrections={corrections_applied}, "
          f"total_offset=({total_tx:.2f}, {total_ty:.2f})")

    return {
        'H_refined_crop_corrected': H_current,
        'eval_before': eval_before,
        'eval_after': eval_after,
        'corrections_applied': corrections_applied,
        'total_correction_tx': total_tx,
        'total_correction_ty': total_ty,
    }


# ===========================================================================
# GPS 模式主函数
# ===========================================================================

def run_level2_gps(ref_frame_path, ortho_crop, H_coarse,
                   crop_offset, crop_scale, video_resolution, config=None,
                   debug_dir=None):
    """GPS 模式 Level 2 精对齐: H_coarse 粗对齐 + LoFTR 小范围精调。

    与 run_level2() 的区别:
      - 不做旋转搜索，直接用 H_coarse 预 warp
      - LoFTR 在已粗对齐的图像上匹配（内点率预期 >> 旧方案）
      - 坐标映射链大幅简化

    参数
    ----------
    ref_frame_path : str or Path
        参考帧图像路径
    ortho_crop : ndarray
        裁剪降采样后的正射图区块（来自 level1）
    H_coarse : ndarray (3, 3)
        Level 1 产出的粗对齐矩阵（视频像素 → 原始正射图像素）
    crop_offset : tuple (dx, dy)
        裁剪区域在原始正射图中的左上角偏移
    crop_scale : float
        降采样缩放因子
    video_resolution : tuple (W, H)
        原始视频分辨率
    config : dict or None
        可选参数覆盖

    返回
    -------
    dict
        H_ref_to_ortho_full : ndarray (3, 3) or None
        matches : ndarray (M, 4) or None
        stats : dict
    """
    print("=" * 60)
    print("[level2_gps] GPS 模式: H_coarse 粗对齐 + LoFTR 精调")
    print("=" * 60)

    # ---- 默认参数 ----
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
        'min_inlier_count': 30,
        'min_inlier_ratio': 0.3,
        'spatial_grid': (3, 3),
        'min_points_per_cell': 3,
        'max_ratio_per_cell': 0.5,
        'device': 'cuda',
        'save_debug': True,
    }
    if config is not None:
        cfg.update(config)

    if isinstance(cfg.get('spatial_grid'), list):
        cfg['spatial_grid'] = tuple(cfg['spatial_grid'])
    if isinstance(cfg.get('clahe_tile_grid_size'), list):
        cfg['clahe_tile_grid_size'] = tuple(cfg['clahe_tile_grid_size'])

    stats = {}

    # ===== 4K 自适应参数 =====
    # 根据视频分辨率自动调整 LoFTR 参数（原参数针对 1080p 调优）
    # 此处仅记录，在加载参考帧后根据实际分辨率应用
    stats['_need_4k_adapt'] = False  # 延迟到 Step 0 后设置

    # ===== Step 0: 加载参考帧 =====
    print("\n[level2_gps] Step 0: 加载参考帧")
    ref_frame_path = Path(ref_frame_path)
    if not ref_frame_path.exists():
        print(f"[level2_gps] 错误: 参考帧不存在: {ref_frame_path}")
        return {'H_ref_to_ortho_full': None, 'matches': None,
                'stats': {'error': f'ref_frame_not_found: {ref_frame_path}'}}

    # ---- RAM 预加载参考帧 ----
    ref_frame_key = str(ref_frame_path)
    _preloaded_cache = {}
    try:
        ref_frame_dir = ref_frame_path.parent
        _preloaded_cache = preload_frames_raw(ref_frame_dir)
        print(f"[level2_gps] 预加载 {len(_preloaded_cache)} 帧到 RAM ({ref_frame_dir})")
    except Exception as e:
        print(f"[level2_gps] 预加载失败，回退到直接读取: {e}")
    ref_img = decode_frame(_preloaded_cache, ref_frame_key)
    if ref_img is None:
        ref_img = cv2.imread(str(ref_frame_path))
    if ref_img is None:
        print(f"[level2_gps] 错误: 无法读取参考帧: {ref_frame_path}")
        return {'H_ref_to_ortho_full': None, 'matches': None,
                'stats': {'error': f'cannot_read_ref_frame: {ref_frame_path}'}}

    ref_h_orig, ref_w_orig = ref_img.shape[:2]
    stats['ref_size'] = (ref_w_orig, ref_h_orig)

    # 分辨率自适应参数
    # 三级分类: 5.1K+ (>4000), 4K (2500~4000), 低分辨率 (<2500)
    max_dim_orig = max(ref_h_orig, ref_w_orig)
    if max_dim_orig > 4000:
        # 5.1K+ (如 5120x2700): 更大的 LoFTR 输入和更宽松的 MAGSAC 阈值
        if cfg.get('max_dim') == 1200:
            cfg['max_dim'] = 2000
        if cfg.get('loftr_confidence_threshold') == 0.2:
            cfg['loftr_confidence_threshold'] = 0.15
        if cfg.get('magsac_reproj_threshold') == 5.0:
            cfg['magsac_reproj_threshold'] = 8.0
        print(f"[level2_gps] 5.1K+ 自适应: max_dim={cfg['max_dim']}, "
              f"loftr_conf={cfg['loftr_confidence_threshold']}, "
              f"magsac_thresh={cfg['magsac_reproj_threshold']}")
    elif max_dim_orig > 2500:
        # 4K (3840x2160)
        if cfg.get('max_dim') == 1200:
            cfg['max_dim'] = 1600
        if cfg.get('loftr_confidence_threshold') == 0.2:
            cfg['loftr_confidence_threshold'] = 0.15
        if cfg.get('magsac_reproj_threshold') == 5.0:
            cfg['magsac_reproj_threshold'] = 8.0
        print(f"[level2_gps] 4K 自适应: max_dim={cfg['max_dim']}, "
              f"loftr_conf={cfg['loftr_confidence_threshold']}, "
              f"magsac_thresh={cfg['magsac_reproj_threshold']}")

    # ===== Step 1: GSD 归一化 =====
    video_altitude = cfg.get('video_altitude', None)
    ortho_gsd = cfg.get('ortho_gsd', None)
    gsd_scale = 1.0

    if video_altitude is not None and ortho_gsd is not None:
        pixel_size_um = 3.39449
        focal_mm = 12.5007
        photo_w, photo_h = 5280, 2970
        gsd_photo = pixel_size_um * 1e-6 * video_altitude / (focal_mm * 1e-3)

        # 区分裁切/缩放模式：
        # 裁切模式 (5.1K): 宽高比与 photo 不同，像素尺寸不变 → video_gsd = gsd_photo
        # 缩放模式 (4K):   宽高比与 photo 相同，像素尺寸放大 → video_gsd = gsd_photo / frame_scale
        ratio_video = ref_w_orig / ref_h_orig
        ratio_photo = photo_w / photo_h
        frame_scale = ref_w_orig / photo_w
        if abs(ratio_video - ratio_photo) < 0.01:
            # 缩放模式 (4K): 像素尺寸按比例放大
            video_gsd = gsd_photo / frame_scale
        else:
            # 裁切模式 (5.1K): 像素尺寸不变
            video_gsd = gsd_photo

        ortho_eff_gsd = ortho_gsd / crop_scale
        gsd_ratio = video_gsd / ortho_eff_gsd
        gsd_scale = gsd_ratio

        ortho_h0, ortho_w0 = ortho_crop.shape[:2]
        new_w = max(int(round(ortho_w0 / gsd_ratio)), 100)
        new_h = max(int(round(ortho_h0 / gsd_ratio)), 100)

        print(f"\n[level2_gps] Step 1: GSD 归一化")
        print(f"  视频帧 GSD: {video_gsd*100:.2f} cm/px")
        print(f"  正射图有效 GSD: {ortho_eff_gsd*100:.2f} cm/px")
        print(f"  尺度比: {gsd_ratio:.2f}x → {ortho_w0}x{ortho_h0} → {new_w}x{new_h}")

        ortho_crop = cv2.resize(ortho_crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        print(f"\n[level2_gps] Step 1: GSD 归一化 — 跳过 (未提供 altitude/ortho_gsd)")

    stats['ortho_size'] = (ortho_crop.shape[1], ortho_crop.shape[0])
    stats['gsd_scale'] = gsd_scale

    # ===== Step 2: H_coarse warp 粗对齐 =====
    print("\n[level2_gps] Step 2: H_coarse warp 粗对齐")
    warp_result = warp_ref_to_crop_space(
        ref_img, ortho_crop, H_coarse,
        crop_offset, crop_scale, video_resolution,
        gsd_scale=gsd_scale,
        coarse_rotation_deg=cfg.get('coarse_rotation_deg', 0.0),
        coarse_offset_x=cfg.get('coarse_offset_x'),
        coarse_offset_y=cfg.get('coarse_offset_y'),
        save_debug=cfg.get('save_debug', True),
        debug_dir=debug_dir,
    )
    warped_ref = warp_result["warped_ref"]
    H_coarse_crop = warp_result["H_coarse_crop"]

    # ===== Step 2b: 自动粗平移搜索 =====
    auto_trans_cfg = cfg.get('auto_translation', {})
    if auto_trans_cfg.get('enabled', False):
        print(f"\n[level2_gps] Step 2b: 自动粗平移搜索")
        trans_result = auto_coarse_translation_search(
            warped_ref=warped_ref,
            ortho_crop=ortho_crop,
            ref_img_bgr=ref_img,
            H_coarse_crop=H_coarse_crop,
            search_range_px=auto_trans_cfg.get('search_range_px', 300),
            template_match_conf_thresh=auto_trans_cfg.get('template_match_conf_thresh', 0.3),
            ecc_corr_thresh=auto_trans_cfg.get('ecc_corr_thresh', 0.5),
            loftr_validation_thresh=auto_trans_cfg.get('loftr_validation_thresh', 15),
            grid_search_step_px=auto_trans_cfg.get('grid_search_step_px', 100),
            grid_search_range_px=auto_trans_cfg.get('grid_search_range_px', 150),
            max_dim=cfg['max_dim'],
            mode=cfg['appearance_mode'],
            loftr_conf_thresh=cfg['loftr_confidence_threshold'],
            device=cfg['device'],
            save_debug=cfg.get('save_debug', True),
            debug_dir=debug_dir,
        )
        stats['auto_translation'] = trans_result

        if trans_result['method'] != 'none':
            tx = trans_result['offset_x']
            ty = trans_result['offset_y']
            print(f"  应用自动平移修正: ({tx:.1f}, {ty:.1f}) via {trans_result['method']}")

            # 将平移修正叠加到 H_coarse_crop
            T_correction = np.array([
                [1.0, 0.0, float(tx)],
                [0.0, 1.0, float(ty)],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            H_coarse_crop = T_correction @ H_coarse_crop

            # 重新 warp 参考帧
            ortho_h, ortho_w = ortho_crop.shape[:2]
            warped_ref = cv2.warpPerspective(
                ref_img, H_coarse_crop, (ortho_w, ortho_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )

            # 保存修正后的 debug overlay
            if cfg.get('save_debug', True) and debug_dir is not None:
                overlay_corrected = cv2.addWeighted(ortho_crop, 0.5, warped_ref, 0.5, 0)
                debug_path_corrected = Path(debug_dir) / "level2_gps_debug_overlay_corrected.png"
                debug_path_corrected.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(debug_path_corrected), overlay_corrected)
                print(f"  修正后 overlay 已保存: {debug_path_corrected}")
        else:
            print("  自动平移搜索未找到有效偏移，使用原始 warp")

    # ===== Step 2c: 微小旋转修正 =====
    rotation_refine_cfg = cfg.get('rotation_refine', {})
    if rotation_refine_cfg.get('enabled', False):
        print(f"\n[level2_gps] Step 2c: 微小旋转修正")
        best_rot_angle, rot_results = _search_fine_rotation_gps(
            ref_img, ortho_crop, H_coarse_crop,
            range_deg=rotation_refine_cfg.get('range_deg', 2.0),
            step_deg=rotation_refine_cfg.get('step_deg', 0.5),
            ransac_thresh=cfg.get('magsac_reproj_threshold', 8.0),
        )
        stats['rotation_refine_results'] = rot_results
        stats['rotation_refine_best_angle'] = best_rot_angle

        if abs(best_rot_angle) > 0.01:
            print(f"  应用旋转修正: {best_rot_angle:+.2f}°")
            ref_h, ref_w = ref_img.shape[:2]
            theta = np.deg2rad(best_rot_angle)
            cx, cy = ref_w / 2.0, ref_h / 2.0
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            R_delta = np.array([
                [cos_t, -sin_t, cx * (1 - cos_t) + cy * sin_t],
                [sin_t,  cos_t, -cx * sin_t + cy * (1 - cos_t)],
                [0.0,    0.0,    1.0],
            ], dtype=np.float64)
            H_coarse_crop = H_coarse_crop @ R_delta

            # 重新 warp 参考帧
            ortho_h, ortho_w = ortho_crop.shape[:2]
            warped_ref = cv2.warpPerspective(
                ref_img, H_coarse_crop, (ortho_w, ortho_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )

            # 保存旋转修正后的 debug overlay
            if cfg.get('save_debug', True) and debug_dir is not None:
                overlay_rot = cv2.addWeighted(ortho_crop, 0.5, warped_ref, 0.5, 0)
                debug_path_rot = Path(debug_dir) / "level2_gps_debug_overlay_rot_corrected.png"
                debug_path_rot.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(debug_path_rot), overlay_rot)
                print(f"  旋转修正 overlay 已保存: {debug_path_rot}")

    # ===== Step 3: 裁出重叠区域 =====
    print("\n[level2_gps] Step 3: 计算重叠区域")
    overlap = compute_overlap_crop(warped_ref, ortho_crop)
    ref_roi = overlap["roi_a"]
    ortho_roi = overlap["roi_b"]
    roi_offset = overlap["offset"]

    roi_h, roi_w = ref_roi.shape[:2]
    print(f"  ROI 尺寸: {roi_w} x {roi_h}")

    if roi_w < 100 or roi_h < 100:
        print("[level2_gps] 错误: 重叠区域太小，无法匹配")
        return {'H_ref_to_ortho_full': None, 'matches': None,
                'stats': {**stats, 'error': 'overlap_too_small'}}

    # ===== Step 4: 特征匹配 =====
    # 优先 LoFTR (稠密匹配), 不可用时回退 OpenCV SIFT/ORB
    use_loftr = False
    try:
        import torch
        from kornia.feature import LoFTR as _LoFTR  # noqa: F401
        use_loftr = True
    except ImportError:
        pass

    if use_loftr:
        print("\n[level2_gps] Step 4: LoFTR 稠密匹配 (预对齐)")
        device = cfg['device']

        tensor_ref, (sx_ref, sy_ref), valid_ref = prepare_loftr_input(
            ref_roi, max_dim=cfg['max_dim'], mode=cfg['appearance_mode'])
        tensor_ortho, (sx_ortho, sy_ortho), valid_ortho = prepare_loftr_input(
            ortho_roi, max_dim=cfg['max_dim'], mode=cfg['appearance_mode'])

        pts_ref_roi, pts_ortho_roi, _ = run_loftr(
            tensor_ref, tensor_ortho,
            mask0=valid_ref, mask1=valid_ortho,
            confidence_threshold=cfg['loftr_confidence_threshold'],
            device=device,
        )

        pts_ref_roi = pts_ref_roi / np.array([sx_ref, sy_ref])
        pts_ortho_roi = pts_ortho_roi / np.array([sx_ortho, sy_ortho])

        n_matches = len(pts_ref_roi)
        stats['match_method'] = 'LoFTR'
        stats['loftr_match_count'] = n_matches
        print(f"  LoFTR 匹配数: {n_matches}")
    else:
        print("\n[level2_gps] Step 4: OpenCV SIFT 匹配 (预对齐, torch 不可用)")
        H_residual_roi, pts_ref_roi, pts_ortho_roi = match_with_opencv_features(
            ref_roi, ortho_roi,
            max_features=8000,
            ratio_thresh=0.75,
            ransac_thresh=cfg['magsac_reproj_threshold'],
        )
        n_matches = len(pts_ref_roi)
        stats['match_method'] = 'OpenCV_SIFT'
        stats['loftr_match_count'] = n_matches
        print(f"  SIFT 内点数: {n_matches}")

    if n_matches < 4:
        print("[level2_gps] 错误: 匹配数不足")
        return {'H_ref_to_ortho_full': None, 'matches': np.empty((0, 4)),
                'stats': stats}

    # ===== Step 5: 估计 H_residual =====
    print("\n[level2_gps] Step 5: 残差 Homography 估计")

    if use_loftr:
        # LoFTR 模式: 用 MAGSAC++ 过滤外点并估计 H
        magsac_result = estimate_homography_magsac(
            pts_ref_roi, pts_ortho_roi,
            reproj_thresh=cfg['magsac_reproj_threshold'],
            max_iters=cfg['magsac_max_iters'],
            confidence=cfg['magsac_confidence'],
        )
        H_residual_roi = magsac_result['H']
        stats['inlier_count'] = magsac_result['inlier_count']
        stats['inlier_ratio'] = magsac_result['inlier_ratio']
        stats['magsac_stats'] = magsac_result['stats']
    else:
        # OpenCV SIFT 模式: H 已在 match_with_opencv_features 中估计
        # 直接使用，内点数即匹配点数
        stats['inlier_count'] = n_matches
        stats['inlier_ratio'] = 1.0

    if H_residual_roi is None:
        print("[level2_gps] 错误: Homography 估计失败")
        return {'H_ref_to_ortho_full': None, 'matches': None, 'stats': stats}

    print(f"  内点数: {stats['inlier_count']}, "
          f"内点率: {stats['inlier_ratio']:.1%}")

    # ===== Step 6: 坐标映射 =====
    print("\n[level2_gps] Step 6: 坐标映射回原始正射图")

    # H_residual_roi: ROI 坐标系内的残差（ortho_roi 坐标 → warped_ref ROI 坐标）
    # 但 MAGSAC 输入是 (pts_ref, pts_ortho)，所以 H_residual: ref_roi → ortho_roi
    #
    # 需要将 H_residual 从 ROI 坐标系提升到 ortho_crop 坐标系:
    # H_residual_crop = T_roi_to_crop @ H_residual_roi @ T_roi_from_crop_ref
    # 其中:
    #   T_roi_from_crop_ref: ref_roi 坐标 → warped_ref crop 坐标 (= 加偏移)
    #   但 warped_ref 和 ortho_crop 共享同一坐标系
    #   T_roi_to_crop: ortho_roi 坐标 → ortho_crop 坐标 (= 加偏移)

    ox, oy = roi_offset
    T_roi_offset = np.array([
        [1.0, 0.0, float(ox)],
        [0.0, 1.0, float(oy)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # H_residual_roi: ref_roi → ortho_roi
    # T_roi_offset: (ox,oy) 偏移补偿，把 ROI 坐标还原到 crop 坐标
    # H_residual_crop = T_roi_offset @ H_residual_roi @ inv(T_roi_offset)
    # 其中 inv(T_roi_offset) 把 ref_crop 坐标平移到 ref_roi 坐标
    H_residual_crop = T_roi_offset @ H_residual_roi.astype(np.float64) @ np.linalg.inv(T_roi_offset)

    # H_coarse_crop: 视频原始像素 → ortho_crop 坐标 (含 GSD 缩放)
    # H_residual_crop: 视频原始像素 (在 crop 空间) 的残差修正
    #
    # 完整映射: 视频像素 → ortho_crop 坐标 (精调后)
    # H_refined_crop = H_residual_crop @ H_coarse_crop
    H_refined_crop = H_residual_crop @ H_coarse_crop

    # ortho_crop 坐标 → 原始正射图像素
    # 逆变换: crop 坐标 → 原始正射图坐标
    s = float(crop_scale)
    dx, dy = crop_offset

    # 如果有 GSD 归一化，先还原
    T_gsd_inv = np.eye(3, dtype=np.float64)
    if abs(gsd_scale - 1.0) > 1e-6:
        T_gsd_inv = np.array([
            [gsd_scale, 0.0, 0.0],
            [0.0, gsd_scale, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    T_crop_to_full = np.array([
        [1.0 / s, 0.0, float(dx)],
        [0.0, 1.0 / s, float(dy)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # H_ref_to_ortho_full = T_crop_to_full @ T_gsd_inv @ H_refined_crop
    H_ref_to_ortho_full = T_crop_to_full @ T_gsd_inv @ H_refined_crop

    print(f"[level2_gps] 变换链合成完成")
    print(f"  crop_scale={crop_scale}, crop_offset=({dx}, {dy}), gsd_scale={gsd_scale:.2f}")
    print(f"  H_ref_to_ortho_full:\n{H_ref_to_ortho_full}")

    # ===== Step 7: 结构/几何一致性精度评价 + 偏移修正 =====
    struct_eval_cfg = cfg.get('struct_eval', {})
    if struct_eval_cfg.get('enabled', False):
        print("\n[level2_gps] Step 7: 结构/几何一致性精度评价 + 偏移修正")
        struct_result = run_struct_eval_and_correction(
            ref_img, ortho_crop, H_refined_crop,
            struct_eval_cfg, debug_dir=debug_dir,
        )
        stats['struct_eval'] = struct_result

        if struct_result.get('corrections_applied', 0) > 0:
            H_refined_crop = struct_result['H_refined_crop_corrected']
            # 重新推导完整正射图坐标映射
            H_ref_to_ortho_full = T_crop_to_full @ T_gsd_inv @ H_refined_crop
            print(f"  修正后 H_ref_to_ortho_full 已更新")
            print(f"  总修正量: ({struct_result['total_correction_tx']:.2f}, "
                  f"{struct_result['total_correction_ty']:.2f}) px (crop space)")

    # ===== 精调后 debug overlay =====
    if cfg.get('save_debug', True):
        # 用精调后的 H_refined_crop 重新 warp 参考帧
        ortho_h, ortho_w = ortho_crop.shape[:2]
        warped_refined = cv2.warpPerspective(
            ref_img, H_refined_crop, (ortho_w, ortho_h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        overlay_refined = cv2.addWeighted(ortho_crop, 0.5, warped_refined, 0.5, 0)
        if debug_dir is None:
            debug_dir = Path("output")
        debug_path_refined = Path(debug_dir) / "level2_gps_refined_overlay.png"
        debug_path_refined.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_path_refined), overlay_refined)
        print(f"\n[level2_gps] 精调后 overlay 已保存: {debug_path_refined}")

    # ===== Step 5b/5c: TPS 非线性校正（路线 B） =====
    tps_result = None
    tps_cfg = cfg.get('nonlinear_correction', {})
    if tps_cfg.get('enabled', False) and use_loftr and H_residual_roi is not None:
        print("\n[level2_gps] Step 5b: TPS 非线性残差分析")

        # 计算残差
        inlier_mask = magsac_result.get('mask', None)
        residual_result = compute_residuals(
            pts_ref_roi, pts_ortho_roi, H_residual_roi,
            inlier_mask=inlier_mask,
        )
        stats['residual_stats'] = {
            'mean': residual_result['mean'],
            'median': residual_result['median'],
            'max': residual_result['max'],
            'rmse': residual_result['rmse'],
        }

        # 残差太小则跳过 TPS
        if residual_result['rmse'] < 1.0:
            print(f"  RMSE={residual_result['rmse']:.3f}px < 1.0px, 全局 H 已足够，跳过 TPS")
        elif len(residual_result['pts_ref']) < 20:
            print(f"  内点数={len(residual_result['pts_ref'])} < 20, 跳过 TPS")
        else:
            # Step 5c: 拟合 TPS
            print("[level2_gps] Step 5c: TPS 拟合 + 稠密校正场")
            tps_model = fit_tps_correction(
                pts_at=residual_result['pts_predicted'],
                residuals=residual_result['residuals'],
                regularization=tps_cfg.get('tps_regularization', 0.0),
            )

            ortho_h, ortho_w = ortho_crop.shape[:2]
            map_dx, map_dy = generate_dense_correction_field(
                tps_model, shape=(ortho_h, ortho_w),
                roi_offset=roi_offset,
                step=tps_cfg.get('field_step', 4),
            )

            # Step 6b: 保存校正数据 + TPS 叠加图
            print("[level2_gps] Step 6b: TPS 校正叠加图")
            if debug_dir is None:
                debug_dir = Path("output")
            correction_path = Path(debug_dir).parent / 'nonlinear_correction.npz'
            save_correction_data(
                correction_path, tps_model, map_dx, map_dy,
                roi_offset, (ortho_h, ortho_w),
                stats['residual_stats'],
            )

            _ = apply_tps_overlay(
                ref_img, H_refined_crop, ortho_crop,
                map_dx, map_dy,
                save_debug=cfg.get('save_debug', True),
                debug_dir=debug_dir,
            )

            tps_result = {
                'tps_model': tps_model,
                'map_dx': map_dx,
                'map_dy': map_dy,
                'roi_offset': roi_offset,
                'ortho_crop_shape': (ortho_h, ortho_w),
            }

            # Step 6c: 路线 A — 畸变系数修正
            if tps_cfg.get('refine_distortion', False):
                print("\n[level2_gps] Step 6c: 畸变系数修正（路线 A）")
                photo_calib = cfg.get('photo_calibration', None)
                if photo_calib is not None:
                    distortion_result = estimate_distortion_coefficients(
                        residuals=residual_result['residuals'],
                        pts_ref_roi=residual_result['pts_ref'],
                        H_residual_roi=H_residual_roi,
                        roi_offset=roi_offset,
                        H_coarse_crop=H_coarse_crop,
                        photo_calibration=photo_calib,
                        video_resolution=video_resolution,
                    )
                    stats['distortion_refinement'] = distortion_result
                else:
                    print("  跳过: 配置中未提供 photo_calibration")

    # ===== 汇总 =====
    print("\n" + "=" * 60)
    print("[level2_gps] GPS 模式 Level 2 完成")
    print(f"  LoFTR 匹配:  {stats['loftr_match_count']}")
    print(f"  内点数:       {stats['inlier_count']}")
    print(f"  内点比例:     {stats['inlier_ratio']:.1%}")
    if tps_result is not None:
        print(f"  TPS 校正:    已启用")
    print("=" * 60)

    matches_out = np.column_stack([pts_ref_roi, pts_ortho_roi]) if n_matches > 0 else np.empty((0, 4))

    return {
        'H_ref_to_ortho_full': H_ref_to_ortho_full,
        'matches': matches_out,
        'stats': stats,
        'nonlinear_correction': tps_result,
    }


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def _process_single_video(video_name, args, level1_cfg, level2_cfg):
    """处理单个视频的 Level 2 管线。

    Parameters
    ----------
    video_name : str
        视频名称 (如 DJI_0026)
    args : argparse.Namespace
        CLI 参数
    level1_cfg : dict
        Level 1 YAML 配置
    level2_cfg : dict
        Level 2 YAML 配置

    Returns
    -------
    bool : True 表示成功
    """
    _base = Path(f'outputs/vedio/{video_name}')

    ref_frame = args.ref_frame or str(_base / 'ref_frame.png')
    ortho_crop_path = args.ortho_crop or str(_base / 'ortho_crop.png')
    H_coarse_path_str = args.H_coarse or str(_base / 'H_coarse.npy')
    crop_params_path_str = args.crop_params or str(_base / 'crop_params.npz')
    output_path_str = args.output or str(_base / 'H_ref_to_ortho.npy')

    # 检查必要文件
    for fp, label in [(ref_frame, 'ref_frame'),
                      (ortho_crop_path, 'ortho_crop'),
                      (H_coarse_path_str, 'H_coarse'),
                      (crop_params_path_str, 'crop_params')]:
        if not Path(fp).exists():
            print(f"[batch] 跳过 {video_name}: {label} 不存在 ({fp})")
            return False

    # 加载 H_coarse
    H_coarse = np.load(str(H_coarse_path_str))
    print(f"[batch] 加载 H_coarse from {H_coarse_path_str}")

    # 从 crop_params.npz 读取裁剪参数
    crop_params = np.load(str(crop_params_path_str))
    crop_dx = float(crop_params['crop_offset'][0])
    crop_dy = float(crop_params['crop_offset'][1])
    crop_scale = float(crop_params['crop_scale'])
    print(f"[batch] 裁剪参数: dx={crop_dx}, dy={crop_dy}, scale={crop_scale}")

    # 加载正射图区块（RAM 预加载）
    ortho_crop_dir = str(Path(ortho_crop_path).parent)
    _ortho_cache = {}
    try:
        _ortho_cache = preload_frames_raw(ortho_crop_dir)
        print(f"[batch] 预加载 {len(_ortho_cache)} 文件到 RAM ({ortho_crop_dir})")
    except Exception as e:
        print(f"[batch] 正射图预加载失败，回退到直接读取: {e}")
    ortho_crop_img = decode_frame(_ortho_cache, ortho_crop_path)
    if ortho_crop_img is None:
        ortho_crop_img = cv2.imread(ortho_crop_path)
    if ortho_crop_img is None:
        print(f"[batch] 跳过 {video_name}: 无法读取正射图区块 {ortho_crop_path}")
        return False

    # 构建配置
    if args.coarse_rotation_deg is not None:
        coarse_rot = args.coarse_rotation_deg
    else:
        coarse_rot = float(level2_cfg.get('coarse_rotation_deg',
                           level1_cfg.get('coarse_rotation_deg', 0.0)))

    cli_config = {
        'max_dim': args.max_dim,
        'appearance_mode': args.appearance_mode,
        'loftr_confidence_threshold': args.loftr_conf_thresh,
        'magsac_reproj_threshold': args.ransac_thresh,
        'video_altitude': args.video_altitude,
        'ortho_gsd': args.ortho_gsd,
        'device': args.device,
        'coarse_rotation_deg': coarse_rot,
        'coarse_offset_x': args.coarse_offset_x,
        'coarse_offset_y': args.coarse_offset_y,
    }

    # 从 YAML 配置传入 auto_translation 子配置
    if 'auto_translation' in level2_cfg:
        cli_config['auto_translation'] = level2_cfg['auto_translation']

    # 从 YAML 配置传入 rotation_refine 子配置
    if 'rotation_refine' in level2_cfg:
        cli_config['rotation_refine'] = level2_cfg['rotation_refine']

    # 结构/几何一致性评价配置
    if 'struct_eval' in level2_cfg:
        cli_config['struct_eval'] = level2_cfg['struct_eval']

    # 非线性校正配置
    if 'nonlinear_correction' in level2_cfg:
        nc_cfg = dict(level2_cfg['nonlinear_correction'])
        # CLI 标志覆盖 YAML
        if args.nonlinear_correction:
            nc_cfg['enabled'] = True
        if args.refine_distortion:
            nc_cfg['refine_distortion'] = True
        cli_config['nonlinear_correction'] = nc_cfg
    elif args.nonlinear_correction:
        cli_config['nonlinear_correction'] = {'enabled': True, 'tps_regularization': 0.0,
                                               'field_step': 4, 'refine_distortion': args.refine_distortion}

    # 传递 photo_calibration 供路线 A 使用
    # photo_calibration 在 YAML 的 video: 节下
    photo_calib = level1_cfg.get('photo_calibration', None)
    if photo_calib is not None:
        # 转换 list → numpy
        if 'dist_coeffs' in photo_calib and not isinstance(photo_calib['dist_coeffs'], np.ndarray):
            photo_calib['dist_coeffs'] = np.array(photo_calib['dist_coeffs'])
        cli_config['photo_calibration'] = photo_calib

    video_debug_dir = Path(output_path_str).parent / 'debug'

    result = run_level2_gps(
        ref_frame_path=ref_frame,
        ortho_crop=ortho_crop_img,
        H_coarse=H_coarse,
        crop_offset=(crop_dx, crop_dy),
        crop_scale=crop_scale,
        video_resolution=(args.video_width, args.video_height),
        config=cli_config,
        debug_dir=video_debug_dir,
    )

    if result['H_ref_to_ortho_full'] is not None:
        output_path = Path(output_path_str)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(output_path), result['H_ref_to_ortho_full'])
        print(f"[batch] Homography 已保存至: {output_path}")
        print(f"[batch] H_ref_to_ortho_full:\n{result['H_ref_to_ortho_full']}")
        return True
    else:
        print(f"[batch] {video_name} Homography 估计失败")
        return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Level 2: GPS粗对齐 + LoFTR精调 (H_coarse预warp + MAGSAC++)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 批量处理所有 Level 1 产出
  python phase1_level2_match.py

  # 处理单个视频
  python phase1_level2_match.py --video-name DJI_0026

  # 手动指定路径
  python phase1_level2_match.py \\
      --ref-frame  outputs/vedio/DJI_0026/ref_frame.png \\
      --ortho-crop outputs/vedio/DJI_0026/ortho_crop.png \\
      --H-coarse   outputs/vedio/DJI_0026/H_coarse.npy

前置条件:
  1. 运行 phase1_level1_batch.py 生成:
     - H_coarse.npy      (GPS粗对齐矩阵)
     - ortho_crop.png     (裁剪降采样正射图)
     - crop_params.npz    (裁剪偏移+缩放因子)
  2. 运行 phase0_preprocess.py 提取参考帧 ref_frame.png

流水线:
  Level1: GPS → H_coarse (视频像素→正射图像素)
  Level2: H_coarse预warp → LoFTR精调残差H → H_final
        """,
    )
    # ---- 视频名称 (用于推导默认路径) ----
    parser.add_argument(
        '--video-name', type=str, default=None,
        help='视频名称 (如 DJI_0026); 省略则批量处理 outputs/vedio/ 下所有视频'
    )
    # ---- 输入文件 (手动指定时覆盖自动推导) ----
    parser.add_argument('--ref-frame', type=str, default=None)
    parser.add_argument('--ortho-crop', type=str, default=None)
    parser.add_argument('--H-coarse', type=str, default=None)
    parser.add_argument('--crop-params', type=str, default=None)
    # ---- 视频参数 ----
    parser.add_argument('--video-width', type=int, default=None,
                        help='视频宽度 (默认从 YAML 配置解析)')
    parser.add_argument('--video-height', type=int, default=None,
                        help='视频高度 (默认从 YAML 配置解析)')
    # ---- LoFTR 参数 ----
    parser.add_argument('--max-dim', type=int, default=None,
                        help='LoFTR 输入长边最大分辨率 (默认从 YAML)')
    parser.add_argument('--appearance-mode', type=str, default=None,
                        choices=['gradient', 'clahe', 'both'],
                        help='外观归一化模式 (默认从 YAML)')
    parser.add_argument('--loftr-conf-thresh', type=float, default=None,
                        help='LoFTR 置信度阈值 (默认从 YAML)')
    # ---- MAGSAC 参数 ----
    parser.add_argument('--ransac-thresh', type=float, default=None,
                        help='MAGSAC++ 重投影阈值 (默认从 YAML)')
    # ---- GSD 参数 ----
    parser.add_argument('--video-altitude', type=float, default=None)
    parser.add_argument('--ortho-gsd', type=float, default=None)
    # ---- 粗对齐微调 ----
    parser.add_argument('--coarse-rotation-deg', type=float, default=None)
    parser.add_argument('--coarse-offset-x', type=float, default=None)
    parser.add_argument('--coarse-offset-y', type=float, default=None)
    # ---- 非线性校正 ----
    parser.add_argument('--nonlinear-correction', action='store_true', default=False,
                        help='启用 TPS 非线性校正 (路线 B)')
    parser.add_argument('--refine-distortion', action='store_true', default=False,
                        help='启用畸变系数修正 (路线 A)')
    # ---- 其他 ----
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--workers', type=int, default=1,
                        help='并行处理的视频数量 (默认 1=串行)')

    args = parser.parse_args()

    # 从 YAML 配置读取默认参数（CLI 参数优先）
    yaml_path = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'
    level1_cfg = {}
    level2_cfg = {}
    if yaml_path.exists():
        with open(yaml_path, 'r', encoding='utf-8') as f:
            cfg_yaml = yaml.safe_load(f)
        level2_cfg = cfg_yaml.get('phase1', {}).get('level2', {})
        level1_cfg = cfg_yaml.get('phase1', {}).get('level1', {})
        if args.max_dim is None:
            args.max_dim = int(level2_cfg.get('max_dim', 1200))
        if args.appearance_mode is None:
            args.appearance_mode = level2_cfg.get('appearance_mode', 'clahe')
        if args.loftr_conf_thresh is None:
            args.loftr_conf_thresh = float(level2_cfg.get('loftr_confidence_threshold', 0.2))
        if args.ransac_thresh is None:
            args.ransac_thresh = float(level2_cfg.get('magsac_reproj_threshold', 5.0))
        if args.video_altitude is None:
            args.video_altitude = level1_cfg.get('video_altitude_m', None)
        if args.ortho_gsd is None:
            args.ortho_gsd = level1_cfg.get('ortho_gsd', None)
            if args.ortho_gsd is None:
                args.ortho_gsd = level2_cfg.get('ortho_gsd', None)
        print(f"[main] 从 {yaml_path} 读取配置: "
              f"max_dim={args.max_dim}, mode={args.appearance_mode}, "
              f"loftr_conf={args.loftr_conf_thresh}, "
              f"magsac_thresh={args.ransac_thresh}")

        # 将 photo_calibration 注入 level1_cfg 供路线 A 使用
        _video_cfg = cfg_yaml.get('video', {})
        if 'photo_calibration' in _video_cfg:
            level1_cfg['photo_calibration'] = _video_cfg['photo_calibration']

        # ===== 分辨率解析: 从 YAML video.resolution 读取 =====
        if args.video_width is None or args.video_height is None:
            res_str = _video_cfg.get('resolution', None)
            if res_str is not None:
                _res_map = {
                    '4K': (3840, 2160), '4.0K': (3840, 2160),
                    '5.1K': (5120, 2700), '5K': (5120, 2700),
                }
                _key = res_str.upper().replace(' ', '')
                if _key in _res_map:
                    _w, _h = _res_map[_key]
                else:
                    import re as _re
                    _m = _re.match(r'(\d+)[Xx](\d+)', _key)
                    if _m:
                        _w, _h = int(_m.group(1)), int(_m.group(2))
                    else:
                        _w, _h = 3840, 2160
                if args.video_width is None:
                    args.video_width = _w
                if args.video_height is None:
                    args.video_height = _h
                print(f"[main] 从 YAML 解析分辨率: {res_str} → {_w}x{_h}")
            else:
                # 最终回退
                if args.video_width is None:
                    args.video_width = 3840
                if args.video_height is None:
                    args.video_height = 2160
                print(f"[main] 使用默认分辨率: {args.video_width}x{args.video_height}")
    else:
        print(f"[main] 未找到配置文件 {yaml_path}，使用默认参数")
        if args.video_width is None:
            args.video_width = 3840
        if args.video_height is None:
            args.video_height = 2160
        if args.max_dim is None:
            args.max_dim = 1200
        if args.appearance_mode is None:
            args.appearance_mode = 'clahe'
        if args.loftr_conf_thresh is None:
            args.loftr_conf_thresh = 0.2
        if args.ransac_thresh is None:
            args.ransac_thresh = 5.0

    # ---- 确定要处理的视频列表 ----
    if args.video_name:
        # 单视频模式
        video_names = [args.video_name]
    elif args.ref_frame and args.H_coarse:
        # 手动指定了路径，只处理这一个
        video_names = [None]
    else:
        # 批量模式: 扫描 outputs/vedio/ 下含 H_coarse.npy 的目录
        output_root = Path('outputs/vedio')
        if not output_root.exists():
            print(f"[main] 错误: 输出目录不存在: {output_root}")
            exit(1)
        video_names = sorted([
            d.name for d in output_root.iterdir()
            if d.is_dir() and (d / 'H_coarse.npy').exists()
        ])
        if not video_names:
            print(f"[main] 错误: 在 {output_root} 下未找到含 H_coarse.npy 的视频目录")
            exit(1)
        print(f"[main] 批量模式: 找到 {len(video_names)} 个视频: {video_names}")

    # ---- 逐个处理 ----
    results = {}
    n_workers = max(1, args.workers)

    if n_workers == 1 or len(video_names) <= 1:
        # 串行模式（单视频或 workers=1）
        for idx, vname in enumerate(video_names, 1):
            if vname is not None:
                print(f"\n{'=' * 60}")
                print(f"[batch] ({idx}/{len(video_names)}) 处理: {vname}")
                print(f"{'=' * 60}")
            ok = _process_single_video(vname, args, level1_cfg, level2_cfg)
            results[vname or 'manual'] = ok
    else:
        # 并行模式（ThreadPoolExecutor，CUDA 安全）
        print(f"[batch] 并行模式: {n_workers} workers, {len(video_names)} 个视频")
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            future_to_name = {}
            for vname in video_names:
                future = executor.submit(
                    _process_single_video, vname, args, level1_cfg, level2_cfg)
                future_to_name[future] = vname or 'manual'
            for future in as_completed(future_to_name):
                vname = future_to_name[future]
                try:
                    ok = future.result()
                    results[vname] = ok
                    status = "成功" if ok else "失败"
                    print(f"[batch] {vname}: {status}")
                except Exception as e:
                    results[vname] = False
                    print(f"[batch] {vname}: 异常 {e}")

    # ---- 汇总 ----
    n_ok = sum(1 for v in results.values() if v)
    n_fail = len(results) - n_ok
    print(f"\n{'=' * 60}")
    print(f"[batch] 全部完成: {n_ok}/{len(results)} 成功"
          + (f", {n_fail} 失败" if n_fail else ""))
    print(f"{'=' * 60}")

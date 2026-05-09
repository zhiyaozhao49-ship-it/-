# src/map/step02b_layer_morph.py
"""
分层形态学处理: 解决双实线合并 vs 箭头隔离的冲突

策略:
  1. 按长宽比分离: Lines (aspect ≥ 阈值) vs Blobs (aspect < 阈值)
  2. Lines层: 横向闭运算 → 合并双实线为一堵厚墙
  3. Blobs层: 轻度腐蚀 → 确保箭头与相邻标线断开
  4. 合并两层 → 供Scanline使用的完美Mask
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


# ==================================================================
# Step 1: 按长宽比分离
# ==================================================================

def separate_by_aspect(mask, min_aspect=3.0):
    """
    将二值Mask按连通域长宽比拆分为两层.

    Lines层 (aspect ≥ min_aspect):
      实线、虚线段等细长标线 → 后续做横向闭运算
      
    Blobs层 (aspect < min_aspect):
      地面箭头、导流带斑块等块状物 → 后续做腐蚀隔离

    Parameters
    ----------
    mask       : (H, W) uint8
    min_aspect : float, 分离阈值. 3.0 是车道线与箭头的天然分界

    Returns
    -------
    mask_lines : (H, W) uint8  细长标线层
    mask_blobs : (H, W) uint8  块状物层
    sep_stats  : dict          统计信息
    """
    h, w = mask.shape
    mask_lines = np.zeros((h, w), dtype=np.uint8)
    mask_blobs = np.zeros((h, w), dtype=np.uint8)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    n_lines = 0
    n_blobs = 0
    details = []

    for i in range(1, n_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]

        long_side = max(bw, bh)
        short_side = max(min(bw, bh), 1)
        aspect = long_side / short_side

        comp_mask = labels == i

        if aspect >= min_aspect:
            mask_lines[comp_mask] = 255
            n_lines += 1
            layer = "lines"
        else:
            mask_blobs[comp_mask] = 255
            n_blobs += 1
            layer = "blobs"

        details.append({
            "label": i,
            "area": area,
            "bbox_w": bw,
            "bbox_h": bh,
            "aspect": aspect,
            "layer": layer,
            "cx": float(centroids[i][0]),
            "cy": float(centroids[i][1]),
        })

    print(f"[separate] 分离完成 (阈值 aspect={min_aspect}):")
    print(f"  Lines层: {n_lines} 个组件, "
          f"{(mask_lines > 0).sum():,} px")
    print(f"  Blobs层: {n_blobs} 个组件, "
          f"{(mask_blobs > 0).sum():,} px")

    sep_stats = {
        "n_lines": n_lines,
        "n_blobs": n_blobs,
        "details": details,
    }

    return mask_lines, mask_blobs, sep_stats


# ==================================================================
# Step 2: Lines层 — 横向闭运算 (合并双实线)
# ==================================================================

def merge_double_lines(mask_lines, road_angle_deg,
                       gap_px=25, use_rotated_kernel=True):
    """
    对Lines层施加定向闭运算, 合并双实线为一堵厚墙.

    闭运算 = 膨胀 + 腐蚀:
      膨胀: 每条线沿横向(垂直于道路方向)扩展 → 双实线重叠合并
      腐蚀: 恢复原始线宽 → 但合并区域保持连通

    核方向: 垂直于道路方向 (cross-road)
    核长度 K: 必须 > 双实线间距

    K值逻辑:
      K > max_gap (双实线最大间距, 你说5-15px)
      K < min_lane_width (最窄车道, 约139px @ GSD=2.69cm)
      安全区间: 15 < K < 139
      默认 K=25, 有充分余量

    为什么不会连接虚线段:
      虚线段的间隙是沿道路方向(纵向)的
      核是横向的 → 只桥接横向间隙
      横向核对纵向间隙完全无效 → 虚线保持断开

    Parameters
    ----------
    mask_lines         : (H, W) uint8, Lines层
    road_angle_deg     : float, 道路方向角 (相对x轴, 来自fitLine)
    gap_px             : int,   闭运算核长度
                         必须 > 双实线间距 (建议 20~30)
    use_rotated_kernel : bool,  是否使用旋转核
                         True:  核精确垂直于道路方向 (推荐)
                         False: 简单水平核 (13°偏差几乎无影响)

    Returns
    -------
    merged : (H, W) uint8
    """
    if use_rotated_kernel:
        # 横向 = 垂直于道路方向 = road_angle - 90°
        cross_angle_deg = road_angle_deg - 90.0
        kernel = _make_line_kernel(gap_px, cross_angle_deg)
        angle_info = f"旋转核 (cross-road {cross_angle_deg:.1f}°)"
    else:
        # 简单水平核, 对13°偏转足够用
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gap_px, 1))
        angle_info = f"水平核 (0°)"

    merged = cv2.morphologyEx(mask_lines, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 统计合并效果
    n_before = cv2.connectedComponentsWithStats(mask_lines)[0] - 1
    n_after = cv2.connectedComponentsWithStats(merged)[0] - 1
    n_merged = n_before - n_after

    print(f"[merge] 横向闭运算 ({angle_info}, K={gap_px}):")
    print(f"  连通域: {n_before} → {n_after} (合并了 {n_merged} 对)")

    return merged


def _make_line_kernel(length, angle_deg):
    """
    创建旋转的线形态学核.

    Parameters
    ----------
    length    : int, 核长度 (像素)
    angle_deg : float, 核方向角 (相对x轴, 度)

    Returns
    -------
    kernel : ndarray, uint8, 形态学结构元素
    """
    angle_rad = np.radians(angle_deg)

    # 核画布大小 (确保能容纳旋转后的线)
    abs_cos = abs(np.cos(angle_rad))
    abs_sin = abs(np.sin(angle_rad))
    kw = max(int(length * abs_cos) + 2, 3)
    kh = max(int(length * abs_sin) + 2, 3)

    # 确保奇数 (形态学核要求)
    if kw % 2 == 0:
        kw += 1
    if kh % 2 == 0:
        kh += 1

    kernel = np.zeros((kh, kw), dtype=np.uint8)
    cx, cy = kw // 2, kh // 2

    half = length / 2.0
    dx = int(half * np.cos(angle_rad))
    dy = int(half * np.sin(angle_rad))

    # 画线, thickness=1 保持核的精确性
    cv2.line(kernel, (cx - dx, cy - dy), (cx + dx, cy + dy), 1, thickness=1)

    # 确保核至少有1个像素
    if kernel.sum() == 0:
        kernel[cy, cx] = 1

    return kernel


# ==================================================================
# Step 3: Blobs层 — 腐蚀隔离
# ==================================================================

def isolate_blobs(mask_blobs, erode_px=2):
    """
    对Blobs层做轻度腐蚀, 确保箭头与相邻标线彻底断开.

    为什么需要腐蚀:
      即使已经按aspect分层, 箭头在原始mask中可能和
      相邻虚线的像素有1-2px的接触 (分割边界模糊)
      腐蚀2px就能确保完全隔离

    副作用:
      箭头整体缩小2px, 不影响质心位置和方向检测

    Parameters
    ----------
    mask_blobs : (H, W) uint8
    erode_px   : int, 腐蚀量
                 0: 不腐蚀 (如果箭头已经完全隔离)
                 1: 轻微腐蚀
                 2: 安全值 (推荐)
                 3: 激进腐蚀 (如果还有粘连)

    Returns
    -------
    isolated : (H, W) uint8
    """
    if erode_px <= 0:
        print(f"[isolate] Blobs层: 不做腐蚀")
        return mask_blobs.copy()

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1)
    )
    isolated = cv2.erode(mask_blobs, kernel, iterations=1)

    # 删除腐蚀后消失的极小组件
    n_before = cv2.connectedComponentsWithStats(mask_blobs)[0] - 1
    n_after = cv2.connectedComponentsWithStats(isolated)[0] - 1

    print(f"[isolate] Blobs层腐蚀 (erode_px={erode_px}):")
    print(f"  组件: {n_before} → {n_after}")

    return isolated


# ==================================================================
# 完整流水线
# ==================================================================

def prepare_scanline_mask(mask, road_angle_deg,
                          min_aspect=3.0,
                          double_line_gap_px=25,
                          use_rotated_kernel=True,
                          blob_erode_px=2):
    """
    分层形态学处理 → 生成Scanline专用Mask.

    Parameters
    ----------
    mask               : (H, W) uint8, 优化后的二值Mask (来自 step02_refine)
    road_angle_deg     : float, 道路方向角
    min_aspect         : float, Lines/Blobs 分离阈值
    double_line_gap_px : int,   横向闭运算核长度 (> 双实线间距)
    use_rotated_kernel : bool,  使用旋转核 (推荐True)
    blob_erode_px      : int,   Blobs层腐蚀量

    Returns
    -------
    scanline_mask : (H, W) uint8, Scanline专用Mask
    mask_lines    : (H, W) uint8, Lines层 (合并双实线后)
    mask_blobs    : (H, W) uint8, Blobs层 (腐蚀后)
    sep_stats     : dict
    """
    print("=" * 60)
    print("分层形态学处理")
    print("=" * 60)

    # ── 1. 分离 ──
    print("\n--- Step 1: 按长宽比分离 ---")
    mask_lines_raw, mask_blobs_raw, sep_stats = separate_by_aspect(
        mask, min_aspect
    )

    # ── 2. Lines层: 横向闭运算 ──
    print("\n--- Step 2: Lines层 — 合并双实线 ---")
    mask_lines = merge_double_lines(
        mask_lines_raw, road_angle_deg,
        gap_px=double_line_gap_px,
        use_rotated_kernel=use_rotated_kernel,
    )

    # ── 3. Blobs层: 腐蚀隔离 ──
    print("\n--- Step 3: Blobs层 — 腐蚀隔离 ---")
    mask_blobs = isolate_blobs(mask_blobs_raw, erode_px=blob_erode_px)

    # ── 4. 合并 ──
    print("\n--- Step 4: 合并两层 ---")
    scanline_mask = cv2.bitwise_or(mask_lines, mask_blobs)

    # 防止Lines层闭运算产生的膨胀区域覆盖Blobs
    # (闭运算理论上不增加面积, 但在边界处可能有微小变化)
    # 确保Blobs区域在最终mask中保持正确
    # → bitwise_or 自动处理, 无需额外操作

    total_before = (mask > 0).sum()
    total_after = (scanline_mask > 0).sum()
    n_comps = cv2.connectedComponentsWithStats(scanline_mask)[0] - 1

    print(f"\n{'=' * 60}")
    print(f"分层形态学完成:")
    print(f"  原始白色像素:  {total_before:,}")
    print(f"  处理后白色像素: {total_after:,}")
    print(f"  最终连通域:     {n_comps}")
    print(f"{'=' * 60}")

    return scanline_mask, mask_lines, mask_blobs, sep_stats


# ==================================================================
# 可视化
# ==================================================================

def visualize_layers(mask_original, mask_lines_raw, mask_blobs_raw,
                     mask_lines_merged, mask_blobs_eroded, scanline_mask,
                     output_dir="outputs/map/figures"):
    """
    输出6张独立图片, 展示分层处理的每个阶段.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    h, w = mask_original.shape
    fig_w = 8
    fig_h = fig_w * h / w
    dpi = 150

    images = [
        ("1_original_mask.png",
         mask_original, "gray",
         "Original Mask"),

        ("2_lines_raw.png",
         mask_lines_raw, "gray",
         f"Lines Layer (aspect ≥ threshold)"),

        ("3_blobs_raw.png",
         mask_blobs_raw, "gray",
         f"Blobs Layer (aspect < threshold)"),

        ("4_lines_merged.png",
         mask_lines_merged, "gray",
         "Lines — After Cross-road Closing"),

        ("5_blobs_eroded.png",
         mask_blobs_eroded, "gray",
         "Blobs — After Erosion"),

        ("6_scanline_mask.png",
         scanline_mask, "gray",
         "Final Scanline Mask"),
    ]

    for fname, img, cmap, title in images:
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        n_comp = cv2.connectedComponentsWithStats(img)[0] - 1
        n_px = (img > 0).sum()
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(f"{title}\n({n_comp} components, {n_px:,} px)",
                     fontsize=11, fontweight="bold")
        ax.axis("off")
        plt.tight_layout()
        p = f"{output_dir}/{fname}"
        plt.savefig(p, dpi=dpi, bbox_inches="tight")
        plt.close()

    print(f"[vis] 已保存 {len(images)} 张图到 {output_dir}/")


def visualize_merge_detail(mask_lines_raw, mask_lines_merged,
                           road_angle_deg,
                           output_dir="outputs/map/figures"):
    """
    双实线合并效果的彩色对比图.

    红色  = 合并前有, 合并后无 (不太可能, 闭运算不删像素)
    绿色  = 合并后新增 (双实线之间被填充的区域)
    白色  = 两者共有
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    h, w = mask_lines_raw.shape

    diff = np.zeros((h, w, 3), dtype=np.uint8)
    both = (mask_lines_raw > 0) & (mask_lines_merged > 0)
    removed = (mask_lines_raw > 0) & (mask_lines_merged == 0)
    added = (mask_lines_raw == 0) & (mask_lines_merged > 0)

    diff[both] = [255, 255, 255]
    diff[removed] = [255, 0, 0]
    diff[added] = [0, 255, 0]

    fig_w = 8
    fig_h = fig_w * h / w
    dpi = 150
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.imshow(diff)
    ax.set_title(f"Double-line Merge Detail\n"
                 f"Green = filled gaps ({added.sum():,} px), "
                 f"road_angle={road_angle_deg:.1f}°",
                 fontsize=11, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    p = f"{output_dir}/merge_detail.png"
    plt.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[vis] 合并详情: {p}")


def visualize_zoom_comparison(mask_before, mask_after,
                              row_start, row_end, col_start, col_end,
                              title="Zoom Comparison",
                              output_dir="outputs/map/figures"):
    """
    对指定区域做放大对比, 用于检查双实线是否合并成功.

    用法示例:
      # 放大双实线区域
      visualize_zoom_comparison(
          mask_before, mask_after,
          row_start=3000, row_end=3500,
          col_start=2000, col_end=2400,
          title="Double solid line area"
      )
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    crop_before = mask_before[row_start:row_end, col_start:col_end]
    crop_after = mask_after[row_start:row_end, col_start:col_end]

    ch, cw = crop_before.shape
    fig, axes = plt.subplots(1, 2, figsize=(16, 16 * ch / cw))

    axes[0].imshow(crop_before, cmap="gray", vmin=0, vmax=255,
                   interpolation="nearest")
    axes[0].set_title("Before merge", fontsize=12)

    axes[1].imshow(crop_after, cmap="gray", vmin=0, vmax=255,
                   interpolation="nearest")
    axes[1].set_title("After merge", fontsize=12)

    for ax in axes:
        ax.axis("off")

    plt.suptitle(f"{title}\nrow [{row_start}:{row_end}], "
                 f"col [{col_start}:{col_end}]",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    p = f"{output_dir}/zoom_{title.replace(' ', '_')}.png"
    plt.savefig(p, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[vis] 放大对比: {p}")


# ==================================================================
# 独立运行入口
# ==================================================================

if __name__ == "__main__":
    import json

    # ── 加载 ──
    mask_path = "outputs/map/masks/binary_mask_refined.png"
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    assert mask is not None, f"无法读取: {mask_path}"

    angle_path = "outputs/map/road_angle.json"
    with open(angle_path) as f:
        angle_data = json.load(f)
    road_angle_deg = angle_data["road_angle_deg"]

    print(f"已加载 mask: {mask.shape}")
    print(f"road_angle: {road_angle_deg:.2f}°")

    mask_orig = mask.copy()

    # ══════════════════════════════════════
    # 调参区
    # ══════════════════════════════════════

    # ── 分离阈值 ──
    # 3.0 是车道线与箭头的天然分界
    # 如果有些虚线段跑到Blobs层 → 减小到 2.5
    # 如果有些导流带块跑到Lines层 → 增大到 4.0
    MIN_ASPECT = 3.0

    # ── 双实线合并核大小 ──
    # 必须 > 双实线间距 (你说 5-15px)
    # 必须 < 最窄车道宽度 (~139px)
    # 25 是安全默认值
    # 如果双实线没合并 → 增大到 30, 35
    # 如果不同标线被错误合并 → 减小到 20
    DOUBLE_LINE_GAP = 25

    # ── 旋转核 ──
    # True: 核精确垂直于道路方向 (推荐)
    # False: 简单水平核 (对13°偏转差异极小)
    USE_ROTATED = True

    # ── 箭头腐蚀量 ──
    # 0: 不腐蚀
    # 2: 安全值 (推荐)
    # 3: 如果箭头仍与线粘连
    BLOB_ERODE = 2

    # ══════════════════════════════════════
    # 执行
    # ══════════════════════════════════════

    scanline_mask, mask_lines, mask_blobs, sep_stats = prepare_scanline_mask(
        mask,
        road_angle_deg=road_angle_deg,
        min_aspect=MIN_ASPECT,
        double_line_gap_px=DOUBLE_LINE_GAP,
        use_rotated_kernel=USE_ROTATED,
        blob_erode_px=BLOB_ERODE,
    )

    # ── 保存 ──
    out_dir = Path("outputs/map/masks")
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "scanline_mask.png"), scanline_mask)
    cv2.imwrite(str(out_dir / "mask_lines.png"), mask_lines)
    cv2.imwrite(str(out_dir / "mask_blobs.png"), mask_blobs)
    print(f"\n已保存到 {out_dir}/")

    # ── 分离前的原始Lines/Blobs (用于可视化) ──
    mask_lines_raw, mask_blobs_raw, _ = separate_by_aspect(mask_orig, MIN_ASPECT)

    # ── 可视化 ──
    visualize_layers(
        mask_orig, mask_lines_raw, mask_blobs_raw,
        mask_lines, mask_blobs, scanline_mask,
        output_dir="outputs/map/figures/layer_morph"
    )

    visualize_merge_detail(
        mask_lines_raw, mask_lines, road_angle_deg,
        output_dir="outputs/map/figures/layer_morph"
    )

    print("\n完成! 查看 outputs/map/figures/layer_morph/")
    print("如果双实线没合并 → 增大 DOUBLE_LINE_GAP")
    print("如果箭头被线吞了 → 检查分离是否正确, 增大 BLOB_ERODE")
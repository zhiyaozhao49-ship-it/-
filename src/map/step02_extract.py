# src/map/step02_extract.py
"""
Step 2: HSV 颜色阈值提取标线 + 形态学清理

这是整个新方案的核心。
彩色指数图中：
  - 标线 (高反射率) → 橙红色  → HSV: H∈[0,20]∪[160,180], 高S, 高V
  - 路面 (低反射率) → 黄绿色  → HSV: H∈[25,90]
  - 幽灵车辆        → 浅黄色  → 低饱和度, 被S门槛过滤
"""

import cv2
import numpy as np
from pathlib import Path


def extract_markings(bgr, alpha, cfg_thresh, cfg_morph):
    """
    从彩色指数图中提取所有白色交通标线.

    Parameters
    ----------
    bgr        : (H, W, 3) uint8  指数图 BGR
    alpha      : (H, W) uint8     有效区域
    cfg_thresh : dict              阈值参数 (来自 project.yaml → threshold.marking)
    cfg_morph  : dict              形态学参数

    Returns
    -------
    mask : (H, W) uint8   二值mask (255=标线, 0=背景)
    """
    h, w = bgr.shape[:2]
    valid = alpha > 0

    # ═══════════════════════════════════════════
    # 1. BGR → HSV
    # ═══════════════════════════════════════════
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # ═══════════════════════════════════════════
    # 2. 颜色阈值分割
    #
    # 橙红色在HSV色相环中有两个区间:
    #   区间1: H ∈ [0, ~20]     (红→橙)
    #   区间2: H ∈ [~160, 180]  (紫红→红, 色相环绕)
    #
    # 同时要求:
    #   S > s_low   (过滤灰白色/浅黄色幽灵车辆)
    #   V > v_low   (过滤暗区)
    # ═══════════════════════════════════════════

    # 区间1: 红-橙
    lower1 = np.array([cfg_thresh["h_low_1"],
                       cfg_thresh["s_low"],
                       cfg_thresh["v_low"]])
    upper1 = np.array([cfg_thresh["h_high_1"],
                       cfg_thresh["s_high"],
                       cfg_thresh["v_high"]])
    mask1 = cv2.inRange(hsv, lower1, upper1)

    # 区间2: 色相环绕 (深红)
    lower2 = np.array([cfg_thresh["h_low_2"],
                       cfg_thresh["s_low"],
                       cfg_thresh["v_low"]])
    upper2 = np.array([cfg_thresh["h_high_2"],
                       cfg_thresh["s_high"],
                       cfg_thresh["v_high"]])
    mask2 = cv2.inRange(hsv, lower2, upper2)

    # 合并两个区间
    mask = cv2.bitwise_or(mask1, mask2)

    # 仅保留有效区域
    mask[~valid] = 0

    # ═══════════════════════════════════════════
    # 3. 形态学清理
    # ═══════════════════════════════════════════

    # 3a. 开运算: 去除小噪点 (幽灵车辆残留/孤立像素)
    k_open = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (cfg_morph["noise_remove_kernel"], cfg_morph["noise_remove_kernel"])
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, k_open,
        iterations=cfg_morph["noise_remove_iter"]
    )

    # 3b. 闭运算: 填充标线内部小孔洞/微小断裂
    k_close = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (cfg_morph["gap_fill_kernel"], cfg_morph["gap_fill_kernel"])
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, k_close,
        iterations=cfg_morph["gap_fill_iter"]
    )

    # 3c. 面积过滤: 删除面积过小的连通域
    min_area = cfg_morph["min_area_px"]
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[labels == i] = 0

    # ═══════════════════════════════════════════
    # 4. 统计
    # ═══════════════════════════════════════════
    total_valid = valid.sum()
    marking_px = (mask > 0).sum()
    print(f"[extract] 标线像素: {marking_px:,} / {total_valid:,}  "
          f"({marking_px/total_valid*100:.2f}%)")

    return mask


def visualize_extraction(bgr, mask, output_path):
    """
    可视化阈值提取结果: 原图 / mask / 叠加.
    用于调参时快速检查.
    """
    import matplotlib.pyplot as plt

    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # 缩小显示 (原图太大)
    scale = max(1, h // 2000)
    rgb_s = cv2.resize(rgb, (w // scale, h // scale))
    mask_s = cv2.resize(mask, (w // scale, h // scale),
                        interpolation=cv2.INTER_NEAREST)

    # 叠加: mask区域用红色高亮
    overlay = rgb_s.copy()
    overlay[mask_s > 0] = [255, 0, 0]
    blended = cv2.addWeighted(rgb_s, 0.6, overlay, 0.4, 0)

    fig, axes = plt.subplots(1, 3, figsize=(24, h // scale // 30 + 2))
    axes[0].imshow(rgb_s)
    axes[0].set_title("Color Index Map")
    axes[1].imshow(mask_s, cmap="gray")
    axes[1].set_title("Extracted Mask")
    axes[2].imshow(blended)
    axes[2].set_title("Overlay")
    for ax in axes:
        ax.axis("off")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[extract] 可视化已保存: {output_path}")


def tune_threshold_interactive(bgr, alpha):
    """
    交互式阈值调节工具 (可选, 在notebook中使用).
    用滑动条实时预览HSV阈值效果.
    """
    # 缩小到可显示的尺寸
    scale = max(1, bgr.shape[0] // 800)
    bgr_s = cv2.resize(bgr, None, fx=1/scale, fy=1/scale)
    alpha_s = cv2.resize(alpha, None, fx=1/scale, fy=1/scale)

    cv2.namedWindow("Threshold Tuning", cv2.WINDOW_NORMAL)
    cv2.createTrackbar("H_low",  "Threshold Tuning", 0, 30, lambda x: None)
    cv2.createTrackbar("H_high", "Threshold Tuning", 20, 30, lambda x: None)
    cv2.createTrackbar("S_low",  "Threshold Tuning", 100, 255, lambda x: None)
    cv2.createTrackbar("V_low",  "Threshold Tuning", 120, 255, lambda x: None)

    hsv_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2HSV)

    print("[tune] 按 ESC 退出, 实时调节HSV阈值")
    while True:
        hl = cv2.getTrackbarPos("H_low", "Threshold Tuning")
        hh = cv2.getTrackbarPos("H_high", "Threshold Tuning")
        sl = cv2.getTrackbarPos("S_low", "Threshold Tuning")
        vl = cv2.getTrackbarPos("V_low", "Threshold Tuning")

        lower = np.array([hl, sl, vl])
        upper = np.array([hh, 255, 255])
        m1 = cv2.inRange(hsv_s, lower, upper)
        lower2 = np.array([160, sl, vl])
        upper2 = np.array([180, 255, 255])
        m2 = cv2.inRange(hsv_s, lower2, upper2)
        m = cv2.bitwise_or(m1, m2)
        m[alpha_s == 0] = 0

        display = bgr_s.copy()
        display[m > 0] = [0, 0, 255]

        cv2.imshow("Threshold Tuning", display)
        key = cv2.waitKey(30)
        if key == 27:  # ESC
            break

    cv2.destroyAllWindows()
    print(f"[tune] 最终参数: H=[{hl},{hh}]+[160,180]  S>={sl}  V>={vl}")
    return {"h_low_1": hl, "h_high_1": hh,
            "h_low_2": 160, "h_high_2": 180,
            "s_low": sl, "s_high": 255,
            "v_low": vl, "v_high": 255}
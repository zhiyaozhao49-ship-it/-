# src/map/step03_lane_mask.py
"""
Step 03 车道检测 - Mask 预处理模块

功能：
  1. 桥接虚线间隙（形态学方法）
  2. 轮廓端点连接法桥接相邻方向线之间的区域
  3. 输出预处理后的 mask 供 step03_lane_detect.py 使用

输出目录: outputs/map/lane_detect/
"""

import cv2
import numpy as np
import json
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=128)
def _make_bridge_kernel(length, angle_deg):
    """
    创建沿指定方向的线形态学核，用于桥接虚线间隙。

    Parameters
    ----------
    length    : int, 核长度(像素，奇数)
    angle_deg : float, 核方向角(度，相对 x 轴)

    Returns
    -------
    kernel : ndarray uint8
    """
    length = max(int(length), 3)
    if length % 2 == 0:
        length += 1
    half = length // 2

    angle_rad = np.radians(angle_deg)
    dx = np.cos(angle_rad)
    dy = np.sin(angle_rad)

    size = length
    kernel = np.zeros((size, size), dtype=np.uint8)
    cx, cy = half, half

    x1 = int(round(cx - dx * half))
    y1 = int(round(cy - dy * half))
    x2 = int(round(cx + dx * half))
    y2 = int(round(cy + dy * half))

    cv2.line(kernel, (x1, y1), (x2, y2), 1, thickness=1)

    if kernel.sum() == 0:
        kernel[cy, cx] = 1

    return kernel


def bridge_dashed_lines_in_roi(mask, direction_line, roi_half_px, gsd_m,
                                bridge_kernel_m=None, output_dir=None):
    """
    在带状 ROI 内做定向桥接虚线间隙（ramp 专用，保持原有形态学方式）。

    Parameters
    ----------
    mask              : (H, W) uint8
    direction_line    : dict
    roi_half_px       : int, ROI 半宽（像素）
    gsd_m             : float
    bridge_kernel_m   : float or None, 桥接核长度（米），None=自动多遍
    output_dir        : str/Path or None

    Returns
    -------
    bridged_mask : (H, W) uint8
    roi_mask     : (H, W) uint8
    """
    h, w = mask.shape

    points = direction_line.get("points", None)
    if points is None or len(points) < 2:
        pt1 = direction_line.get("pt1")
        pt2 = direction_line.get("pt2")
        if pt1 and pt2:
            points = [pt1, pt2]
        else:
            return mask.copy(), mask.copy()

    # 带状 ROI
    strip_mask = np.zeros((h, w), dtype=np.uint8)
    pts_arr = np.array(points, dtype=np.int32)
    cv2.polylines(strip_mask, [pts_arr], False, 255, thickness=2 * roi_half_px)
    roi_mask = cv2.bitwise_and(mask, strip_mask)

    # 计算每段的局部角度
    segments = direction_line.get("segments", None)
    if segments is None:
        segments = []
        for i in range(len(points) - 1):
            p1, p2 = points[i], points[i + 1]
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            segments.append({
                "pt1": p1, "pt2": p2,
                "angle_deg": float(np.degrees(np.arctan2(dy, dx))),
                "length_px": float(np.sqrt(dx * dx + dy * dy)),
            })

    if bridge_kernel_m is None:
        kernel_sizes_m = [20.0]
    else:
        kernel_sizes_m = [bridge_kernel_m]

    bridged = roi_mask.copy()

    for pass_idx, km in enumerate(kernel_sizes_m):
        kpx = int(km / gsd_m)
        kpx = max(kpx, 11)
        if kpx % 2 == 0:
            kpx += 1

        pass_result = bridged.copy()
        for seg in segments:
            seg_angle = seg["angle_deg"]
            p1 = np.array(seg["pt1"], dtype=np.float64)
            p2 = np.array(seg["pt2"], dtype=np.float64)

            seg_roi = np.zeros((h, w), dtype=np.uint8)
            seg_pts = np.array([
                [int(p1[0]), int(p1[1])],
                [int(p2[0]), int(p2[1])]
            ], dtype=np.int32)
            cv2.polylines(seg_roi, [seg_pts], False, 255, thickness=2 * roi_half_px)

            seg_mask = cv2.bitwise_and(bridged, seg_roi)
            kernel = _make_bridge_kernel(kpx, seg_angle)
            seg_bridged = cv2.morphologyEx(seg_mask, cv2.MORPH_CLOSE, kernel)
            seg_bridged = cv2.morphologyEx(seg_bridged, cv2.MORPH_CLOSE, kernel)
            pass_result = cv2.bitwise_or(pass_result, seg_bridged)

        bridged = pass_result
        print(f"  Bridge pass {pass_idx+1}: 核={kpx}px ({km:.0f}m)")

    bridged = cv2.dilate(
        bridged,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=2
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path / "scan_roi_mask.png"), roi_mask)
        cv2.imwrite(str(out_path / "scan_bridged_mask.png"), bridged)

    return bridged, roi_mask


def _contour_endpoints_along_direction(contour, direction_vec):
    """
    沿 direction_vec 方向投影轮廓的所有点，返回投影值最小（头）和最大（尾）的端点。

    Parameters
    ----------
    contour       : ndarray shape (N, 1, 2)
    direction_vec : (dx, dy) 单位向量

    Returns
    -------
    head : (x, y) 投影最小的点
    tail : (x, y) 投影最大的点
    proj_min : float
    proj_max : float
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    dx, dy = direction_vec
    projections = pts[:, 0] * dx + pts[:, 1] * dy

    idx_min = np.argmin(projections)
    idx_max = np.argmax(projections)

    head = (int(pts[idx_min, 0]), int(pts[idx_min, 1]))
    tail = (int(pts[idx_max, 0]), int(pts[idx_max, 1]))

    return head, tail, float(projections[idx_min]), float(projections[idx_max])


def _estimate_contour_width(contour):
    """
    估算轮廓的宽度（最小外接矩形的短边）。

    Parameters
    ----------
    contour : ndarray shape (N, 1, 2)

    Returns
    -------
    width : float 短边长度（像素）
    """
    if len(contour) < 5:
        _, _, bw, bh = cv2.boundingRect(contour)
        return float(min(bw, bh))

    rect = cv2.minAreaRect(contour)
    w, h = rect[1]
    return float(min(w, h))


def bridge_between_direction_lines(mask, dl1, dl2, gsd_m, roi_half_m=10.0,
                                    bridge_kernel_m=10.0, output_dir=None):
    """
    在两条相邻方向线之间的区域，用轮廓端点连接法桥接虚线间隙。

    流程:
    1. 构建两条方向线之间的多边形 ROI
    2. 提取 ROI 内白色像素
    3. findContours 找出所有虚线段轮廓
    4. 沿方向线平均方向投影，找每段轮廓的头/尾端点
    5. 按投影值排序轮廓
    6. 所有相邻轮廓无条件用粗线连接（尾->头）
    7. 腐蚀回原始虚线宽度

    Parameters
    ----------
    mask              : (H, W) uint8
    dl1, dl2          : dict 两条相邻的方向线
    gsd_m             : float
    roi_half_m        : float ROI 半宽 (米)
    bridge_kernel_m   : float 未使用（保留接口兼容）
    output_dir        : str/Path or None

    Returns
    -------
    bridged_mask : (H, W) uint8
    roi_mask     : (H, W) uint8
    """
    h, w = mask.shape

    points1 = dl1.get("points", [])
    points2 = dl2.get("points", [])

    if len(points1) < 2 or len(points2) < 2:
        return np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.uint8)

    # ========== 1. 构建多边形 ROI ==========
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    n_points = min(len(points1), len(points2))

    if n_points >= 2:
        polygon_points = []
        for i in range(n_points):
            polygon_points.append(points1[i])
        for i in range(n_points - 1, -1, -1):
            polygon_points.append(points2[i])

        pts_arr = np.array(polygon_points, dtype=np.int32)
        cv2.fillPoly(roi_mask, [pts_arr], 255)

    # ========== 2. 提取 ROI 内白色像素 ==========
    roi_content = cv2.bitwise_and(mask, roi_mask)

    # ========== 3. 计算方向线平均方向 ==========
    def calculate_line_angle(points):
        angles = []
        for i in range(len(points) - 1):
            dx = points[i+1][0] - points[i][0]
            dy = points[i+1][1] - points[i][1]
            angle = np.degrees(np.arctan2(dy, dx))
            angles.append(angle)
        return np.mean(angles) if angles else 0.0

    angle1 = calculate_line_angle(points1[:n_points])
    angle2 = calculate_line_angle(points2[:n_points])
    avg_angle_deg = (angle1 + angle2) / 2.0
    avg_angle_rad = np.radians(avg_angle_deg)

    dir_vec = (np.cos(avg_angle_rad), np.sin(avg_angle_rad))

    print(f"  方向线平均角度: {avg_angle_deg:.1f}°")
    print(f"  方向向量: ({dir_vec[0]:.3f}, {dir_vec[1]:.3f})")

    # ========== 4. findContours 提取虚线段 ==========
    contours, _ = cv2.findContours(roi_content, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  检测到 {len(contours)} 个轮廓")

    if len(contours) < 2:
        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path / "group_roi_mask.png"), roi_mask)
            cv2.imwrite(str(out_path / "group_roi_content.png"), roi_content)
            cv2.imwrite(str(out_path / "group_bridged_mask.png"), roi_content)
        return roi_content.copy(), roi_mask

    # ========== 5. 找每个轮廓的头/尾端点，按投影排序 ==========
    contour_info = []
    for idx, cnt in enumerate(contours):
        head, tail, proj_min, proj_max = _contour_endpoints_along_direction(cnt, dir_vec)
        width = _estimate_contour_width(cnt)
        area = cv2.contourArea(cnt)
        contour_info.append({
            "index": idx,
            "contour": cnt,
            "head": head,
            "tail": tail,
            "proj_min": proj_min,
            "proj_max": proj_max,
            "width": width,
            "area": area,
        })

    contour_info.sort(key=lambda c: c["proj_min"])

    # 统计虚线段宽度的中位数
    widths = [c["width"] for c in contour_info if c["width"] > 0]
    median_width = float(np.median(widths)) if widths else 3.0
    print(f"  虚线段中位宽度: {median_width:.1f}px")

    # 桥接线粗细 = 虚线段宽度的 10 倍
    bridge_thickness = max(int(round(median_width * 10)), 5)
    print(f"  桥接线粗细: {bridge_thickness}px (10x)")

    # ========== 6. 所有相邻轮廓无条件连接 ==========
    bridge_canvas = roi_content.copy()
    bridge_count = 0

    for i in range(len(contour_info) - 1):
        curr = contour_info[i]
        next_ = contour_info[i + 1]

        tail_pt = curr["tail"]
        head_pt = next_["head"]

        dx = head_pt[0] - tail_pt[0]
        dy = head_pt[1] - tail_pt[1]
        dist = np.sqrt(dx * dx + dy * dy)

        cv2.line(bridge_canvas, tail_pt, head_pt, 255, thickness=bridge_thickness)
        bridge_count += 1
        print(f"    连接 轮廓{curr['index']} 尾{tail_pt} -> "
              f"轮廓{next_['index']} 头{head_pt}, 距离={dist:.1f}px")

    print(f"  桥接连接数: {bridge_count}")

    # ========== 7. 腐蚀回原始虚线宽度 ==========
    if bridge_count > 0:
        bridge_half = bridge_thickness / 2.0
        original_half = median_width / 2.0
        erode_radius = int(round(bridge_half - original_half))

        if erode_radius > 0:
            erode_kernel_size = 2 * erode_radius + 1
            erode_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (erode_kernel_size, erode_kernel_size)
            )

            # 只对新增区域做腐蚀：原始像素保持不变
            added_mask = (bridge_canvas > 0) & (roi_content == 0)
            eroded = cv2.erode(bridge_canvas, erode_kernel)

            bridged = roi_content.copy()
            bridged[added_mask & (eroded > 0)] = 255

            print(f"    腐蚀核大小: {erode_kernel_size}px (半径={erode_radius}px)")
        else:
            bridged = bridge_canvas
    else:
        bridged = bridge_canvas

    # 确保结果只在 ROI 内
    bridged = cv2.bitwise_and(bridged, roi_mask)

    # ========== 保存中间结果 ==========
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(out_path / "group_roi_mask.png"), roi_mask)
        cv2.imwrite(str(out_path / "group_roi_content.png"), roi_content)
        cv2.imwrite(str(out_path / "group_bridged_mask.png"), bridged)

        # 端点标注调试图
        debug_img = cv2.cvtColor(roi_content, cv2.COLOR_GRAY2BGR)
        for info in contour_info:
            cv2.circle(debug_img, info["head"], 4, (0, 255, 0), -1)
            cv2.circle(debug_img, info["tail"], 4, (0, 0, 255), -1)
            cx = (info["head"][0] + info["tail"][0]) // 2
            cy = (info["head"][1] + info["tail"][1]) // 2
            cv2.putText(debug_img, str(info["index"]), (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        # 画桥接线（蓝色）
        for i in range(len(contour_info) - 1):
            curr = contour_info[i]
            next_ = contour_info[i + 1]
            tail_pt = curr["tail"]
            head_pt = next_["head"]
            cv2.line(debug_img, tail_pt, head_pt, (255, 100, 0), 2)

        cv2.imwrite(str(out_path / "group_debug_endpoints.png"), debug_img)
        cv2.imwrite(str(out_path / "group_bridge_canvas.png"), bridge_canvas)

        print(f"  [save] 调试端点图: group_debug_endpoints.png")
        print(f"  [save] 加粗桥接图: group_bridge_canvas.png")

    return bridged, roi_mask


def visualize_bridge_result(bgr, roi_mask, bridged_mask, direction_line, output_path):
    """
    可视化桥接效果，生成对比图。
    """
    h, w = bgr.shape[:2]

    canvas_h = h
    canvas_w = w * 3 + 20
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    left = bgr.copy()
    points = direction_line.get("points", [])
    if len(points) >= 2:
        pts_arr = np.array(points, dtype=np.int32)
        cv2.polylines(left, [pts_arr], False, (0, 255, 255), thickness=2)
        cv2.circle(left, tuple(map(int, points[0])), 5, (0, 255, 0), -1)
        cv2.circle(left, tuple(map(int, points[-1])), 5, (0, 0, 255), -1)
        label = direction_line.get("label", "unknown")
        cv2.putText(left, label, (points[0][0] + 10, points[0][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    canvas[:, :w] = left

    mid = bgr.copy()
    mid[roi_mask > 0] = (0, 255, 0)
    canvas[:, w + 10:w * 2 + 10] = mid

    right = bgr.copy()
    added = (bridged_mask > 0) & (roi_mask == 0)
    right[bridged_mask > 0] = (0, 255, 0)
    right[added] = (0, 0, 255)
    canvas[:, w * 2 + 20:] = right

    cv2.putText(canvas, "Original + Direction Line", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(canvas, "ROI Mask (Before)", (w + 20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(canvas, "Bridged Mask (Green + Red=New)", (w * 2 + 30, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    cv2.imwrite(str(output_path), canvas)
    print(f"  [save] 可视化结果: {output_path}")


def test_bridge_single_direction(mask_path, direction_line, output_dir, gsd_m=0.0269,
                                  roi_half_m=8.0, bridge_kernel_m=None, bgr=None):
    """
    测试单条方向线的桥接效果。
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"错误: 无法加载 mask: {mask_path}")
        return

    print(f"\n{'='*60}")
    print(f"方向线: {direction_line.get('label', 'unknown')} (id={direction_line.get('id', '?')})")
    print(f"{'='*60}")

    roi_half_px = int(roi_half_m / gsd_m)

    print(f"\n桥接参数:")
    print(f"  ROI 半宽: {roi_half_m}m = {roi_half_px}px")
    print(f"  GSD: {gsd_m}m/px")

    bridged, roi_mask = bridge_dashed_lines_in_roi(
        mask, direction_line, roi_half_px, gsd_m,
        bridge_kernel_m=bridge_kernel_m, output_dir=output_dir
    )

    roi_pixels = int((roi_mask > 0).sum())
    bridged_pixels = int((bridged > 0).sum())
    added_pixels = bridged_pixels - roi_pixels
    print(f"\n统计:")
    print(f"  ROI 白色像素: {roi_pixels:,}")
    print(f"  桥接后白色像素: {bridged_pixels:,}")
    print(f"  新增像素: {added_pixels:,} ({100*added_pixels/max(roi_pixels,1):.1f}%)")

    if bgr is not None:
        vis_path = Path(output_dir) / f"bridge_vis_{direction_line.get('label', 'unknown')}.png"
        visualize_bridge_result(bgr, roi_mask, bridged, direction_line, vis_path)

    return bridged, roi_mask


def test_bridge_all_directions(mask_path, road_angle_path, output_dir, gsd_m=0.0269):
    """
    测试所有方向线的桥接效果。
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"错误: 无法加载 mask: {mask_path}")
        return

    with open(road_angle_path, 'r', encoding='utf-8') as f:
        road_angle_data = json.load(f)

    direction_lines = road_angle_data.get("direction_lines", [])
    if not direction_lines:
        print(f"错误: 未找到方向线数据")
        return

    print(f"\n{'#'*60}")
    print(f"# 桥接功能测试")
    print(f"{'#'*60}")
    print(f"Mask: {mask_path}")
    print(f"方向线数量: {len(direction_lines)}")
    print(f"输出目录: {output_dir}")

    roi_half_map = {
        "mainline": 18.0,
        "left_branch": 12.0,
        "right_branch": 12.0,
        "ramp": 8.0,
    }

    bridge_kernel_map = {
        "mainline": 10.0,
        "ramp": 6.0,
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sorted_lines = sorted(direction_lines, key=lambda x: x.get("id", 0))

    print(f"\n方向线排序:")
    for dl in sorted_lines:
        print(f"  id={dl.get('id', '?')} label={dl.get('label', '?')}")

    results = {}
    group_idx = 0

    for i in range(len(sorted_lines) - 1):
        dl1 = sorted_lines[i]
        dl2 = sorted_lines[i + 1]

        label1 = dl1.get("label", "unknown")
        label2 = dl2.get("label", "unknown")
        id1 = dl1.get("id", "?")
        id2 = dl2.get("id", "?")

        print(f"\n{'='*60}")
        print(f"编组 {group_idx}: {label1}(id={id1}) <-> {label2}(id={id2})")
        print(f"{'='*60}")

        if "mainline" in [label1, label2]:
            kernel_m = bridge_kernel_map.get("mainline", 10.0)
        elif "ramp" in [label1, label2]:
            kernel_m = bridge_kernel_map.get("ramp", 6.0)
        else:
            print(f"  跳过 (非 mainline/ramp 组)")
            group_idx += 1
            continue

        if (label1 == "right_branch" and label2 == "ramp") or \
           (label1 == "ramp" and label2 == "right_branch"):
            print(f"  跳过 (right_branch 和 ramp 之间不编组)")
            group_idx += 1
            continue

        roi_half_m = max(
            roi_half_map.get(label1, 10.0),
            roi_half_map.get(label2, 10.0)
        )

        print(f"  桥接核: {kernel_m}m")
        print(f"  ROI 半宽: {roi_half_m}m")

        group_dir = out_path / f"group_{group_idx}_{label1}_{label2}"
        group_dir.mkdir(parents=True, exist_ok=True)

        bridged, roi_mask = bridge_between_direction_lines(
            mask, dl1, dl2, gsd_m,
            roi_half_m=roi_half_m,
            bridge_kernel_m=kernel_m,
            output_dir=str(group_dir)
        )

        roi_pixels = int((roi_mask > 0).sum())
        bridged_pixels = int((bridged > 0).sum())
        added_pixels = bridged_pixels - roi_pixels
        print(f"\n统计:")
        print(f"  ROI 白色像素: {roi_pixels:,}")
        print(f"  桥接后白色像素: {bridged_pixels:,}")
        print(f"  新增像素: {added_pixels:,} ({100*added_pixels/max(roi_pixels,1):.1f}%)")

        results[f"group_{group_idx}"] = {
            "bridged": bridged,
            "roi_mask": roi_mask,
            "dl1": dl1,
            "dl2": dl2,
            "label1": label1,
            "label2": label2,
        }

        group_idx += 1

    # 单独处理 ramp (保持原有形态学方式)
    ramp_lines = [dl for dl in sorted_lines if dl.get("label") == "ramp"]
    for ramp_dl in ramp_lines:
        ramp_id = ramp_dl.get("id", "?")
        print(f"\n{'='*60}")
        print(f"单独处理 ramp (id={ramp_id})")
        print(f"{'='*60}")

        kernel_m = bridge_kernel_map.get("ramp", 6.0)
        roi_half_m_val = roi_half_map.get("ramp", 8.0)

        ramp_dir = out_path / f"ramp_{ramp_id}"
        ramp_dir.mkdir(parents=True, exist_ok=True)

        bridged, roi_mask = bridge_dashed_lines_in_roi(
            mask, ramp_dl, int(roi_half_m_val / gsd_m), gsd_m,
            bridge_kernel_m=kernel_m, output_dir=str(ramp_dir)
        )

        results[f"ramp_{ramp_id}"] = {
            "bridged": bridged,
            "roi_mask": roi_mask,
            "direction_line": ramp_dl,
        }

    h, w = mask.shape

    # 生成半透明彩色掩图
    print(f"\n生成半透明彩色掩图...")
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    color_overlay = mask_bgr.copy()

    colors = [
        (0, 255, 0),
        (0, 165, 255),
        (255, 100, 100),
        (255, 0, 255),
    ]

    for idx, (key, data) in enumerate(results.items()):
        bridged = data["bridged"]
        color = colors[idx % len(colors)]

        overlay = np.zeros_like(mask_bgr)
        overlay[bridged > 0] = color
        color_overlay = cv2.addWeighted(color_overlay, 0.6, overlay, 0.4, 0)
        print(f"  叠加 {key}: 颜色={color}")

    color_mask_path = out_path / "color_overlay_mask.png"
    cv2.imwrite(str(color_mask_path), color_overlay)
    print(f"  [save] 半透明彩色掩图: {color_mask_path}")

    # 生成最终黑白 mask 图
    print(f"\n生成最终黑白 mask 图...")
    combined_bridged = np.zeros((h, w), dtype=np.uint8)

    for key, data in results.items():
        bridged = data["bridged"]
        combined_bridged = cv2.bitwise_or(combined_bridged, bridged)
        print(f"  合并 {key}: {int((bridged > 0).sum()):,} 像素")

    final_mask_path = out_path / "combined_bridged_mask.png"
    cv2.imwrite(str(final_mask_path), combined_bridged)
    print(f"  [save] 最终黑白 mask: {final_mask_path}")
    print(f"  总计: {int((combined_bridged > 0).sum()):,} 像素")

    # 将桥接结果合并到原始 mask 上
    print(f"\n合并桥接结果到原始 mask...")
    merged_mask = cv2.bitwise_or(mask, combined_bridged)
    merged_mask_path = out_path / "merged_mask.png"
    cv2.imwrite(str(merged_mask_path), merged_mask)
    print(f"  [save] 合并后的 mask: {merged_mask_path}")
    print(f"  原始 mask 白色像素: {int((mask > 0).sum()):,}")
    print(f"  合并后白色像素: {int((merged_mask > 0).sum()):,}")
    print(f"  新增像素: {int((merged_mask > 0).sum()) - int((mask > 0).sum()):,}")

    print(f"\n{'#'*60}")
    print(f"# 测试完成!")
    print(f"{'#'*60}")

    return results


def bridge_all_directions(mask, direction_lines, gsd_m=0.0269, output_dir=None):
    """
    对所有方向线区域进行桥接处理，返回处理后的 mask。

    这是供外部调用的主要入口函数。

    Parameters
    ----------
    mask              : (H, W) uint8, 原始标线 mask
    direction_lines   : list of dict, 方向线列表
    gsd_m             : float, 地面采样距离（米/像素）
    output_dir        : str/Path or None, 输出目录

    Returns
    -------
    result : dict
        {
            "bridged_mask": (H, W) uint8,  桥接后的完整 mask
            "group_results": dict,         每个编组的桥接结果
            "ramp_results": dict,          每个匝道的桥接结果
        }
    """
    h, w = mask.shape

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

    roi_half_map = {
        "mainline": 18.0,
        "left_branch": 12.0,
        "right_branch": 12.0,
        "ramp": 8.0,
    }

    bridge_kernel_map = {
        "mainline": 10.0,
        "ramp": 6.0,
    }

    sorted_lines = sorted(direction_lines, key=lambda x: x.get("id", 0))

    group_results = {}
    ramp_results = {}
    group_idx = 0

    # ========== 编组处理：相邻方向线之间的区域 ==========
    for i in range(len(sorted_lines) - 1):
        dl1 = sorted_lines[i]
        dl2 = sorted_lines[i + 1]

        label1 = dl1.get("label", "unknown")
        label2 = dl2.get("label", "unknown")
        id1 = dl1.get("id", "?")
        id2 = dl2.get("id", "?")

        # 跳过非 mainline/ramp 组
        if "mainline" not in [label1, label2] and "ramp" not in [label1, label2]:
            group_idx += 1
            continue

        # 跳过 right_branch 和 ramp 之间
        if (label1 == "right_branch" and label2 == "ramp") or \
           (label1 == "ramp" and label2 == "right_branch"):
            group_idx += 1
            continue

        if "mainline" in [label1, label2]:
            kernel_m = bridge_kernel_map.get("mainline", 10.0)
        else:
            kernel_m = bridge_kernel_map.get("ramp", 6.0)

        roi_half_m = max(
            roi_half_map.get(label1, 10.0),
            roi_half_map.get(label2, 10.0)
        )

        group_output_dir = None
        if output_dir is not None:
            group_output_dir = str(out_path / f"group_{group_idx}_{label1}_{label2}")

        bridged, roi_mask = bridge_between_direction_lines(
            mask, dl1, dl2, gsd_m,
            roi_half_m=roi_half_m,
            bridge_kernel_m=kernel_m,
            output_dir=group_output_dir
        )

        group_results[f"group_{group_idx}"] = {
            "bridged": bridged,
            "roi_mask": roi_mask,
            "dl1": dl1,
            "dl2": dl2,
            "label1": label1,
            "label2": label2,
        }

        group_idx += 1

    # ========== 单独处理 ramp（保持原有形态学方式）==========
    ramp_lines = [dl for dl in sorted_lines if dl.get("label") == "ramp"]
    for ramp_dl in ramp_lines:
        ramp_id = ramp_dl.get("id", "?")

        kernel_m = bridge_kernel_map.get("ramp", 6.0)
        roi_half_m_val = roi_half_map.get("ramp", 8.0)

        ramp_output_dir = None
        if output_dir is not None:
            ramp_output_dir = str(out_path / f"ramp_{ramp_id}")

        bridged, roi_mask = bridge_dashed_lines_in_roi(
            mask, ramp_dl, int(roi_half_m_val / gsd_m), gsd_m,
            bridge_kernel_m=kernel_m, output_dir=ramp_output_dir
        )

        ramp_results[f"ramp_{ramp_id}"] = {
            "bridged": bridged,
            "roi_mask": roi_mask,
            "direction_line": ramp_dl,
        }

    # ========== 合并所有桥接结果 ==========
    combined_bridged = mask.copy()  # 从原始 mask 开始

    for key, data in group_results.items():
        combined_bridged = cv2.bitwise_or(combined_bridged, data["bridged"])

    for key, data in ramp_results.items():
        combined_bridged = cv2.bitwise_or(combined_bridged, data["bridged"])

    # 保存最终合并的 mask
    if output_dir is not None:
        final_mask_path = out_path / "mask_lines_bridged.png"
        cv2.imwrite(str(final_mask_path), combined_bridged)
        print(f"[save] 桥接后的 mask: {final_mask_path}")

    return {
        "bridged_mask": combined_bridged,
        "group_results": group_results,
        "ramp_results": ramp_results,
    }


def main():
    """主函数 - 独立运行时使用"""
    project_root = Path(__file__).parent.parent

    mask_path = project_root / "outputs" / "masks" / "mask_lines.png"
    road_angle_path = project_root / "outputs" / "road_angle.json"
    output_dir = project_root / "outputs" / "lane_detect"

    gsd_m = 0.0269

    results = test_bridge_all_directions(
        str(mask_path),
        str(road_angle_path),
        str(output_dir),
        gsd_m=gsd_m
    )

    return results


if __name__ == "__main__":
    main()
# src/map/step03_lane_detect.py
""" Step 03: 车道检测 — 发泡沫填充法 + 轮廓法
流程:
  主线系 (left_branch / mainline / right_branch):
    1. 加载桥接后的 mask (虚线已连成实线，标线形成封闭围栏)
    2. 对每条方向线:
       a. 在方向线头尾画临时封口线 (5m)
       b. 从方向线节点做 flood fill → 车道填充区域
       c. findContours → 车道轮廓
       d. 轮廓点投影到方向线 → 拆分左右边界
    3. 相邻车道共享边界 (取平均)
    4. 标线类型标注
    5. 可视化
"""

import cv2
import numpy as np
import json
from pathlib import Path
from scipy import signal
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


# ════════════════════════════════════════
# 基础辅助函数
# ════════════════════════════════════════

def _polyline_to_dense_samples(points, sample_step=5, extend_px=0):
    """
    将折线按固定步长密集采样，返回采样点列表和每点的切线/横向方向。
    返回值同时包含 list 版本和预缓存的 NumPy 数组版本。
    """
    pts = [np.array(p, dtype=np.float64) for p in points]

    if extend_px > 0 and len(pts) >= 2:
        d0 = pts[1] - pts[0]
        d0n = np.linalg.norm(d0)
        if d0n > 1:
            pts.insert(0, pts[0] - (d0 / d0n) * extend_px)

        de = pts[-1] - pts[-2]
        den = np.linalg.norm(de)
        if den > 1:
            pts.append(pts[-1] + (de / den) * extend_px)

    dense_pts = []
    dense_road = []
    dense_cross = []
    cumul_dist = []
    total_dist = 0.0

    for i in range(len(pts) - 1):
        seg = pts[i + 1] - pts[i]
        seg_len = np.linalg.norm(seg)
        if seg_len < 1:
            continue
        road_dir = seg / seg_len
        cross_dir = np.array([-road_dir[1], road_dir[0]])
        n = max(int(seg_len / sample_step), 1)
        for j in range(n):
            t = j / max(n, 1)
            dense_pts.append(pts[i] + t * seg)
            dense_road.append(road_dir)
            dense_cross.append(cross_dir)
            cumul_dist.append(total_dist + t * seg_len)
        total_dist += seg_len

    dense_pts.append(pts[-1])
    dense_road.append(dense_road[-1] if dense_road else np.array([1.0, 0.0]))
    dense_cross.append(dense_cross[-1] if dense_cross else np.array([0.0, -1.0]))
    cumul_dist.append(total_dist)

    # 3 点滑动平均平滑横向方向
    smoothed = list(dense_cross)
    for i in range(1, len(smoothed) - 1):
        avg = dense_cross[i - 1] + dense_cross[i] + dense_cross[i + 1]
        n = np.linalg.norm(avg)
        if n > 0:
            smoothed[i] = avg / n
    dense_cross = smoothed

    return dense_pts, dense_road, dense_cross, cumul_dist


def _build_dense_cache(dense_pts, dense_road, dense_cross, cumul_dist):
    """
    将 list-of-ndarray 预转为连续 NumPy 2D 数组，供批量投影使用。

    Returns
    -------
    cache : dict with keys
        'pts'   : (N, 2) float64
        'road'  : (N, 2) float64
        'cross' : (N, 2) float64
        'cdist' : (N,)   float64   (已排序，可直接 searchsorted)
    """
    return {
        'pts':   np.array(dense_pts,   dtype=np.float64),
        'road':  np.array(dense_road,  dtype=np.float64),
        'cross': np.array(dense_cross, dtype=np.float64),
        'cdist': np.array(cumul_dist,  dtype=np.float64),
    }


# ────────────────────────────────────────
# 快速索引查找 (二分搜索)
# ────────────────────────────────────────

def _nearest_idx(cdist_arr, target_dist):
    """
    在已排序的 cdist_arr 中找到最接近 target_dist 的索引。O(log N)。
    """
    idx = np.searchsorted(cdist_arr, target_dist)
    idx = int(np.clip(idx, 0, len(cdist_arr) - 1))
    # searchsorted 返回的是"插入位置"，需要比较左右邻居
    if idx > 0:
        if abs(cdist_arr[idx - 1] - target_dist) < abs(cdist_arr[idx] - target_dist):
            idx -= 1
    return idx


def _nearest_idx_batch(cdist_arr, target_dists):
    """
    批量版: 对多个 target_dists 找最近索引。

    Parameters
    ----------
    cdist_arr : (N,) float64, 已排序
    target_dists : (M,) float64

    Returns
    -------
    indices : (M,) int
    """
    idxs = np.searchsorted(cdist_arr, target_dists)
    idxs = np.clip(idxs, 0, len(cdist_arr) - 1)
    # 比较左邻居
    left = np.clip(idxs - 1, 0, len(cdist_arr) - 1)
    use_left = np.abs(cdist_arr[left] - target_dists) < np.abs(cdist_arr[idxs] - target_dists)
    idxs[use_left] = left[use_left]
    return idxs


# ────────────────────────────────────────
# 单点投影 (保留用于少量调用场景)
# ────────────────────────────────────────

def _project_point_to_polyline(point, dense_pts, dense_road, dense_cross, cumul_dist,
                               _cache=None):
    """
    将一个点投影到折线上，返回纵向距离和横向偏移。

    如果提供 _cache (来自 _build_dense_cache)，使用向量化加速；
    否则退化到 Python for 循环。

    Returns
    -------
    d_along : float, 纵向距离 (沿方向线的累积距离)
    d_cross : float, 横向偏移 (正=右侧, 负=左侧)
    """
    if _cache is not None:
        # 向量化单点版
        pt = np.array(point, dtype=np.float64)
        along, cross = _project_points_batch(
            pt.reshape(1, 2), _cache)
        return float(along[0]), float(cross[0])

    # 原始 Python 循环版 (兼容旧调用)
    point = np.array(point, dtype=np.float64)
    best_dist_sq = float('inf')
    best_along = 0.0
    best_cross = 0.0

    for i in range(len(dense_pts) - 1):
        p1 = dense_pts[i]
        p2 = dense_pts[i + 1]
        seg = p2 - p1
        seg2 = np.dot(seg, seg)
        if seg2 < 0.01:
            continue

        t = np.clip(np.dot(point - p1, seg) / seg2, 0.0, 1.0)
        proj = p1 + t * seg
        diff = point - proj
        dist_sq = np.dot(diff, diff)

        if dist_sq < best_dist_sq:
            best_dist_sq = dist_sq
            seg_len = np.sqrt(seg2)
            best_along = cumul_dist[i] + t * seg_len
            cross_dir = dense_cross[i]
            best_cross = np.dot(diff, cross_dir)

    return best_along, best_cross


# ────────────────────────────────────────
# 批量投影 (核心向量化函数)
# ────────────────────────────────────────

def _project_points_batch(query_pts, cache):
    """
    将多个点一次性投影到折线上 (全 NumPy 向量化)。

    Parameters
    ----------
    query_pts : (M, 2) float64, 待投影的点
    cache     : dict from _build_dense_cache

    Returns
    -------
    d_along : (M,) float64, 每个点的纵向累积距离
    d_cross : (M,) float64, 每个点的横向偏移 (正=右, 负=左)
    """
    pts_arr   = cache['pts']    # (N, 2)
    cross_arr = cache['cross']  # (N, 2)
    cdist_arr = cache['cdist']  # (N,)

    N = len(pts_arr)
    if N < 2:
        M = len(query_pts)
        return np.zeros(M), np.zeros(M)

    # 折线段: p1 = pts[:-1], p2 = pts[1:]
    p1 = pts_arr[:-1]         # (N-1, 2)
    p2 = pts_arr[1:]          # (N-1, 2)
    seg = p2 - p1             # (N-1, 2)
    seg2 = np.sum(seg * seg, axis=1)  # (N-1,)

    # 标记退化段 (长度 < 0.1 px)
    valid = seg2 >= 0.01      # (N-1,)
    # 安全除法: 对退化段设 seg2=1 避免除零, 后续会被 mask 掉
    seg2_safe = np.where(valid, seg2, 1.0)

    query_pts = np.asarray(query_pts, dtype=np.float64)  # (M, 2)
    M = len(query_pts)

    # diff_to_p1[m, s, :] = query[m] - p1[s]
    # 使用广播: (M, 1, 2) - (1, N-1, 2) → (M, N-1, 2)
    diff = query_pts[:, None, :] - p1[None, :, :]   # (M, N-1, 2)

    # t 参数: dot(diff, seg) / seg2, clipped to [0, 1]
    dot_val = np.sum(diff * seg[None, :, :], axis=2)  # (M, N-1)
    t = np.clip(dot_val / seg2_safe[None, :], 0.0, 1.0)  # (M, N-1)

    # 投影点: proj = p1 + t * seg
    proj = p1[None, :, :] + t[:, :, None] * seg[None, :, :]  # (M, N-1, 2)

    # 残差
    residual = query_pts[:, None, :] - proj  # (M, N-1, 2)
    dist_sq = np.sum(residual * residual, axis=2)  # (M, N-1)

    # 将退化段的距离设为极大值
    dist_sq[:, ~valid] = 1e18

    # 每个查询点的最佳段索引
    best_seg = np.argmin(dist_sq, axis=1)  # (M,)
    m_idx = np.arange(M)

    # 纵向距离
    seg_len = np.sqrt(seg2_safe)  # (N-1,)
    best_t = t[m_idx, best_seg]   # (M,)
    d_along = cdist_arr[best_seg] + best_t * seg_len[best_seg]  # (M,)

    # 横向偏移
    best_residual = residual[m_idx, best_seg, :]  # (M, 2)
    best_cross_dir = cross_arr[best_seg]          # (M, 2)
    d_cross = np.sum(best_residual * best_cross_dir, axis=1)  # (M,)

    return d_along, d_cross


def _find_nearest_on_polyline(point, polyline_points):
    """
    找到折线上距离 point 最近的点，返回该点及其切线方向。
    """
    pts = [np.array(p, dtype=np.float64) for p in polyline_points]
    best_dist = float('inf')
    best_pt = pts[0]
    best_tangent = np.array([1.0, 0.0])

    for k in range(len(pts) - 1):
        seg = pts[k + 1] - pts[k]
        seg2 = np.dot(seg, seg)
        if seg2 < 1:
            continue
        t = np.clip(np.dot(point - pts[k], seg) / seg2, 0.0, 1.0)
        proj = pts[k] + t * seg
        d = np.linalg.norm(point - proj)
        if d < best_dist:
            best_dist = d
            best_pt = proj
            seg_len = np.sqrt(seg2)
            best_tangent = seg / seg_len

    return best_pt, best_tangent


def _resample_boundary(boundary, n_target):
    """
    将边界点序列重采样到 n_target 个点。
    """
    if len(boundary) == n_target:
        return boundary
    if len(boundary) < 2:
        return boundary

    pts = [np.array(p, dtype=np.float64) for p in boundary]
    cum_dist = [0.0]
    for i in range(1, len(pts)):
        cum_dist.append(cum_dist[-1] + np.linalg.norm(pts[i] - pts[i - 1]))
    total = cum_dist[-1]
    if total < 1e-6:
        return [pts[0].copy() for _ in range(n_target)]

    resampled = []
    cum_arr = np.array(cum_dist)
    for j in range(n_target):
        target_dist = j / max(n_target - 1, 1) * total
        k = np.searchsorted(cum_arr, target_dist, side='right') - 1
        k = max(0, min(k, len(cum_arr) - 2))
        seg_len = cum_arr[k + 1] - cum_arr[k]
        if seg_len < 1e-6:
            t = 0.0
        else:
            t = (target_dist - cum_arr[k]) / seg_len
        pt = pts[k] * (1 - t) + pts[k + 1] * t
        resampled.append(pt)

    return resampled


def _smooth_step(t):
    """Hermite 平滑阶跃: 3t² - 2t³"""
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _json_default(obj):
    """JSON 序列化辅助: 处理 numpy 类型。"""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


# ════════════════════════════════════════
# 发泡沫填充法 — 核心函数
# ════════════════════════════════════════

def _draw_seal_lines(mask, points, seal_length_m, gsd_m, seal_head=True, seal_tail=True):
    """
    在 mask 上画头尾封口线。

    Parameters
    ----------
    mask : (H, W) uint8, 会被直接修改
    points: list of [x, y], 方向线节点
    seal_length_m : float, 封口线总长度 (米)
    gsd_m : float
    seal_head : bool, 是否封起点
    seal_tail : bool, 是否封终点

    Returns
    -------
    seal_info : dict
    """
    seal_half_px = int(seal_length_m / 2.0 / gsd_m)
    pts = [np.array(p, dtype=np.float64) for p in points]

    seal_info = {
        "seal_half_px": seal_half_px,
        "head_sealed": seal_head,
        "tail_sealed": seal_tail,
    }

    if seal_head and len(pts) >= 2:
        d_head = pts[1] - pts[0]
        d_head_len = np.linalg.norm(d_head)
        if d_head_len > 0:
            d_head_unit = d_head / d_head_len
        else:
            d_head_unit = np.array([1.0, 0.0])
        perp_head = np.array([-d_head_unit[1], d_head_unit[0]])
        head_p1 = pts[0] + perp_head * seal_half_px
        head_p2 = pts[0] - perp_head * seal_half_px

        cv2.line(mask,
                 (int(round(head_p1[0])), int(round(head_p1[1]))),
                 (int(round(head_p2[0])), int(round(head_p2[1]))),
                 255, thickness=2)

        seal_info["head_center"] = pts[0].copy()
        seal_info["head_direction"] = d_head_unit.copy()
        print(f"  [seal] 头部封口: ({int(head_p1[0])},{int(head_p1[1])}) → "
              f"({int(head_p2[0])},{int(head_p2[1])})")

    if seal_tail and len(pts) >= 2:
        d_tail = pts[-1] - pts[-2]
        d_tail_len = np.linalg.norm(d_tail)
        if d_tail_len > 0:
            d_tail_unit = d_tail / d_tail_len
        else:
            d_tail_unit = np.array([1.0, 0.0])
        perp_tail = np.array([-d_tail_unit[1], d_tail_unit[0]])

        tail_p1 = pts[-1] + perp_tail * seal_half_px
        tail_p2 = pts[-1] - perp_tail * seal_half_px

        cv2.line(mask,
                 (int(round(tail_p1[0])), int(round(tail_p1[1]))),
                 (int(round(tail_p2[0])), int(round(tail_p2[1]))),
                 255, thickness=2)

        seal_info["tail_center"] = pts[-1].copy()
        seal_info["tail_direction"] = d_tail_unit.copy()
        print(f"  [seal] 尾部封口: ({int(tail_p1[0])},{int(tail_p1[1])}) → "
              f"({int(tail_p2[0])},{int(tail_p2[1])})")

    return seal_info


def _find_seed_point(mask, points):
    """
    在方向线节点中找到第一个落在黑色像素上的点作为种子。
    如果所有节点都在白色上，取相邻节点中点重试。

    Returns
    -------
    seed : (x, y) tuple of int, or None
    """
    h, w = mask.shape

    # 先尝试每个节点
    for p in points:
        px, py = int(round(p[0])), int(round(p[1]))
        if 0 <= px < w and 0 <= py < h:
            if mask[py, px] == 0:
                print(f"  [seed] 使用节点 ({px}, {py})")
                return (px, py)

    # 节点都在白色上，尝试中点
    for i in range(len(points) - 1):
        mid_x = (points[i][0] + points[i + 1][0]) / 2.0
        mid_y = (points[i][1] + points[i + 1][1]) / 2.0
        px, py = int(round(mid_x)), int(round(mid_y))
        if 0 <= px < w and 0 <= py < h:
            if mask[py, px] == 0:
                print(f"  [seed] 使用中点 ({px}, {py})")
                return (px, py)

    # 最后手段: 在每个节点附近 3x3 搜索
    for p in points:
        cx, cy = int(round(p[0])), int(round(p[1]))
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                px, py = cx + dx, cy + dy
                if 0 <= px < w and 0 <= py < h:
                    if mask[py, px] == 0:
                        print(f"  [seed] 使用邻近点 ({px}, {py})")
                        return (px, py)

    print("  [seed] 错误: 找不到有效种子点")
    return None


def flood_fill_lane(bridged_mask, direction_line, gsd_m=0.0269,
                    seal_length_m=5.0, seal_head=True, seal_tail=True,
                    output_dir=None):
    """
    对单条方向线做发泡沫填充，得到车道区域。

    Parameters
    ----------
    bridged_mask : (H, W) uint8, 桥接后的 mask (白色=标线)
    direction_line : dict, 方向线
    gsd_m : float
    seal_length_m : float, 封口线长度 (米)
    seal_head : bool, 是否封起点
    seal_tail : bool, 是否封终点
    output_dir : str/Path or None

    Returns
    -------
    result : dict or None
    """
    label = direction_line.get("label", "unknown")
    points = direction_line.get("points", None)
    if points is None or len(points) < 2:
        pt1 = direction_line.get("pt1")
        pt2 = direction_line.get("pt2")
        if pt1 and pt2:
            points = [pt1, pt2]
        else:
            print(f"[fill] 错误: {label} 方向线无有效点")
            return None

    h, w = bridged_mask.shape
    print(f"\n[fill] 开始 flood fill: {label}")
    print(f"  方向线: {len(points)} 个节点")
    print(f"  封口: 头部={'是' if seal_head else '否'}, "
          f"尾部={'是' if seal_tail else '否'}")

    # 1. 复制 mask 副本
    temp_mask = bridged_mask.copy()

    # 2. 画封口线
    seal_info = _draw_seal_lines(temp_mask, points, seal_length_m, gsd_m,
                                 seal_head=seal_head, seal_tail=seal_tail)

    # 保存 fill 之前的 mask 副本
    pre_fill_mask = temp_mask.copy()

    # 3. 找种子点
    seed = _find_seed_point(temp_mask, points)
    if seed is None:
        return None

    # 4. Flood fill
    fill_value = 128
    cv2.floodFill(temp_mask, None, seed, fill_value)

    # 5. 提取填充区域
    filled_mask = (temp_mask == fill_value)
    filled_pixels = int(filled_mask.sum())
    filled_area_m2 = filled_pixels * gsd_m * gsd_m

    print(f"  [fill] 填充像素: {filled_pixels:,} ({filled_area_m2:.1f} m²)")

    if filled_pixels < 100:
        print(f"  [fill] 警告: 填充区域过小")
        return None

    if filled_area_m2 > 10000:
        print(f"  [fill] 警告: 填充区域过大 ({filled_area_m2:.0f}m²)，可能泄漏")
        return None

    # 6. 提取轮廓
    filled_uint8 = (filled_mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(filled_uint8, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print(f"  [fill] 错误: 未找到轮廓")
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    contour_pts = largest_contour.reshape(-1, 2)
    print(f"  [fill] 轮廓点数: {len(contour_pts)}")

    # 7. 密集采样方向线
    dense_pts, dense_road, dense_cross, cumul_dist = \
        _polyline_to_dense_samples(points, sample_step=5, extend_px=0)
    total_length = cumul_dist[-1] if cumul_dist else 0

    if total_length < 10:
        print(f"  [fill] 错误: 方向线太短 ({total_length:.0f}px)")
        return None

    # 构建缓存
    cache = _build_dense_cache(dense_pts, dense_road, dense_cross, cumul_dist)

    # 8. 拆分左右边界 (使用批量投影)
    seal_margin = int(seal_length_m / 2.0 / gsd_m) + 5

    left_boundary, right_boundary = _split_contour_to_boundaries_v2(
        contour_pts, dense_pts, dense_road, dense_cross, cumul_dist,
        total_length,
        head_margin=seal_margin if seal_head else 0,
        tail_margin=seal_margin if seal_tail else 0,
        _cache=cache,
    )
    print(f"  [fill] 左边界: {len(left_boundary)} 点")
    print(f"  [fill] 右边界: {len(right_boundary)} 点")

    if len(left_boundary) < 3 or len(right_boundary) < 3:
        print(f"  [fill] 警告: 边界点不足")
        return None

    # 9. 计算宽度
    n_common = min(len(left_boundary), len(right_boundary))
    left_rs = _resample_boundary(left_boundary, n_common)
    right_rs = _resample_boundary(right_boundary, n_common)
    widths_px = [np.linalg.norm(left_rs[i] - right_rs[i]) for i in range(n_common)]
    avg_width_px = float(np.mean(widths_px)) if widths_px else 0
    avg_width_m = avg_width_px * gsd_m

    print(f"  [fill] 平均宽度: {avg_width_px:.0f}px = {avg_width_m:.2f}m")

    # 10. 构建多边形
    polygon = (
        [[int(round(p[0])), int(round(p[1]))] for p in left_rs] +
        [[int(round(p[0])), int(round(p[1]))] for p in right_rs[::-1]]
    )

    # 11. 计算边界点的纵向距离 (批量投影)
    centers = np.array([(np.array(left_rs[i]) + np.array(right_rs[i])) / 2.0
                        for i in range(n_common)])
    boundary_dists_arr, _ = _project_points_batch(centers, cache)
    boundary_dists = boundary_dists_arr.tolist()

    # 12. 保存调试图
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        debug_fill = cv2.cvtColor(bridged_mask, cv2.COLOR_GRAY2BGR)
        debug_fill[filled_mask] = [0, 255, 0]
        pts_arr = np.array(points, dtype=np.int32)
        cv2.polylines(debug_fill, [pts_arr], False, (0, 165, 255), 2)
        cv2.circle(debug_fill, seed, 5, (0, 0, 255), -1)

        for i in range(len(left_rs) - 1):
            p1 = (int(left_rs[i][0]), int(left_rs[i][1]))
            p2 = (int(left_rs[i + 1][0]), int(left_rs[i + 1][1]))
            cv2.line(debug_fill, p1, p2, (255, 0, 0), 2)

        for i in range(len(right_rs) - 1):
            p1 = (int(right_rs[i][0]), int(right_rs[i][1]))
            p2 = (int(right_rs[i + 1][0]), int(right_rs[i + 1][1]))
            cv2.line(debug_fill, p1, p2, (0, 0, 255), 2)

        # 画 merge_nodes
        merge_nodes = direction_line.get("merge_nodes", None)
        if merge_nodes:
            node_colors = {"A": (0, 255, 0), "B": (0, 255, 255), "C": (0, 0, 255)}
            for name, color in node_colors.items():
                coords = merge_nodes.get(name, {}).get("coords")
                if coords:
                    p = (int(coords[0]), int(coords[1]))
                    cv2.circle(debug_fill, p, 8, color, -1)
                    cv2.putText(debug_fill, name, (p[0] + 10, p[1] - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imwrite(str(out_path / f"fill_{label}.png"), debug_fill)
        print(f"  [save] {out_path / f'fill_{label}.png'}")

    return {
        "filled_mask": filled_mask,
        "contour": largest_contour,
        "left_boundary": left_rs,
        "right_boundary": right_rs,
        "polygon": polygon,
        "width_px_avg": avg_width_px,
        "width_m_avg": round(avg_width_m, 2),
        "widths_px": widths_px,
        "boundary_dists": boundary_dists,
        "total_length": total_length,
        "seal_info": seal_info,
        "dense_pts": dense_pts,
        "dense_road": dense_road,
        "dense_cross": dense_cross,
        "cumul_dist": cumul_dist,
        "pre_fill_mask": pre_fill_mask,
    }


def _split_contour_to_boundaries_v2(contour_pts, dense_pts, dense_road,
                                    dense_cross, cumul_dist, total_length,
                                    head_margin=0, tail_margin=0,
                                    _cache=None):
    """
    将车道轮廓拆分为左右边界 (v2: 支持不对称的头尾边距, 支持批量投影)。
    """
    # 构建缓存 (如果未提供)
    if _cache is None:
        _cache = _build_dense_cache(dense_pts, dense_road, dense_cross, cumul_dist)

    # 批量投影所有轮廓点
    query = np.array(contour_pts, dtype=np.float64)
    d_along_arr, d_cross_arr = _project_points_batch(query, _cache)

    # 构建 mask
    keep = np.ones(len(query), dtype=bool)
    if head_margin > 0:
        keep &= (d_along_arr >= head_margin)
    if tail_margin > 0:
        keep &= (d_along_arr <= total_length - tail_margin)

    is_left = d_cross_arr < 0

    left_mask = keep & is_left
    right_mask = keep & ~is_left

    # 提取并排序
    left_along = d_along_arr[left_mask]
    left_pts_filtered = query[left_mask]
    left_order = np.argsort(left_along)
    left_boundary = [left_pts_filtered[i].copy() for i in left_order]

    right_along = d_along_arr[right_mask]
    right_pts_filtered = query[right_mask]
    right_order = np.argsort(right_along)
    right_boundary = [right_pts_filtered[i].copy() for i in right_order]

    return left_boundary, right_boundary


# ════════════════════════════════════════
# 方案三: 画线 + 重 Fill — 匝道分段切分
# ════════════════════════════════════════

def _find_segment_seed(cut_mask, dense_pts, cumul_dist, seed_dist, h, w):
    """
    在方向线上指定纵向距离处寻找有效的种子点 (黑色像素)。
    使用二分搜索定位。
    """
    cdist_arr = np.asarray(cumul_dist, dtype=np.float64)
    pts_arr = np.asarray(dense_pts, dtype=np.float64)
    best_idx = _nearest_idx(cdist_arr, seed_dist)

    # 策略1: 直接取该点
    pt = pts_arr[best_idx]
    px, py = int(round(pt[0])), int(round(pt[1]))
    if 0 <= px < w and 0 <= py < h and cut_mask[py, px] == 0:
        return (px, py)

    # 策略2: 沿方向线前后偏移
    for offset in [-10, -5, 5, 10, -20, 20, -30, 30]:
        idx2 = best_idx + offset
        if 0 <= idx2 < len(pts_arr):
            pt2 = pts_arr[idx2]
            px2, py2 = int(round(pt2[0])), int(round(pt2[1]))
            if 0 <= px2 < w and 0 <= py2 < h and cut_mask[py2, px2] == 0:
                return (px2, py2)

    # 策略3: 在候选点周围 5x5 搜索
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            nx, ny = px + dx, py + dy
            if 0 <= nx < w and 0 <= ny < h and cut_mask[ny, nx] == 0:
                return (nx, ny)

    return None


def _construct_endpoint(cache, target_dist, d_cross_value):
    """
    在方向线上指定纵向距离处，按指定横向偏移构造一个端点。
    使用二分搜索定位。
    """
    best_idx = _nearest_idx(cache['cdist'], target_dist)
    center = cache['pts'][best_idx]
    cross_dir = cache['cross'][best_idx]
    return center + cross_dir * d_cross_value


def split_ramp_by_cut_lines(fill_result, direction_line, merge_nodes,
                            gsd_m=0.0269, output_dir=None):
    """
    方案三: 在 A/B 节点处画切割线，将匝道切分为 3 段，每段独立 flood fill。
    """
    print(f"\n[cut-split] 开始匝道切割分段")

    # ──────────────────────────────────────
    # Step 0: 获取必要数据
    # ──────────────────────────────────────
    pre_fill_mask = fill_result.get("pre_fill_mask")
    if pre_fill_mask is None:
        print("  [cut-split] 错误: fill_result 中无 pre_fill_mask")
        return []

    dense_pts = fill_result["dense_pts"]
    dense_road = fill_result["dense_road"]
    dense_cross = fill_result["dense_cross"]
    cumul_dist = fill_result["cumul_dist"]
    total_length = fill_result["total_length"]
    h, w = pre_fill_mask.shape

    # 构建全局缓存
    global_cache = _build_dense_cache(dense_pts, dense_road, dense_cross, cumul_dist)

    # ──────────────────────────────────────
    # Step 1: 计算 A/B/C 节点在方向线上的投影距离
    # ──────────────────────────────────────
    a_dist, b_dist, c_dist = _get_node_distances(
        dense_pts, cumul_dist, merge_nodes, _cache=global_cache)
    print(f"  [cut-split] 节点距离: A={a_dist}, B={b_dist}, C={c_dist}")
    print(f"  [cut-split] 方向线总长: {total_length:.0f}px")

    if a_dist is None or b_dist is None or c_dist is None:
        print("  [cut-split] 错误: A/B/C 节点距离不完整")
        return []

    if not (a_dist < b_dist < c_dist):
        print(f"  [cut-split] 错误: 节点顺序异常 A={a_dist:.0f} B={b_dist:.0f} C={c_dist:.0f}")
        return []

    # ──────────────────────────────────────
    # Step 2: 在 mask 上画 A/B 处的切割线
    # ──────────────────────────────────────
    cut_half_width_m = 8.0
    cut_half_width_px = int(cut_half_width_m / gsd_m)
    line_thickness = 3

    cut_mask = pre_fill_mask.copy()

    cut_line_info = {}
    for node_name in ["A", "B"]:
        node_coords = merge_nodes.get(node_name, {}).get("coords")
        if node_coords is None:
            print(f"  [cut-split] 错误: {node_name} 节点无坐标")
            return []

        # 投影到方向线 (使用批量投影)
        node_along, _ = _project_points_batch(
            np.array([node_coords], dtype=np.float64), global_cache)
        node_dist = float(node_along[0])

        # 二分搜索最近索引
        best_idx = _nearest_idx(global_cache['cdist'], node_dist)

        center = global_cache['pts'][best_idx]
        cross_dir = global_cache['cross'][best_idx]

        cut_p1 = center + cross_dir * cut_half_width_px
        cut_p2 = center - cross_dir * cut_half_width_px

        cv2.line(cut_mask,
                 (int(round(cut_p1[0])), int(round(cut_p1[1]))),
                 (int(round(cut_p2[0])), int(round(cut_p2[1]))),
                 255, thickness=line_thickness)

        cut_line_info[node_name] = {
            "center": center.copy(),
            "cross_dir": cross_dir.copy(),
            "p1": cut_p1.copy(),
            "p2": cut_p2.copy(),
            "dist": node_dist,
        }

        print(f"  [cut-split] {node_name} 切割线: "
              f"({int(cut_p1[0])},{int(cut_p1[1])}) → "
              f"({int(cut_p2[0])},{int(cut_p2[1])}), "
              f"半宽={cut_half_width_px}px")

    # ──────────────────────────────────────
    # Step 3: 定义三段及其种子点
    # ──────────────────────────────────────
    seal_info = fill_result.get("seal_info", {})
    seal_margin = seal_info.get("seal_half_px", 0) + 5
    start_dist = seal_margin

    segment_defs = [
        {
            "name": "start_to_A",
            "start_node": "start", "end_node": "A",
            "start_dist": start_dist, "end_dist": a_dist,
            "seed_ratio": 0.5,
            "subtype": "ramp",
            "left_boundary_type": "solid", "right_boundary_type": "solid",
            "taper": False,
        },
        {
            "name": "A_to_B",
            "start_node": "A", "end_node": "B",
            "start_dist": a_dist, "end_dist": b_dist,
            "seed_ratio": 0.5,
            "subtype": "acceleration_lane",
            "left_boundary_type": "solid", "right_boundary_type": "solid",
            "taper": False,
        },
        {
            "name": "B_to_C",
            "start_node": "B", "end_node": "C",
            "start_dist": b_dist, "end_dist": c_dist,
            "seed_ratio": 0.3,
            "subtype": "acceleration_lane",
            "left_boundary_type": "dashed", "right_boundary_type": "solid",
            "taper": True,
        },
    ]

    # ──────────────────────────────────────
    # Step 4 & 5: 每段独立 flood fill + 提取轮廓 + 拆分边界
    # ──────────────────────────────────────
    contour_margin = max(line_thickness * 3, 12)

    segments = []
    seg_counter = 0

    if output_dir is not None:
        debug_dir = Path(output_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / "cut_mask_with_lines.png"), cut_mask)
        print(f"  [save] {debug_dir / 'cut_mask_with_lines.png'}")

    for seg_def in segment_defs:
        seg_name = seg_def["name"]
        s_start = seg_def["start_dist"]
        s_end = seg_def["end_dist"]

        print(f"\n  [cut-split] === 处理段: {seg_name} "
              f"(dist: {s_start:.0f} ~ {s_end:.0f}) ===")

        if s_end - s_start < 10:
            print(f"  [cut-split] 警告: 段太短 ({s_end - s_start:.0f}px), 跳过")
            continue

        # Step 4: 找种子点
        seed_dist = s_start + (s_end - s_start) * seg_def["seed_ratio"]
        seed = _find_segment_seed(cut_mask, dense_pts, cumul_dist,
                                  seed_dist, h, w)
        if seed is None:
            print(f"  [cut-split] 错误: {seg_name} 找不到种子点, 跳过")
            continue

        print(f"  [cut-split] 种子点: ({seed[0]}, {seed[1]})")

        # Step 5: flood fill
        seg_mask = cut_mask.copy()
        fill_value = 128
        cv2.floodFill(seg_mask, None, seed, fill_value)

        filled_mask = (seg_mask == fill_value)
        filled_pixels = int(filled_mask.sum())
        filled_area_m2 = filled_pixels * gsd_m * gsd_m

        print(f"  [cut-split] 填充: {filled_pixels:,} 像素 ({filled_area_m2:.1f} m²)")

        if filled_pixels < 50:
            print(f"  [cut-split] 警告: 填充区域过小, 跳过")
            continue

        if filled_area_m2 > 5000:
            print(f"  [cut-split] 警告: 填充区域过大 ({filled_area_m2:.0f}m²), 可能泄漏, 跳过")
            continue

        # 提取轮廓
        filled_uint8 = filled_mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(filled_uint8, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print(f"  [cut-split] 错误: {seg_name} 未找到轮廓, 跳过")
            continue

        largest_contour = max(contours, key=cv2.contourArea)
        contour_pts = largest_contour.reshape(-1, 2)
        print(f"  [cut-split] 轮廓点数: {len(contour_pts)}")

        # Step 6: 用局部 dense_pts 投影，拆分左右边界
        cdist_arr = global_cache['cdist']
        seg_indices = np.where((cdist_arr >= s_start) & (cdist_arr <= s_end))[0]
        if len(seg_indices) < 2:
            print(f"  [cut-split] 错误: {seg_name} 局部采样点不足, 跳过")
            continue

        # 构建局部缓存
        seg_cache = {
            'pts':   global_cache['pts'][seg_indices],
            'road':  global_cache['road'][seg_indices],
            'cross': global_cache['cross'][seg_indices],
            'cdist': global_cache['cdist'][seg_indices],
        }

        # 批量投影轮廓点
        query = np.array(contour_pts, dtype=np.float64)
        d_along_arr, d_cross_arr = _project_points_batch(query, seg_cache)

        # 排除切割线/封口线附近的轮廓点
        keep = ((d_along_arr >= s_start + contour_margin) &
                (d_along_arr <= s_end - contour_margin))

        is_left = d_cross_arr < 0

        left_mask = keep & is_left
        right_mask = keep & ~is_left

        # 提取并排序
        left_along = d_along_arr[left_mask]
        left_pts_filtered = query[left_mask]
        left_order = np.argsort(left_along)

        right_along = d_along_arr[right_mask]
        right_pts_filtered = query[right_mask]
        right_order = np.argsort(right_along)

        if len(left_order) < 2 or len(right_order) < 2:
            print(f"  [cut-split] 警告: {seg_name} 边界点不足 "
                  f"(左={len(left_order)}, 右={len(right_order)}), 跳过")
            continue

        # 手动插入端点
        # 起始端: 用前几个点的横向偏移中位数 (避免过渡点导致端点偏向中心线)
        n_head = min(5, len(left_order), len(right_order))
        first_left_d_cross = float(np.median(d_cross_arr[left_mask][left_order[:n_head]]))
        first_right_d_cross = float(np.median(d_cross_arr[right_mask][right_order[:n_head]]))

        start_left_pt = _construct_endpoint(global_cache, s_start, first_left_d_cross)
        start_right_pt = _construct_endpoint(global_cache, s_start, first_right_d_cross)

        # 末尾端: 用最后几个点的横向偏移中位数 (避免过渡点导致端点偏向中心线)
        n_tail = min(5, len(left_order), len(right_order))
        last_left_d_cross = float(np.median(d_cross_arr[left_mask][left_order[-n_tail:]]))
        last_right_d_cross = float(np.median(d_cross_arr[right_mask][right_order[-n_tail:]]))

        end_left_pt = _construct_endpoint(global_cache, s_end, last_left_d_cross)
        end_right_pt = _construct_endpoint(global_cache, s_end, last_right_d_cross)

        # 组装边界
        left_boundary = ([start_left_pt] +
                         [left_pts_filtered[i].copy() for i in left_order] +
                         [end_left_pt])
        right_boundary = ([start_right_pt] +
                          [right_pts_filtered[i].copy() for i in right_order] +
                          [end_right_pt])

        # 重采样对齐
        n_common = min(len(left_boundary), len(right_boundary))
        if n_common < 3:
            print(f"  [cut-split] 警告: {seg_name} 对齐后点数不足, 跳过")
            continue

        left_rs = _resample_boundary(left_boundary, n_common)
        right_rs = _resample_boundary(right_boundary, n_common)

        # 计算宽度
        left_arr = np.array(left_rs)
        right_arr = np.array(right_rs)
        widths = np.linalg.norm(left_arr - right_arr, axis=1)
        avg_w = float(widths.mean())

        # 构建多边形
        sub_poly = (
            [[int(round(p[0])), int(round(p[1]))] for p in left_rs] +
            [[int(round(p[0])), int(round(p[1]))] for p in right_rs[::-1]]
        )

        seg_counter += 1

        segment = {
            "lanelet_id": f"ramp_seg_{seg_counter}",
            "parent_lane_id": 1,
            "lane_id": 1,
            "subtype": seg_def["subtype"],
            "segment_range": [seg_def["start_node"], seg_def["end_node"]],
            "polygon": sub_poly,
            "width_px_avg": int(avg_w),
            "width_m_avg": round(avg_w * gsd_m, 2),
            "left_boundary_type": seg_def["left_boundary_type"],
            "right_boundary_type": seg_def["right_boundary_type"],
            "left_type": seg_def["left_boundary_type"],
            "right_type": seg_def["right_boundary_type"],
            "left_neighbor": None,
            "right_neighbor": None,
            "taper": seg_def["taper"],
            "left_is_double": False,
            "right_is_double": False,
            "left_boundary_pts": left_rs,
            "right_boundary_pts": right_rs,
            "_boundary_dists_range": (s_start, s_end),
        }

        if seg_def["taper"] and len(widths) >= 2:
            segment["width_m_start"] = round(float(widths[0]) * gsd_m, 2)
            segment["width_m_end"] = round(float(widths[-1]) * gsd_m, 2)

        segments.append(segment)
        print(f"  [cut-split] {seg_def['start_node']}→{seg_def['end_node']}: "
              f"{seg_def['subtype']}, {n_common} pts, "
              f"宽={avg_w:.0f}px={avg_w * gsd_m:.2f}m")

        # 保存调试图
        if output_dir is not None:
            debug_seg = cv2.cvtColor(cut_mask, cv2.COLOR_GRAY2BGR)
            debug_seg[filled_mask] = [0, 255, 0]
            cv2.circle(debug_seg, seed, 5, (0, 0, 255), -1)
            for i in range(len(left_rs) - 1):
                p1 = (int(left_rs[i][0]), int(left_rs[i][1]))
                p2 = (int(left_rs[i + 1][0]), int(left_rs[i + 1][1]))
                cv2.line(debug_seg, p1, p2, (255, 100, 0), 2)
            for i in range(len(right_rs) - 1):
                p1 = (int(right_rs[i][0]), int(right_rs[i][1]))
                p2 = (int(right_rs[i + 1][0]), int(right_rs[i + 1][1]))
                cv2.line(debug_seg, p1, p2, (0, 0, 255), 2)
            cv2.imwrite(str(debug_dir / f"seg_{seg_name}.png"), debug_seg)

    print(f"\n  [cut-split] 完成: {len(segments)} 段")
    return segments


def _update_fill_result_from_segments(fill_result, segments, dense_pts,
                                      dense_road, dense_cross, cumul_dist):
    """
    将分段结果的左右边界拼接后，更新 fill_result。
    """
    if not segments:
        return

    cache = _build_dense_cache(dense_pts, dense_road, dense_cross, cumul_dist)

    all_left = []
    all_right = []
    all_dists = []

    for seg in segments:
        left_rs = seg.get("_left_boundary", [])
        right_rs = seg.get("_right_boundary", [])
        if not left_rs or not right_rs:
            continue

        n = min(len(left_rs), len(right_rs))
        centers = np.array([(np.array(left_rs[i]) + np.array(right_rs[i])) / 2.0
                            for i in range(n)])
        d_along_arr, _ = _project_points_batch(centers, cache)

        for i in range(n):
            all_left.append(np.array(left_rs[i], dtype=np.float64))
            all_right.append(np.array(right_rs[i], dtype=np.float64))
            all_dists.append(float(d_along_arr[i]))

    if not all_left:
        return

    # 按纵向距离排序
    sorted_indices = np.argsort(all_dists)
    all_left = [all_left[i] for i in sorted_indices]
    all_right = [all_right[i] for i in sorted_indices]
    all_dists = [all_dists[i] for i in sorted_indices]

    # 去重
    final_left = [all_left[0]]
    final_right = [all_right[0]]
    final_dists = [all_dists[0]]
    min_gap = 2.0

    for i in range(1, len(all_left)):
        if all_dists[i] - final_dists[-1] >= min_gap:
            final_left.append(all_left[i])
            final_right.append(all_right[i])
            final_dists.append(all_dists[i])

    n_target = min(len(final_left), len(final_right))
    if n_target < 3:
        return

    left_rs = _resample_boundary(final_left, n_target)
    right_rs = _resample_boundary(final_right, n_target)

    # 批量计算 boundary_dists
    centers = np.array([(np.array(left_rs[i]) + np.array(right_rs[i])) / 2.0
                        for i in range(n_target)])
    bd_arr, _ = _project_points_batch(centers, cache)
    boundary_dists = bd_arr.tolist()

    # 重建 polygon
    polygon = (
        [[int(round(p[0])), int(round(p[1]))] for p in left_rs] +
        [[int(round(p[0])), int(round(p[1]))] for p in right_rs[::-1]]
    )

    fill_result["left_boundary"] = left_rs
    fill_result["right_boundary"] = right_rs
    fill_result["boundary_dists"] = boundary_dists
    fill_result["polygon"] = polygon

    left_arr = np.array(left_rs)
    right_arr = np.array(right_rs)
    widths = np.linalg.norm(left_arr - right_arr, axis=1)
    if len(widths) > 0:
        fill_result["width_px_avg"] = float(widths.mean())
        fill_result["width_m_avg"] = round(float(widths.mean()) * 0.0269, 2)
        fill_result["widths_px"] = widths.tolist()

    print(f"  [cut-split] fill_result 已更新: {n_target} 个边界点")


# ════════════════════════════════════════
# 旧版分段函数 (保留作为回退)
# ════════════════════════════════════════

def _split_fill_into_lanelets(fill_result, direction_line, merge_nodes, gsd_m):
    """
    将 flood fill 结果按 A/B/C 节点切分为 Lanelet 子段。
    """
    left_bd = fill_result["left_boundary"]
    right_bd = fill_result["right_boundary"]
    boundary_dists = fill_result["boundary_dists"]
    dense_pts = fill_result["dense_pts"]
    dense_road = fill_result["dense_road"]
    dense_cross = fill_result["dense_cross"]
    cumul_dist = fill_result["cumul_dist"]

    if not boundary_dists or len(left_bd) < 3:
        return []

    n_bd = min(len(left_bd), len(right_bd), len(boundary_dists))

    a_dist, b_dist, c_dist = _get_node_distances(dense_pts, cumul_dist, merge_nodes)
    total_dist = boundary_dists[n_bd - 1] if n_bd > 0 else 0

    print(f"  [split] 节点距离: A={a_dist}, B={b_dist}, C={c_dist}")
    print(f"  [split] 边界范围: {boundary_dists[0]:.0f} ~ {total_dist:.0f}px")

    point_widths = []
    for i in range(n_bd):
        w = np.linalg.norm(np.array(left_bd[i]) - np.array(right_bd[i]))
        point_widths.append(w)

    cut_dists = [boundary_dists[0]]
    if a_dist is not None and boundary_dists[0] < a_dist < total_dist:
        cut_dists.append(a_dist)
    if b_dist is not None and boundary_dists[0] < b_dist < total_dist:
        cut_dists.append(b_dist)
    cut_dists.append(boundary_dists[n_bd - 1])
    cut_dists.sort()

    # 使用二分搜索
    bd_arr = np.array(boundary_dists[:n_bd])

    def _find_nearest_boundary_idx(target_dist):
        return int(_nearest_idx(bd_arr, target_dist))

    cut_indices = [_find_nearest_boundary_idx(d) for d in cut_dists]

    unique_cuts = [cut_indices[0]]
    for ci in cut_indices[1:]:
        if ci > unique_cuts[-1]:
            unique_cuts.append(ci)
    cut_indices = unique_cuts

    def _get_segment_props(seg_start_dist, seg_end_dist):
        if a_dist is not None and seg_end_dist <= a_dist + 1:
            return {
                "start_node": "start", "end_node": "A",
                "subtype": "ramp",
                "left_boundary_type": "solid",
                "right_boundary_type": "solid",
            }
        elif (a_dist is not None and b_dist is not None and
              seg_start_dist >= a_dist - 1 and seg_end_dist <= b_dist + 1):
            return {
                "start_node": "A", "end_node": "B",
                "subtype": "acceleration_lane",
                "left_boundary_type": "solid",
                "right_boundary_type": "solid",
            }
        elif (b_dist is not None and c_dist is not None and
              seg_start_dist >= b_dist - 1):
            return {
                "start_node": "B", "end_node": "C",
                "subtype": "acceleration_lane",
                "left_boundary_type": "dashed",
                "right_boundary_type": "solid",
                "taper": True,
            }
        else:
            return {
                "start_node": "?", "end_node": "?",
                "subtype": "ramp",
                "left_boundary_type": "solid",
                "right_boundary_type": "solid",
            }

    segments = []
    seg_counter = 0

    for k in range(len(cut_indices) - 1):
        idx_start = cut_indices[k]
        idx_end = cut_indices[k + 1]

        if idx_end <= idx_start:
            continue

        seg_left = [np.array(left_bd[i], dtype=np.float64)
                    for i in range(idx_start, idx_end + 1)]
        seg_right = [np.array(right_bd[i], dtype=np.float64)
                     for i in range(idx_start, idx_end + 1)]

        seg_widths = [point_widths[i] for i in range(idx_start, idx_end + 1)]
        avg_w = float(np.mean(seg_widths)) if seg_widths else 0

        sub_poly = (
            [[int(round(p[0])), int(round(p[1]))] for p in seg_left] +
            [[int(round(p[0])), int(round(p[1]))] for p in seg_right[::-1]]
        )

        seg_start_dist = boundary_dists[idx_start]
        seg_end_dist = boundary_dists[idx_end]
        seg_props = _get_segment_props(seg_start_dist, seg_end_dist)

        seg_counter += 1

        segment = {
            "lanelet_id": f"ramp_seg_{seg_counter}",
            "parent_lane_id": 1,
            "lane_id": 1,
            "subtype": seg_props["subtype"],
            "segment_range": [seg_props["start_node"], seg_props["end_node"]],
            "polygon": sub_poly,
            "width_px_avg": int(avg_w),
            "width_m_avg": round(avg_w * gsd_m, 2),
            "left_boundary_type": seg_props["left_boundary_type"],
            "right_boundary_type": seg_props["right_boundary_type"],
            "left_type": seg_props["left_boundary_type"],
            "right_type": seg_props["right_boundary_type"],
            "left_neighbor": None,
            "right_neighbor": None,
            "taper": seg_props.get("taper", False),
            "left_is_double": False,
            "right_is_double": False,
            "left_boundary_pts": sub_left,   
            "right_boundary_pts": sub_right,
        }

        if seg_props.get("taper", False) and len(seg_widths) >= 2:
            segment["width_m_start"] = round(seg_widths[0] * gsd_m, 2)
            segment["width_m_end"] = round(seg_widths[-1] * gsd_m, 2)

        segments.append(segment)
        n_pts = idx_end - idx_start + 1
        print(f"  [split] {seg_props['start_node']}→{seg_props['end_node']}: "
              f"{seg_props['subtype']}, {n_pts} pts, "
              f"宽={avg_w:.0f}px={avg_w * gsd_m:.2f}m")

    return segments


def _measure_lane_width(fill_result, direction_line, gsd_m, n_samples=10):
    """
    在方向线上等距取 n_samples 个点，做垂线量测左右边界间距，取平均作为车道宽度。
    """
    left_bd = fill_result["left_boundary"]
    right_bd = fill_result["right_boundary"]
    dense_pts = fill_result["dense_pts"]
    dense_road = fill_result["dense_road"]
    dense_cross = fill_result["dense_cross"]
    cumul_dist = fill_result["cumul_dist"]
    total_length = fill_result["total_length"]

    if total_length < 10 or len(left_bd) < 3 or len(right_bd) < 3:
        return fill_result.get("width_px_avg", 0), fill_result.get("width_m_avg", 0), []

    cache = _build_dense_cache(dense_pts, dense_road, dense_cross, cumul_dist)
    cdist_arr = cache['cdist']

    left_pts = np.array(left_bd, dtype=np.float64)
    right_pts = np.array(right_bd, dtype=np.float64)

    sample_widths = []

    for k in range(n_samples):
        t = (k + 0.5) / n_samples
        target_dist = t * total_length

        best_idx = _nearest_idx(cdist_arr, target_dist)
        center = cache['pts'][best_idx]
        cross_dir = cache['cross'][best_idx]
        road_dir = cache['road'][best_idx]

        # 沿法线方向找右边界交点
        diff_r = right_pts - center
        proj_along_r = diff_r @ road_dir
        proj_cross_r = diff_r @ cross_dir

        range_limit = total_length / n_samples
        mask_r = (np.abs(proj_along_r) < range_limit) & (proj_cross_r > 0)
        if mask_r.any():
            best_r_idx = np.argmin(np.abs(proj_along_r[mask_r]))
            right_pt = right_pts[mask_r][best_r_idx]
        else:
            right_pt = None

        # 沿法线方向找左边界交点
        diff_l = left_pts - center
        proj_along_l = diff_l @ road_dir
        proj_cross_l = diff_l @ cross_dir

        mask_l = (np.abs(proj_along_l) < range_limit) & (proj_cross_l < 0)
        if mask_l.any():
            best_l_idx = np.argmin(np.abs(proj_along_l[mask_l]))
            left_pt = left_pts[mask_l][best_l_idx]
        else:
            left_pt = None

        if left_pt is not None and right_pt is not None:
            width = np.linalg.norm(right_pt - left_pt)
            sample_widths.append(width)

    if not sample_widths:
        return fill_result.get("width_px_avg", 0), fill_result.get("width_m_avg", 0), []

    avg_width_px = float(np.mean(sample_widths))
    avg_width_m = round(avg_width_px * gsd_m, 2)

    return avg_width_px, avg_width_m, sample_widths


# ════════════════════════════════════════
# 共享边界处理
# ════════════════════════════════════════

def build_shared_boundaries(fill_results, direction_lines, gsd_m=0.0269):
    """
    构建相邻车道的共享边界。
    """
    mainline_labels = {"left_branch", "mainline", "right_branch"}

    mainline_entries = []
    for idx, dl in enumerate(direction_lines):
        label = dl.get("label", "")
        if label in mainline_labels and idx in fill_results:
            mainline_entries.append({
                "direction_index": idx,
                "direction_line": dl,
                "fill_result": fill_results[idx],
                "id": dl.get("id", 0),
                "label": label,
            })

    mainline_entries.sort(key=lambda x: x["id"])

    if len(mainline_entries) < 2:
        print("[shared] 主线系车道不足 2 条, 无需共享边界")
        return [], fill_results

    shared_boundaries = []
    shared_id = 0

    for k in range(len(mainline_entries) - 1):
        entry_a = mainline_entries[k]
        entry_b = mainline_entries[k + 1]

        result_a = entry_a["fill_result"]
        result_b = entry_b["fill_result"]

        right_a = result_a["right_boundary"]
        left_b = result_b["left_boundary"]

        if len(right_a) < 3 or len(left_b) < 3:
            print(f"  [shared] {entry_a['label']} ↔ {entry_b['label']}: "
                  f"边界点不足, 跳过")
            continue

        n_common = min(len(right_a), len(left_b))
        right_a_rs = _resample_boundary(right_a, n_common)
        left_b_rs = _resample_boundary(left_b, n_common)

        shared_pts = []
        for j in range(n_common):
            avg = (np.array(right_a_rs[j]) + np.array(left_b_rs[j])) / 2.0
            shared_pts.append(avg)

        result_a["right_boundary"] = shared_pts
        result_b["left_boundary"] = shared_pts

        left_a = result_a["left_boundary"]
        n_a = min(len(left_a), len(shared_pts))
        left_a_rs = _resample_boundary(left_a, n_a)
        shared_a_rs = _resample_boundary(shared_pts, n_a)
        result_a["polygon"] = (
            [[int(round(p[0])), int(round(p[1]))] for p in left_a_rs] +
            [[int(round(p[0])), int(round(p[1]))] for p in shared_a_rs[::-1]]
        )

        right_b = result_b["right_boundary"]
        n_b = min(len(shared_pts), len(right_b))
        shared_b_rs = _resample_boundary(shared_pts, n_b)
        right_b_rs = _resample_boundary(right_b, n_b)
        result_b["polygon"] = (
            [[int(round(p[0])), int(round(p[1]))] for p in shared_b_rs] +
            [[int(round(p[0])), int(round(p[1]))] for p in right_b_rs[::-1]]
        )

        widths_a = [np.linalg.norm(left_a_rs[i] - shared_a_rs[i]) for i in range(n_a)]
        widths_b = [np.linalg.norm(shared_b_rs[i] - right_b_rs[i]) for i in range(n_b)]

        if widths_a:
            result_a["width_px_avg"] = float(np.mean(widths_a))
            result_a["width_m_avg"] = round(float(np.mean(widths_a)) * gsd_m, 2)
        if widths_b:
            result_b["width_px_avg"] = float(np.mean(widths_b))
            result_b["width_m_avg"] = round(float(np.mean(widths_b)) * gsd_m, 2)

        shared_id += 1
        shared_boundaries.append({
            "shared_id": f"shared_{shared_id}",
            "type": "same_direction",
            "left_label": entry_a["label"],
            "right_label": entry_b["label"],
            "left_direction_index": entry_a["direction_index"],
            "right_direction_index": entry_b["direction_index"],
            "points": [[int(round(p[0])), int(round(p[1]))] for p in shared_pts],
            "n_points": len(shared_pts),
        })
        print(f"  [shared] {entry_a['label']}(id={entry_a['id']}) ↔ "
              f"{entry_b['label']}(id={entry_b['id']}): "
              f"{len(shared_pts)} 点共享边界")

    return shared_boundaries, fill_results


# ════════════════════════════════════════
# 标线类型标注
# ════════════════════════════════════════

def annotate_line_types(fill_results, direction_lines, ramp_result=None, gsd_m=0.0269):
    """
    标注每条车道的左右边界标线类型。
    """
    ramp_dl = None
    merge_nodes = None
    for dl in direction_lines:
        if dl.get("label") == "ramp":
            ramp_dl = dl
            merge_nodes = dl.get("merge_nodes", None)
            break

    mainline_labels = {"left_branch", "mainline", "right_branch"}
    mainline_indices = []
    for idx, dl in enumerate(direction_lines):
        if dl.get("label", "") in mainline_labels:
            mainline_indices.append((idx, dl))
    mainline_indices.sort(key=lambda x: x[1].get("id", 0))

    leftmost_idx = mainline_indices[0][0] if mainline_indices else -1
    rightmost_idx = mainline_indices[-1][0] if mainline_indices else -1

    for idx, dl in enumerate(direction_lines):
        label = dl.get("label", "")
        if label not in mainline_labels:
            continue
        if idx not in fill_results:
            continue

        result = fill_results[idx]
        is_leftmost = (idx == leftmost_idx)
        is_rightmost = (idx == rightmost_idx)

        if label == "right_branch" and ramp_dl is not None and merge_nodes is not None:
            _annotate_right_branch(result, dl, ramp_dl, merge_nodes, gsd_m)
        else:
            if is_leftmost:
                result["left_type"] = "road_border"
            else:
                result["left_type"] = "dashed"

            if is_rightmost:
                result["right_type"] = "road_border"
            else:
                result["right_type"] = "dashed"

        print(f"  [type] {label}: 左={result.get('left_type', '?')}, "
              f"右={result.get('right_type', '?')}")


def _annotate_right_branch(result, rb_dl, ramp_dl, merge_nodes, gsd_m):
    """
    标注 right_branch 的标线类型 (含 A/B/C 段特殊规则)。
    """
    rb_points = rb_dl.get("points", [])
    if len(rb_points) < 2:
        result["left_type"] = "dashed"
        result["right_type"] = "road_border"
        return

    rb_dense_pts, rb_dense_road, rb_dense_cross, rb_cumul_dist = \
        _polyline_to_dense_samples(rb_points, sample_step=5)
    rb_total_length = rb_cumul_dist[-1] if rb_cumul_dist else 0

    rb_cache = _build_dense_cache(rb_dense_pts, rb_dense_road, rb_dense_cross, rb_cumul_dist)

    a_along = None
    b_along = None
    c_along = None

    for node_name in ["A", "B", "C"]:
        node_info = merge_nodes.get(node_name, {})
        coords = node_info.get("coords")
        if coords is not None:
            d_along_arr, _ = _project_points_batch(
                np.array([coords], dtype=np.float64), rb_cache)
            d_along = float(d_along_arr[0])
            if node_name == "A":
                a_along = d_along
            elif node_name == "B":
                b_along = d_along
            elif node_name == "C":
                c_along = d_along

    print(f"  [right_branch] A→C 投影: A={a_along}, B={b_along}, C={c_along}")

    result["left_type"] = "mixed"
    result["right_type"] = "mixed"
    result["left_type_segments"] = []
    result["right_type_segments"] = []

    if a_along is not None and c_along is not None:
        result["left_type_segments"] = [
            {"start": 0, "end": a_along, "type": "dashed"},
            {"start": a_along, "end": c_along, "type": "solid"},
            {"start": c_along, "end": rb_total_length, "type": "dashed"},
        ]
    else:
        result["left_type"] = "dashed"

    if b_along is not None and c_along is not None:
        result["right_type_segments"] = [
            {"start": 0, "end": b_along, "type": "road_border"},
            {"start": b_along, "end": c_along, "type": "dashed"},
            {"start": c_along, "end": rb_total_length, "type": "road_border"},
        ]
    else:
        result["right_type"] = "road_border"


# ════════════════════════════════════════
# 轮廓法匝道检测 (保留原有实现)
# ════════════════════════════════════════

def _make_bridge_kernel(length, angle_deg):
    """创建沿指定方向的线形态学核。"""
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


def _scan_for_boundary(mask, center, direction, max_dist, h, w, min_dist=3):
    """从 center 沿 direction 逐像素扫描，找到第一个白色像素。"""
    for d in range(min_dist, max_dist + 1):
        px = int(round(center[0] + d * direction[0]))
        py = int(round(center[1] + d * direction[1]))
        if not (0 <= px < w and 0 <= py < h):
            return None
        if mask[py, px] > 0:
            return np.array([center[0] + d * direction[0],
                             center[1] + d * direction[1]])
    return None


def _smooth_boundary(boundary_pts, window=5):
    """对边界点序列做滑动平均平滑。"""
    if len(boundary_pts) < window:
        return boundary_pts

    smoothed = []
    half = window // 2
    for i in range(len(boundary_pts)):
        lo = max(0, i - half)
        hi = min(len(boundary_pts), i + half + 1)
        pts_window = boundary_pts[lo:hi]
        avg = np.mean(pts_window, axis=0)
        smoothed.append(avg)
    return smoothed


def _fill_boundary_gaps(boundary_pts, dists, max_gap_ratio=0.3):
    """填补边界中的 None 间隙。"""
    n = len(boundary_pts)
    valid = [p is not None for p in boundary_pts]

    if sum(valid) < 3:
        return [], [], []

    filled = list(boundary_pts)
    for i in range(n):
        if filled[i] is not None:
            continue
        prev_idx = None
        for j in range(i - 1, -1, -1):
            if filled[j] is not None:
                prev_idx = j
                break
        next_idx = None
        for j in range(i + 1, n):
            if boundary_pts[j] is not None:
                next_idx = j
                break

        if prev_idx is not None and next_idx is not None:
            t = (dists[i] - dists[prev_idx]) / max(dists[next_idx] - dists[prev_idx], 1e-6)
            filled[i] = filled[prev_idx] * (1 - t) + boundary_pts[next_idx] * t
        elif prev_idx is not None:
            filled[i] = filled[prev_idx].copy()
        elif next_idx is not None:
            filled[i] = boundary_pts[next_idx].copy()

    out_pts = []
    out_dists = []
    out_valid = []
    for i in range(n):
        if filled[i] is not None:
            out_pts.append(filled[i])
            out_dists.append(dists[i])
            out_valid.append(valid[i])

    return out_pts, out_dists, out_valid


def _get_node_distances(dense_pts, cumul_dist, merge_nodes, _cache=None):
    """计算 A/B/C 节点在折线上的纵向累积距离。使用批量投影加速。"""
    if _cache is None:
        _cache = _build_dense_cache(dense_pts, [], [], cumul_dist)
        # 需要完整缓存才能投影
        _cache = _build_dense_cache(dense_pts,
                                     [np.array([1, 0])] * len(dense_pts),
                                     [np.array([0, 1])] * len(dense_pts),
                                     cumul_dist)

    results = {}
    # 收集所有有效节点坐标
    node_names = []
    node_coords_list = []
    for node_name in ["A", "B", "C"]:
        node_info = merge_nodes.get(node_name, {})
        coords = node_info.get("coords")
        if coords is not None:
            node_names.append(node_name)
            node_coords_list.append(coords)

    if node_coords_list:
        # 批量计算最近 dense_pts 索引
        pts_arr = _cache['pts']
        cdist_arr = _cache['cdist']
        for i, node_name in enumerate(node_names):
            node_pt = np.array(node_coords_list[i], dtype=np.float64)
            dists_to_node = np.linalg.norm(pts_arr - node_pt, axis=1)
            idx = int(np.argmin(dists_to_node))
            results[node_name] = cdist_arr[idx]

    for node_name in ["A", "B", "C"]:
        if node_name not in results:
            results[node_name] = None

    return results.get("A"), results.get("B"), results.get("C")


def detect_ramp_by_contour(mask, direction_line, merge_nodes, gsd_m=0.0269,
                           mainline_direction_line=None,
                           bridge_kernel_m=None,
                           roi_half_width_m=6.0,
                           sample_step=5,
                           output_dir=None):
    """
    用轮廓法检测匝道车道。(保留原有实现)
    """
    h, w = mask.shape
    points = direction_line.get("points", None)
    if points is None or len(points) < 2:
        pt1 = direction_line.get("pt1")
        pt2 = direction_line.get("pt2")
        if pt1 and pt2:
            points = [pt1, pt2]
        else:
            print("[contour] 错误: 方向线无有效点")
            return None

    avg_angle = direction_line.get(
        "avg_angle_deg", direction_line.get("angle_deg", 0))
    roi_half_px = int(roi_half_width_m / gsd_m)

    print(f"[contour] 开始轮廓法匝道检测")
    print(f"  方向线: {len(points)} 点, 角度={avg_angle:.1f}°")
    print(f"  ROI: ±{roi_half_width_m:.0f}m = ±{roi_half_px}px")

    # Step 1: 创建带状 ROI + 多遍定向桥接
    print("[contour] Step 1: 创建 ROI 并桥接虚线")
    strip_mask = np.zeros((h, w), dtype=np.uint8)
    pts_arr = np.array(points, dtype=np.int32)
    cv2.polylines(strip_mask, [pts_arr], False, 255, thickness=2 * roi_half_px)
    roi_mask = cv2.bitwise_and(mask, strip_mask)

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
        kernel_sizes_m = [10.0, 20.0, 35.0, 50.0]
    else:
        kernel_sizes_m = [bridge_kernel_m * 0.5, bridge_kernel_m,
                          bridge_kernel_m * 1.5, bridge_kernel_m * 2.5]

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
            pass_result = cv2.bitwise_or(pass_result, seg_bridged)
        bridged = pass_result
        n_new = int((bridged > 0).sum() - (roi_mask > 0).sum())
        print(f"  Pass {pass_idx + 1}: 核={kpx}px ({km:.1f}m), 新增 {n_new:,} 白色像素")

    bridged = cv2.dilate(
        bridged, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=2
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path / "ramp_roi_mask.png"), roi_mask)
        cv2.imwrite(str(out_path / "ramp_bridged_mask.png"), bridged)

    # Step 2: 密集采样 + 节点定位
    print("[contour] Step 2: 密集采样 + 节点定位")
    dense_pts, dense_road, dense_cross, cumul_dist = \
        _polyline_to_dense_samples(points, sample_step=sample_step, extend_px=0)
    total_length = cumul_dist[-1] if cumul_dist else 0

    if total_length < 10:
        print("[contour] 错误: 方向线太短")
        return None

    a_dist, b_dist, c_dist = _get_node_distances(dense_pts, cumul_dist, merge_nodes)
    print(f"  采样: {len(dense_pts)} 点, 总长={total_length:.0f}px")
    print(f"  节点距离: A={a_dist}, B={b_dist}, C={c_dist}")

    ref_points = None
    if mainline_direction_line is not None:
        ref_points = mainline_direction_line.get("points", None)
        if ref_points is None or len(ref_points) < 2:
            rp1 = mainline_direction_line.get("pt1")
            rp2 = mainline_direction_line.get("pt2")
            if rp1 and rp2:
                ref_points = [rp1, rp2]

    # Step 3: 垂直扫描找边界
    print("[contour] Step 3: 垂直扫描提取边界")
    max_scan = roi_half_px

    raw_left = []
    raw_right = []
    scan_dists = []
    n_hit = 0
    n_miss = 0

    for i in range(len(dense_pts)):
        pt = dense_pts[i]
        cross_dir = dense_cross[i]
        dist = cumul_dist[i]
        effective_max_scan = max_scan

        if b_dist is not None and c_dist is not None and dist > b_dist:
            if dist >= c_dist:
                break
            t = (dist - b_dist) / max(c_dist - b_dist, 1.0)
            alpha = _smooth_step(t)

            if ref_points is not None:
                _, ref_tangent = _find_nearest_on_polyline(pt, ref_points)
                ref_cross = np.array([-ref_tangent[1], ref_tangent[0]])
                blended = (1.0 - alpha) * cross_dir + alpha * ref_cross
                bn = np.linalg.norm(blended)
                if bn > 1e-6:
                    cross_dir = blended / bn

            shrink = (1.0 - alpha) ** 2
            effective_max_scan = max(int(max_scan * shrink), 5)

        left_pt = _scan_for_boundary(bridged, pt, -cross_dir, effective_max_scan, h, w, min_dist=3)
        right_pt = _scan_for_boundary(bridged, pt, cross_dir, effective_max_scan, h, w, min_dist=3)

        raw_left.append(left_pt)
        raw_right.append(right_pt)
        scan_dists.append(dist)

        if left_pt is not None and right_pt is not None:
            n_hit += 1
        else:
            n_miss += 1

    print(f"  扫描完成: {n_hit} 命中, {n_miss} 未命中")

    # Step 4: 边界后处理
    print("[contour] Step 4: 边界后处理")
    left_filled, left_dists, _ = _fill_boundary_gaps(raw_left, scan_dists)
    right_filled, right_dists, _ = _fill_boundary_gaps(raw_right, scan_dists)

    if not left_filled or not right_filled:
        print("[contour] 错误: 边界点不足")
        return None

    common_dists = sorted(set(left_dists) & set(right_dists))
    if len(common_dists) < 3:
        common_dists = left_dists if len(left_dists) <= len(right_dists) else right_dists

    left_map = {d: p for d, p in zip(left_dists, left_filled)}
    right_map = {d: p for d, p in zip(right_dists, right_filled)}

    left_boundary = []
    right_boundary = []
    boundary_dists = []

    for d in common_dists:
        lp = left_map.get(d)
        rp = right_map.get(d)
        if lp is not None and rp is not None:
            left_boundary.append(lp)
            right_boundary.append(rp)
            boundary_dists.append(d)

    if len(left_boundary) < 3:
        print("[contour] 错误: 对齐后边界点不足")
        return None

    c_coords = merge_nodes.get("C", {}).get("coords")
    if c_coords is not None and c_dist is not None:
        c_pt = np.array(c_coords, dtype=np.float64)
        if boundary_dists[-1] < c_dist:
            left_boundary.append(c_pt.copy())
            right_boundary.append(c_pt.copy())
            boundary_dists.append(c_dist)
        else:
            left_boundary[-1] = c_pt.copy()
            right_boundary[-1] = c_pt.copy()

    left_boundary = _smooth_boundary(left_boundary, window=7)
    right_boundary = _smooth_boundary(right_boundary, window=7)

    if c_coords is not None:
        c_pt = np.array(c_coords, dtype=np.float64)
        left_boundary[-1] = c_pt.copy()
        right_boundary[-1] = c_pt.copy()

    widths_px = [np.linalg.norm(l - r) for l, r in zip(left_boundary, right_boundary)]

    # Step 5: Lanelet 分段
    print("[contour] Step 5: Lanelet 分段")
    lane_polygons = _split_boundaries_into_lanelets(
        left_boundary, right_boundary, boundary_dists,
        merge_nodes, direction_line, gsd_m
    )

    full_polygon = (
        [[int(round(p[0])), int(round(p[1]))] for p in left_boundary] +
        [[int(round(p[0])), int(round(p[1]))] for p in right_boundary[::-1]]
    )
    avg_width = np.mean(widths_px) if widths_px else 0

    return {
        "lane_polygons": lane_polygons,
        "full_polygon": {
            "lane_id": 1,
            "polygon": full_polygon,
            "width_px_avg": int(avg_width),
            "width_m_avg": round(avg_width * gsd_m, 2),
        },
        "left_boundary": left_boundary,
        "right_boundary": right_boundary,
        "boundary_dists": boundary_dists,
        "widths_px": widths_px,
        "bridged_mask": bridged,
        "a_dist": a_dist,
        "b_dist": b_dist,
        "c_dist": c_dist,
    }


def _split_boundaries_into_lanelets(left_bd, right_bd, dists,
                                    merge_nodes, direction_line, gsd_m):
    """按 A/B/C 节点将左右边界切分为多个 Lanelet 子段。"""
    points = direction_line.get("points", [])
    dense_pts_tmp, _, _, cumul_tmp = _polyline_to_dense_samples(points, sample_step=5)
    a_d, b_d, c_d = _get_node_distances(dense_pts_tmp, cumul_tmp, merge_nodes)
    total_d = dists[-1] if dists else 0

    seg_defs = []

    if a_d is not None:
        seg_defs.append({
            "start": 0.0, "end": a_d,
            "start_node": "start", "end_node": "A",
            "subtype": "ramp",
            "left_boundary_type": "solid", "right_boundary_type": "solid",
        })

    if a_d is not None and b_d is not None:
        seg_defs.append({
            "start": a_d, "end": b_d,
            "start_node": "A", "end_node": "B",
            "subtype": "acceleration_lane",
            "left_boundary_type": "solid", "right_boundary_type": "solid",
        })

    if b_d is not None and c_d is not None:
        seg_defs.append({
            "start": b_d, "end": c_d,
            "start_node": "B", "end_node": "C",
            "subtype": "acceleration_lane",
            "left_boundary_type": "dashed", "right_boundary_type": "solid",
            "taper": True,
        })

    if not seg_defs:
        seg_defs = [{
            "start": 0.0, "end": total_d,
            "start_node": "start", "end_node": "end",
            "subtype": "ramp",
            "left_boundary_type": "solid", "right_boundary_type": "solid",
        }]

    segments = []
    seg_counter = 0

    for seg_def in seg_defs:
        s_start = seg_def["start"]
        s_end = seg_def["end"]

        indices = [i for i, d in enumerate(dists) if s_start <= d <= s_end]
        if len(indices) < 2:
            continue

        sub_left = [left_bd[i] for i in indices]
        sub_right = [right_bd[i] for i in indices]
        sub_poly = (
            [[int(round(p[0])), int(round(p[1]))] for p in sub_left] +
            [[int(round(p[0])), int(round(p[1]))] for p in sub_right[::-1]]
        )
        widths = [np.linalg.norm(l - r) for l, r in zip(sub_left, sub_right)]
        avg_w = float(np.mean(widths))

        seg_counter += 1

        segment = {
            "lanelet_id": f"ramp_seg_{seg_counter}",
            "parent_lane_id": 1,
            "lane_id": 1,
            "subtype": seg_def["subtype"],
            "segment_range": [seg_def["start_node"], seg_def["end_node"]],
            "polygon": sub_poly,
            "width_px_avg": int(avg_w),
            "width_m_avg": round(avg_w * gsd_m, 2),
            "left_boundary_type": seg_def["left_boundary_type"],
            "right_boundary_type": seg_def["right_boundary_type"],
            "left_type": seg_def["left_boundary_type"],
            "right_type": seg_def["right_boundary_type"],
            "left_neighbor": None,
            "right_neighbor": None,
            "taper": seg_def.get("taper", False),
            "left_is_double": False,
            "right_is_double": False,
        }

        if seg_def.get("taper", False) and len(widths) >= 2:
            segment["width_m_start"] = round(widths[0] * gsd_m, 2)
            segment["width_m_end"] = round(widths[-1] * gsd_m, 2)

        segments.append(segment)

    return segments


# ════════════════════════════════════════
# NMS 去重
# ════════════════════════════════════════

def nms_lane_polygons(all_polygons, direction_lines, mask_shape, iou_threshold=0.25):
    """非极大值抑制 — 剔除不同方向线重复检测的同一车道。"""
    n = len(all_polygons)
    if n <= 1:
        return all_polygons

    h, w = mask_shape
    scale = max(4, max(h, w) // 1500)
    sh, sw = h // scale + 1, w // scale + 1

    rasters = []
    centers = []

    for pi in all_polygons:
        pts = (np.array(pi["polygon"], dtype=np.float64) / scale).astype(np.int32)
        m = np.zeros((sh, sw), dtype=np.uint8)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
        rasters.append(m)
        M = cv2.moments(m)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"] * scale
            cy = M["m01"] / M["m00"] * scale
        else:
            cx = float(np.mean([p[0] for p in pi["polygon"]]))
            cy = float(np.mean([p[1] for p in pi["polygon"]]))
        centers.append((cx, cy))

    remove = set()
    for i in range(n):
        if i in remove:
            continue
        for j in range(i + 1, n):
            if j in remove:
                continue
            if (all_polygons[i].get("direction_index") ==
                    all_polygons[j].get("direction_index")):
                continue

            ci, cj = centers[i], centers[j]
            if np.hypot(ci[0] - cj[0], ci[1] - cj[1]) > 500:
                continue

            inter = int((rasters[i] & rasters[j]).sum())
            union = int((rasters[i] | rasters[j]).sum())
            if union == 0:
                continue
            iou = inter / union

            area_i = int(rasters[i].sum())
            area_j = int(rasters[j].sum())
            ios = inter / max(min(area_i, area_j), 1)

            if iou > iou_threshold or ios > 0.50:
                victim = j if area_i >= area_j else i
                remove.add(victim)
                if victim == i:
                    break

    result = [p for idx, p in enumerate(all_polygons) if idx not in remove]
    removed = n - len(result)
    if removed > 0:
        print(f"[NMS] 完成: {n} → {len(result)} (剔除 {removed})")
    return result


# ════════════════════════════════════════
# 可视化
# ════════════════════════════════════════

def visualize_all_lanes(mask, direction_lines, all_polygons, fill_results,
                        shared_boundaries, output_dir, gsd_m=0.0269):
    """
    综合可视化: 车道多边形 + 方向线 + 共享边界。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    h, w = mask.shape
    bg = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    display = (bg.astype(np.float32) * 0.35).astype(np.uint8)

    PALETTE = {
        "mainline": [(255, 210, 110), (255, 230, 160), (255, 190, 70)],
        "left_branch": [(110, 255, 110), (160, 255, 160), (70, 230, 70)],
        "right_branch": [(110, 160, 255), (160, 190, 255), (70, 130, 255)],
        "ramp": [(255, 110, 255), (255, 160, 255), (230, 70, 230)],
    }
    DEFAULT_PAL = [(200, 200, 200), (180, 180, 180)]

    for poly_info in all_polygons:
        label = poly_info.get("direction_label", "unknown")
        lane_id = poly_info.get("lane_id", 1) - 1
        colors = PALETTE.get(label, DEFAULT_PAL)
        color = colors[lane_id % len(colors)]
        pts = np.array(poly_info["polygon"], dtype=np.int32)
        if len(pts) < 3:
            continue
        overlay = display.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.35, display, 0.65, 0, display)
        cv2.polylines(display, [pts], True, color, 1)

    SHARED_COLOR = (0, 255, 255)
    for sb in shared_boundaries:
        pts = sb["points"]
        if len(pts) < 2:
            continue
        for i in range(len(pts) - 1):
            p1 = (int(pts[i][0]), int(pts[i][1]))
            p2 = (int(pts[i + 1][0]), int(pts[i + 1][1]))
            cv2.line(display, p1, p2, SHARED_COLOR, 3)

    DIR_COLORS = {
        "mainline": (0, 255, 255),
        "left_branch": (0, 255, 0),
        "right_branch": (0, 0, 255),
        "ramp": (255, 0, 255),
    }

    for dl in direction_lines:
        label = dl.get("label", "unknown")
        color = DIR_COLORS.get(label, (255, 255, 255))
        points = dl.get("points", [dl.get("pt1"), dl.get("pt2")])
        if not points or len(points) < 2:
            continue
        for i in range(len(points) - 1):
            p1 = (int(points[i][0]), int(points[i][1]))
            p2 = (int(points[i + 1][0]), int(points[i + 1][1]))
            cv2.line(display, p1, p2, color, 2)

        p_last = np.array(points[-1], dtype=np.float64)
        p_prev = np.array(points[-2], dtype=np.float64)
        d = p_last - p_prev
        dn = np.linalg.norm(d)
        if dn > 10:
            d /= dn
            perp = np.array([-d[1], d[0]])
            tip = p_last
            left_pt = tip - d * 20 + perp * 8
            right_pt = tip - d * 20 - perp * 8
            arr = np.array([tip, left_pt, right_pt], dtype=np.int32)
            cv2.fillPoly(display, [arr], color)

    font_scale = max(0.7, min(h, w) / 3500)
    thickness = max(1, int(font_scale * 2))
    for poly_info in all_polygons:
        label = poly_info.get("direction_label", "unknown")
        lane_id = poly_info.get("lane_id", 1)
        width_m = poly_info.get("width_m_avg", 0)
        pts = np.array(poly_info["polygon"], dtype=np.int32)
        if len(pts) < 3:
            continue
        M = cv2.moments(pts)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())

        text = f"{label}:L{lane_id}"
        text2 = f"{width_m}m"

        cv2.putText(display, text, (cx - 40, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8,
                    (255, 255, 255), thickness + 1)
        cv2.putText(display, text, (cx - 40, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8,
                    (0, 0, 0), thickness)
        cv2.putText(display, text2, (cx - 25, cy + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7,
                    (255, 255, 255), thickness + 1)
        cv2.putText(display, text2, (cx - 25, cy + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7,
                    (0, 0, 0), thickness)

    cv2_path = str(output_dir / "all_lanes_visualization.png")
    cv2.imwrite(cv2_path, display)
    print(f"[vis] 综合可视化: {cv2_path}")

    return cv2_path


def visualize_ramp_contour(mask, direction_line, merge_nodes, contour_result, output_dir):
    """可视化轮廓法匝道检测结果。"""
    output_dir = Path(output_dir)
    h, w = mask.shape
    gsd_m = 0.0269

    left_bd = contour_result["left_boundary"]
    right_bd = contour_result["right_boundary"]
    widths = contour_result["widths_px"]
    bridged = contour_result["bridged_mask"]
    lane_polygons = contour_result["lane_polygons"]

    points = direction_line.get("points",
                                [direction_line.get("pt1"), direction_line.get("pt2")])

    scale = max(1, max(h, w) // 2000)
    h_s, w_s = h // scale, w // scale

    fig, axes = plt.subplots(2, 2, figsize=(20, 16))

    ax = axes[0, 0]
    mask_s = cv2.resize(mask, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
    disp1 = cv2.cvtColor(mask_s, cv2.COLOR_GRAY2RGB)
    for i in range(len(points) - 1):
        p1 = (int(points[i][0] // scale), int(points[i][1] // scale))
        p2 = (int(points[i + 1][0] // scale), int(points[i + 1][1] // scale))
        cv2.line(disp1, p1, p2, (0, 200, 200), 2)
    node_colors = {"A": (0, 255, 0), "B": (0, 255, 255), "C": (0, 0, 255)}
    for name, color in node_colors.items():
        coords = merge_nodes.get(name, {}).get("coords")
        if coords:
            p = (int(coords[0] // scale), int(coords[1] // scale))
            cv2.circle(disp1, p, 6, color, -1)
            cv2.putText(disp1, name, (p[0] + 8, p[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    ax.imshow(cv2.cvtColor(disp1, cv2.COLOR_BGR2RGB))
    ax.set_title("Original Mask + Direction Line + Nodes")
    ax.axis("off")

    ax = axes[0, 1]
    orig_s = cv2.resize(mask, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
    diff_s = cv2.resize(bridged, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
    disp2 = np.zeros((h_s, w_s, 3), dtype=np.uint8)
    disp2[orig_s > 0] = [255, 255, 255]
    added = (diff_s > 0) & (orig_s == 0)
    disp2[added] = [0, 255, 0]
    ax.imshow(cv2.cvtColor(disp2, cv2.COLOR_BGR2RGB))
    ax.set_title("Bridged Mask (green = bridged)")
    ax.axis("off")

    ax = axes[1, 0]
    disp3 = cv2.cvtColor(mask_s.copy(), cv2.COLOR_GRAY2RGB)
    disp3 = (disp3.astype(np.float32) * 0.4).astype(np.uint8)
    for i in range(len(left_bd) - 1):
        p1 = (int(left_bd[i][0] // scale), int(left_bd[i][1] // scale))
        p2 = (int(left_bd[i + 1][0] // scale), int(left_bd[i + 1][1] // scale))
        cv2.line(disp3, p1, p2, (255, 100, 0), 2)
    for i in range(len(right_bd) - 1):
        p1 = (int(right_bd[i][0] // scale), int(right_bd[i][1] // scale))
        p2 = (int(right_bd[i + 1][0] // scale), int(right_bd[i + 1][1] // scale))
        cv2.line(disp3, p1, p2, (0, 0, 255), 2)
    ax.imshow(cv2.cvtColor(disp3, cv2.COLOR_BGR2RGB))
    ax.set_title(f"Boundaries ({len(left_bd)} pts)")
    ax.axis("off")

    ax = axes[1, 1]
    disp4 = cv2.cvtColor(mask_s.copy(), cv2.COLOR_GRAY2RGB)
    disp4 = (disp4.astype(np.float32) * 0.3).astype(np.uint8)
    seg_colors = [(0, 180, 0), (0, 200, 200), (200, 100, 255)]
    for si, seg in enumerate(lane_polygons):
        color = seg_colors[si % len(seg_colors)]
        pts = (np.array(seg["polygon"], dtype=np.float64) / scale).astype(np.int32)
        if len(pts) >= 3:
            overlay = disp4.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.45, disp4, 0.55, 0, disp4)
            cv2.polylines(disp4, [pts], True, color, 2)
    ax.imshow(cv2.cvtColor(disp4, cv2.COLOR_BGR2RGB))
    ax.set_title(f"Lanelet Segments ({len(lane_polygons)} segments)")
    ax.axis("off")

    plt.suptitle("Ramp Detection: Contour Method", fontsize=16, fontweight="bold")
    plt.tight_layout()
    p = str(output_dir / "lane_detection_result.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[vis] 保存: {p}")


# ════════════════════════════════════════
# 主流程入口
# ════════════════════════════════════════

def detect_all_lanes(mask_lines_path, direction_lines, gsd_m=0.0269,
                     output_dir="outputs/map/lane_detect",
                     preprocess_mask=True, **kwargs):
    """
    对所有方向线做车道检测。
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    mask = cv2.imread(mask_lines_path, cv2.IMREAD_GRAYSCALE)
    assert mask is not None, f"无法读取: {mask_lines_path}"
    h, w = mask.shape

    # ═══ Phase 0: Mask 预处理 (桥接虚线) ═══
    if preprocess_mask:
        print(f"\n{'=' * 60}")
        print(f"Phase 0: Mask 预处理 (桥接虚线)")
        print(f"{'=' * 60}")
        from step03_lane_mask import bridge_all_directions
        bridge_result = bridge_all_directions(
            mask, direction_lines, gsd_m=gsd_m, output_dir=output_dir
        )
        bridged_mask = bridge_result["bridged_mask"]
        print(f"[预处理] 桥接完成")

        preprocessed_path = str(out / "mask_lines_preprocessed.png")
        cv2.imwrite(preprocessed_path, bridged_mask)
        print(f"[save] {preprocessed_path}")
    else:
        bridged_mask = mask.copy()

    # ═══ Phase 1: 发泡沫填充 (所有方向线) ═══
    print(f"\n{'=' * 60}")
    print(f"Phase 1: 发泡沫填充 (所有方向线)")
    print(f"{'=' * 60}")

    fill_results = {}

    for idx, dl in enumerate(direction_lines):
        label = dl.get("label", "unknown")
        sub_dir = str(out / f"{idx + 1}_{label}")

        if label == "ramp":
            result = flood_fill_lane(
                bridged_mask, dl, gsd_m=gsd_m,
                seal_length_m=5.0,
                seal_head=True, seal_tail=False,
                output_dir=sub_dir
            )
        else:
            result = flood_fill_lane(
                bridged_mask, dl, gsd_m=gsd_m,
                seal_length_m=5.0,
                seal_head=True, seal_tail=True,
                output_dir=sub_dir
            )

        if result is not None:
            fill_results[idx] = result
            print(f"  [{label}] 成功: 宽度={result['width_m_avg']}m")
        else:
            print(f"  [{label}] 失败")

    # ═══ Phase 2: 匝道 A/B/C 分段 ═══
    print(f"\n{'=' * 60}")
    print(f"Phase 2: 匝道 A/B/C 分段")
    print(f"{'=' * 60}")

    ramp_lanelets = {}

    for idx, dl in enumerate(direction_lines):
        label = dl.get("label", "")
        if label != "ramp":
            continue
        if idx not in fill_results:
            continue

        merge_nodes = dl.get("merge_nodes", None)
        if merge_nodes is None:
            print(f"  [ramp] 警告: 无 merge_nodes, 不分段")
            continue

        sub_dir = str(out / f"{idx + 1}_{label}")

        lane_polygons = split_ramp_by_cut_lines(
            fill_results[idx], dl, merge_nodes, gsd_m,
            output_dir=sub_dir
        )

        if not lane_polygons:
            print(f"  [ramp] 切割线分段失败, 回退到索引截取法")
            lane_polygons = _split_fill_into_lanelets(
                fill_results[idx], dl, merge_nodes, gsd_m
            )

        if lane_polygons:
            ramp_lanelets[idx] = lane_polygons
            print(f"  [ramp] 分段完成: {len(lane_polygons)} 个 Lanelet")

            _update_fill_result_from_segments(
                fill_results[idx], lane_polygons,
                fill_results[idx]["dense_pts"],
                fill_results[idx]["dense_road"],
                fill_results[idx]["dense_cross"],
                fill_results[idx]["cumul_dist"],
            )
        else:
            print(f"  [ramp] 分段失败")

    # ═══ Phase 3: 共享边界 ═══
    print(f"\n{'=' * 60}")
    print(f"Phase 3: 共享边界")
    print(f"{'=' * 60}")

    shared_boundaries, fill_results = build_shared_boundaries(
        fill_results, direction_lines, gsd_m
    )

    

    # ═══ Phase 4: 标线类型标注 ═══
    print(f"\n{'=' * 60}")
    print(f"Phase 4: 标线类型标注")
    print(f"{'=' * 60}")

    annotate_line_types(fill_results, direction_lines, gsd_m=gsd_m)

    # ═══ Phase 5: 汇总所有车道多边形 ═══
    print(f"\n{'=' * 60}")
    print(f"Phase 5: 汇总")
    print(f"{'=' * 60}")

    all_polygons = []

    mainline_labels = {"left_branch", "mainline", "right_branch"}

    for idx, result in fill_results.items():
        dl = direction_lines[idx]
        label = dl.get("label", "unknown")

        if label == "ramp":
            continue

        avg_width_px, avg_width_m, sample_widths = _measure_lane_width(
            result, dl, gsd_m, n_samples=10
        )

        if sample_widths:
            print(f"  [{label}] 宽度重算: {avg_width_px:.0f}px = {avg_width_m}m "
                  f"(10 点采样, 原={result['width_m_avg']}m)")
        else:
            avg_width_px = result["width_px_avg"]
            avg_width_m = result["width_m_avg"]
            print(f"  [{label}] 宽度采样失败, 使用原值: {avg_width_m}m")

        all_polygons.append({
            "direction_label": label,
            "direction_index": idx,
            "lane_id": 1,
            "polygon": result["polygon"],
            "width_px_avg": avg_width_px,
            "width_m_avg": avg_width_m,
            "left_type": result.get("left_type", "unknown"),
            "right_type": result.get("right_type", "unknown"),
            "left_type_segments": result.get("left_type_segments", []),
            "right_type_segments": result.get("right_type_segments", []),
            "left_boundary_pts": result.get("left_boundary", []),   
            "right_boundary_pts": result.get("right_boundary", []),
        })

    for idx, lane_polygons in ramp_lanelets.items():
        for seg in lane_polygons:
            seg["direction_label"] = "ramp"
            seg["direction_index"] = idx
            all_polygons.append(seg)

    for idx, result in fill_results.items():
        label = direction_lines[idx].get("label", "")
        if label == "ramp" and idx not in ramp_lanelets:
            all_polygons.append({
                "direction_label": "ramp",
                "direction_index": idx,
                "lane_id": 1,
                "polygon": result["polygon"],
                "width_px_avg": result["width_px_avg"],
                "width_m_avg": result["width_m_avg"],
                "left_type": "solid",
                "right_type": "solid",
                "left_boundary_pts": result.get("left_boundary", []),   
                "right_boundary_pts": result.get("right_boundary", []),
            })

    all_polygons = nms_lane_polygons(all_polygons, direction_lines, (h, w))

    print(f"\n  最终: {len(all_polygons)} 条车道/子段")
    for p in all_polygons:
        label = p.get("direction_label", "?")
        width = p.get("width_m_avg", 0)
        seg_range = p.get("segment_range", None)
        if seg_range:
            print(f"    {label} ({seg_range[0]}→{seg_range[1]}): 宽={width}m")
        else:
            print(f"    {label}: 宽={width}m")

    # ═══ Phase 6: 可视化 + 保存 ═══
    print(f"\n{'=' * 60}")
    print(f"Phase 6: 可视化 + 保存")
    print(f"{'=' * 60}")

    visualize_all_lanes(mask, direction_lines, all_polygons, fill_results,
                        shared_boundaries, out, gsd_m)

    combined = {
        "n_direction_lines": len(direction_lines),
        "total_lanes": len(all_polygons),
        "gsd_m": gsd_m,
        "lane_polygons": all_polygons,
        "shared_boundaries": shared_boundaries,
        "n_shared_boundaries": len(shared_boundaries),
    }
    combined_path = str(out / "all_lanes.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False, default=_json_default)
    print(f"[save] {combined_path}")

    return combined


# ════════════════════════════════════════
# 独立运行入口
# ════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Step 03: 车道检测 (发泡沫填充法)")
    parser.add_argument("--mask", default="outputs/map/masks/mask_lines.png")
    parser.add_argument("--road-info", default="outputs/map/road_angle.json")
    parser.add_argument("--gsd", type=float, default=0.0269)
    parser.add_argument("--output", default="outputs/map/lane_detect")
    args = parser.parse_args()

    with open(args.road_info, "r", encoding="utf-8") as f:
        road_info = json.load(f)

    direction_lines = road_info.get("direction_lines", [])
    if not direction_lines:
        angle = road_info.get("road_angle_deg", 90.0)
        direction_lines = [{
            "pt1": [0, 0], "pt2": [100, 0],
            "angle_deg": angle, "label": "mainline",
        }]
        print(f"[warn] 未找到方向线, 使用 road_angle={angle}°")

    result = detect_all_lanes(
        mask_lines_path=args.mask,
        direction_lines=direction_lines,
        gsd_m=args.gsd,
        output_dir=args.output,
    )
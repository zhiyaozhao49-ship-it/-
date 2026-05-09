# src/map/step04_lanelet2_gen.py
"""
Step 04: 生成 Lanelet2 格式地图 (.osm)

流程:
  1. 加载 step03 输出的 all_lanes.json
  2. 像素坐标 → 局部米制坐标 (→ 可选 WGS84)
  3. 分配共享边界 (shared 覆盖 mixed 标注)
  4. 拆分 mixed 边界为多段 (按 type_segments 切割)
  5. 解析合流拓扑 (标记 taper=True)
  6a. DP 简化所有 unique segment
  6b2. 匝道端点自动连接 (方向突变检测 + 中间线 + 重切 rb.right)
  6b. taper 闭合 (ramp B→C 末端)
  6c. 全局点池注册 (grid 哈希去重)
  7. 构建 Linestring (way) — 每个 unique seg_id → 一个 way
  8. 构建 Lanelet (relation) — 支持多 way member
  9. 输出 .osm XML

车道分布 (按方向线):
  ┌─────────────────────────────────────────────────────┐
  │ left_branch │  主线最左车道, 左=road_border 右=dashed│
  │ mainline    │  主线中间车道, 左=dashed     右=dashed │
  │ right_branch│  主线最右车道, 左=mixed      右=mixed  │
  │             │  (含 A/B/C 分段: dashed→solid→dashed)│
  │ ramp        │  匝道, 已按 A/B/C 分为 3 个子段       │
  │             │  start→A: ramp     (solid/solid)      │
  │             │  A→B:     accel_lane (solid/solid)    │
  │             │  B→C:     accel_lane (dashed/solid,   │
  │             │           taper)                      │
  └─────────────────────────────────────────────────────┘

各边界最终处理方式:
                  A 点         B 点           C 点
  right_branch ═══════════════════════════════════════════
  rb.right:  ──road_border──|──solid──|──dashed(中间线)──|──road_border──
                            │         │       ↑          │
                            │         │     共享 way      │
                            │         │       ↓          │
  ramp:  start→A │   A→B    │         │  B→C(taper)◇ 闭合
         独立     │  独立     │         │  L=中间线   │
                            │         │  R=独立 solid│

共享边界:
  shared_1: left_branch ↔ mainline     (same_direction, dashed)
  shared_2: mainline    ↔ right_branch (same_direction, dashed)

merge:   ramp(B→C).left = rb.right.dashed(中间线)  (拓扑共享)
"""

import json
import numpy as np
import xml.etree.ElementTree as ET
from xml.dom import minidom
from pathlib import Path
from collections import OrderedDict, defaultdict
import cv2


# ════════════════════════════════════════════════════════════
# 坐标转换
# ════════════════════════════════════════════════════════════

def px_to_local_m(px_x, px_y, image_h, gsd_m):
    """像素坐标 → 局部米制坐标 (y 轴翻转, 原点在图像左下角)"""
    local_x = px_x * gsd_m
    local_y = (image_h - px_y) * gsd_m
    return local_x, local_y


def local_m_to_latlon(local_x, local_y, origin_lat=0.0, origin_lon=0.0):
    """局部米制坐标 → WGS84 (lat, lon)"""
    meters_per_deg_lat = 111319.0
    meters_per_deg_lon = (111319.0 * np.cos(np.radians(origin_lat))
                          if origin_lat != 0 else 111319.0)
    lat = origin_lat + local_y / meters_per_deg_lat
    lon = origin_lon + local_x / meters_per_deg_lon
    return lat, lon


def convert_pts_list(pts_list, image_h, gsd_m):
    """将 [[px_x, px_y], ...] 列表转换为 [(local_x, local_y), ...]"""
    result = []
    for p in pts_list:
        lx, ly = px_to_local_m(p[0], p[1], image_h, gsd_m)
        result.append((lx, ly))
    return result


# ════════════════════════════════════════════════════════════
# Douglas-Peucker 线简化
# ════════════════════════════════════════════════════════════

def _perpendicular_distance(point, line_start, line_end):
    """点到线段的垂直距离"""
    dx = line_end[0] - line_start[0]
    dy = line_end[1] - line_start[1]
    line_len_sq = dx * dx + dy * dy
    if line_len_sq < 1e-12:
        return np.hypot(point[0] - line_start[0], point[1] - line_start[1])
    t = ((point[0] - line_start[0]) * dx +
         (point[1] - line_start[1]) * dy) / line_len_sq
    t = max(0.0, min(1.0, t))
    proj_x = line_start[0] + t * dx
    proj_y = line_start[1] + t * dy
    return np.hypot(point[0] - proj_x, point[1] - proj_y)


def douglas_peucker(points, epsilon=0.05):
    """Douglas-Peucker 线简化算法, epsilon: 容差 (米)"""
    if len(points) <= 2:
        return list(points)

    d_max = 0.0
    idx_max = 0
    for i in range(1, len(points) - 1):
        d = _perpendicular_distance(points[i], points[0], points[-1])
        if d > d_max:
            d_max = d
            idx_max = i

    if d_max > epsilon:
        left = douglas_peucker(points[:idx_max + 1], epsilon)
        right = douglas_peucker(points[idx_max:], epsilon)
        return left[:-1] + right
    else:
        return [points[0], points[-1]]


# ════════════════════════════════════════════════════════════
# 全局点池 (Grid 哈希加速)
# ════════════════════════════════════════════════════════════

class PointPool:
    """
    全局点池: 对坐标去重 + 编号
    距离 < merge_tolerance 的点视为同一点
    使用 grid 哈希实现 O(1) 近似查找
    """

    def __init__(self, merge_tolerance=0.02):
        self.tolerance = merge_tolerance
        self.points = OrderedDict()
        self._next_id = 1
        self._cell_size = max(2.0 * merge_tolerance, 1e-6)
        self._grid = defaultdict(list)

    def _cell_key(self, x, y):
        return (int(np.floor(x / self._cell_size)),
                int(np.floor(y / self._cell_size)))

    def get_or_create(self, x, y):
        """查找或创建点, 返回 point_id (grid 加速)"""
        cx, cy = self._cell_key(x, y)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for pid in self._grid.get((cx + dx, cy + dy), []):
                    px, py = self.points[pid]
                    if abs(px - x) < self.tolerance and abs(py - y) < self.tolerance:
                        dist = np.hypot(px - x, py - y)
                        if dist < self.tolerance:
                            return pid

        pid = self._next_id
        self._next_id += 1
        self.points[pid] = (x, y)
        self._grid[(cx, cy)].append(pid)
        return pid

    def register_points(self, pts_list):
        """注册一组点, 返回 point_id 列表"""
        return [self.get_or_create(x, y) for x, y in pts_list]

    def __len__(self):
        return len(self.points)


# ════════════════════════════════════════════════════════════
# 标线类型映射
# ════════════════════════════════════════════════════════════

def map_boundary_type_to_tags(boundary_type):
    """step03 标线类型 → Lanelet2 way tags"""
    mapping = {
        "solid":       {"type": "line_thin",  "subtype": "solid"},
        "dashed":      {"type": "line_thin",  "subtype": "dashed"},
        "road_border": {"type": "curbstone",  "subtype": "high"},
        "virtual":     {"type": "virtual"},
    }
    return mapping.get(boundary_type, {"type": "line_thin", "subtype": "solid"})


def map_lanelet_subtype(lane_info):
    """确定 lanelet 的 subtype"""
    label = lane_info.get("direction_label", "")
    seg_range = lane_info.get("segment_range", None)

    if label == "ramp" and seg_range:
        if seg_range[0] == "start":
            return "exit"
        else:
            return "road"
    elif label == "ramp":
        return "exit"
    else:
        return "road"


# ════════════════════════════════════════════════════════════
# 辅助函数
# ════════════════════════════════════════════════════════════

def _find_nearest_idx(pts_list, target):
    """在点列表中找到距 target 最近的点的索引"""
    best_idx = 0
    best_dist = float('inf')
    for i, p in enumerate(pts_list):
        d = np.hypot(p[0] - target[0], p[1] - target[1])
        if d < best_dist:
            best_dist = d
            best_idx = i
    return best_idx


def _concat_segments_pts(segs):
    """拼接多个 segment 的 pts_m 为一条完整点序列, 相邻尾首去重"""
    if not segs:
        return []
    result = list(segs[0].get("pts_m", []))
    for seg in segs[1:]:
        pts = seg.get("pts_m", [])
        if not pts:
            continue
        # 去重: 如果上一段尾点和这一段首点距离 < 0.001m, 跳过首点
        if result and pts:
            dist = np.hypot(result[-1][0] - pts[0][0],
                            result[-1][1] - pts[0][1])
            if dist < 0.001:
                pts = pts[1:]
        result.extend(pts)
    return result


def _detect_direction_breaks(pts, angle_threshold_deg=15.0):
    """
    正向和反向扫描方向突变点。

    返回 (fwd_break_idx, fwd_break_pt, rev_break_idx, rev_break_pt) 或 None。
    """
    if len(pts) < 3:
        return None

    threshold_rad = np.radians(angle_threshold_deg)

    def _angle_between(v1, v2):
        """两个向量之间的角度 (弧度)"""
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        mag1 = np.hypot(v1[0], v1[1])
        mag2 = np.hypot(v2[0], v2[1])
        if mag1 < 1e-9 or mag2 < 1e-9:
            return 0.0
        cos_val = max(-1.0, min(1.0, dot / (mag1 * mag2)))
        return np.arccos(cos_val)

    # 正向扫描
    fwd_break_idx = None
    fwd_break_pt = None
    for i in range(1, len(pts) - 1):
        v1 = (pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
        v2 = (pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        angle = _angle_between(v1, v2)
        if angle > threshold_rad:
            fwd_break_idx = i
            fwd_break_pt = pts[i]
            break

    # 反向扫描
    rev_break_idx = None
    rev_break_pt = None
    for i in range(len(pts) - 2, 0, -1):
        v1 = (pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
        v2 = (pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        angle = _angle_between(v1, v2)
        if angle > threshold_rad:
            rev_break_idx = i
            rev_break_pt = pts[i]
            break

    if fwd_break_idx is None or rev_break_idx is None:
        return None

    return (fwd_break_idx, fwd_break_pt, rev_break_idx, rev_break_pt)


def _average_two_lines(line1_pts, line2_pts, n_output_pts=None):
    """
    取两条线的首尾中点, 中间等距线性插值, 得到中间线。

    Parameters
    ----------
    line1_pts : list of (x, y)
    line2_pts : list of (x, y)
    n_output_pts : int or None
        输出点数, 默认 = max(len(line1), len(line2))

    Returns
    -------
    mid_pts : list of (x, y)
    """
    if not line1_pts or not line2_pts:
        return list(line1_pts) if line1_pts else list(line2_pts)

    mid_start = (
        (line1_pts[0][0] + line2_pts[0][0]) / 2.0,
        (line1_pts[0][1] + line2_pts[0][1]) / 2.0,
    )
    mid_end = (
        (line1_pts[-1][0] + line2_pts[-1][0]) / 2.0,
        (line1_pts[-1][1] + line2_pts[-1][1]) / 2.0,
    )

    if n_output_pts is None:
        n_output_pts = max(len(line1_pts), len(line2_pts))
    n_output_pts = max(n_output_pts, 2)

    mid_pts = []
    for k in range(n_output_pts):
        if n_output_pts == 1:
            t = 0.5
        else:
            t = k / (n_output_pts - 1)
        x = mid_start[0] + t * (mid_end[0] - mid_start[0])
        y = mid_start[1] + t * (mid_end[1] - mid_start[1])
        mid_pts.append((x, y))

    return mid_pts


def _project_point_on_polyline(point, polyline):
    """
    将 point 投影到 polyline 上, 返回 (proj_pt, proj_idx, dist)。

    proj_idx: 投影落在 polyline[proj_idx] 和 polyline[proj_idx+1] 之间
    (如果投影正好在某个顶点上, proj_idx 为该顶点索引或前一段索引)
    """
    px, py = point[0], point[1]
    best_dist = float('inf')
    best_proj = None
    best_idx = 0

    for i in range(len(polyline) - 1):
        p1 = polyline[i]
        p2 = polyline[i + 1]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        seg_len_sq = dx * dx + dy * dy

        if seg_len_sq < 1e-12:
            proj_x, proj_y = p1[0], p1[1]
        else:
            t = ((px - p1[0]) * dx + (py - p1[1]) * dy) / seg_len_sq
            t = max(0.0, min(1.0, t))
            proj_x = p1[0] + t * dx
            proj_y = p1[1] + t * dy

        d = np.hypot(px - proj_x, py - proj_y)
        if d < best_dist:
            best_dist = d
            best_proj = (proj_x, proj_y)
            best_idx = i

    return best_proj, best_idx, best_dist


# ════════════════════════════════════════════════════════════
# Lanelet2 构建器
# ════════════════════════════════════════════════════════════

class Lanelet2Builder:
    """从 step03 的 all_lanes.json 构建 Lanelet2 地图"""

    def __init__(self, dp_epsilon=0.05, point_merge_tol=0.02,
                 origin_lat=0.0, origin_lon=0.0):
        self.dp_epsilon = dp_epsilon
        self.point_merge_tol = point_merge_tol
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon

        self.raw_data = None
        self.image_h = 0
        self.image_w = 0
        self.gsd_m = 0.0269

        self.final_lanelets = []
        self.shared_boundaries_m = []
        self.direction_lines_summary = []

        self.point_pool = None
        self.ways = OrderedDict()
        self.relations = OrderedDict()
        self._next_way_id = 1
        self._next_rel_id = 1

        # 全局 segment 注册表
        self._segments = OrderedDict()
        self._next_seg_id = 1

        self._shared_way_map = {}
        self._shared_usage = {}

    # ─── seg_id 管理 ───

    def _alloc_seg_id(self):
        sid = self._next_seg_id
        self._next_seg_id += 1
        return sid

    def _register_segment(self, seg_type, pts_m, pts_px=None, source=""):
        """注册一个 segment, 返回 seg_id"""
        sid = self._alloc_seg_id()
        self._segments[sid] = {
            "seg_id": sid,
            "type": seg_type,
            "pts_m": list(pts_m),
            "pts_px": list(pts_px) if pts_px else [],
            "point_ids": [],
            "way_id": None,
            "source": source,
        }
        return sid

    # ─────────────────────────────────────────
    # Phase 1: 加载
    # ─────────────────────────────────────────

    def load(self, json_path):
        """加载 all_lanes.json"""
        json_path = Path(json_path)
        print(f"\n[Phase 1] 加载: {json_path}")

        with open(json_path, "r", encoding="utf-8") as f:
            self.raw_data = json.load(f)

        self.image_h, self.image_w = self.raw_data.get("image_size", [1000, 1000])
        self.gsd_m = self.raw_data.get("gsd_m", 0.0269)
        self.direction_lines_summary = self.raw_data.get("direction_lines_summary", [])

        origin = self.raw_data.get("origin_geo", None)
        if origin and len(origin) == 2:
            self.origin_lat, self.origin_lon = origin

        n_lanes = len(self.raw_data.get("lane_polygons", []))
        n_shared = len(self.raw_data.get("shared_boundaries", []))
        print(f"  图像: {self.image_w}x{self.image_h}, GSD={self.gsd_m}m")
        print(f"  车道/子段: {n_lanes}, 共享边界: {n_shared}")

        print(f"  方向线分布:")
        for dls in self.direction_lines_summary:
            label = dls.get("label", "?")
            mn = dls.get("merge_nodes")
            mn_str = ""
            if mn:
                nodes = [n for n in ["A", "B", "C"]
                         if mn.get(n, {}).get("coords") is not None]
                mn_str = f" (节点: {','.join(nodes)})" if nodes else ""
            print(f"    [{dls['index']}] {label}{mn_str}")

    # ─────────────────────────────────────────
    # Phase 2: 坐标转换 (px → meter)
    # ─────────────────────────────────────────

    def _convert_coords(self):
        """Phase 2: 所有边界 px → meter, 保留原始 px 坐标"""
        print(f"\n[Phase 2] 坐标转换 (px → meter)")

        lane_polygons = self.raw_data.get("lane_polygons", [])
        self.final_lanelets = []

        for lp in lane_polygons:
            
            left_px = lp.get("left_boundary_pts", [])
            right_px = lp.get("right_boundary_pts", [])
            lp["_left_px"] = list(left_px)
            lp["_right_px"] = list(right_px)

            if left_px:
                lp["_left_m"] = convert_pts_list(left_px, self.image_h, self.gsd_m)
            else:
                lp["_left_m"] = []

            if right_px:
                lp["_right_m"] = convert_pts_list(right_px, self.image_h, self.gsd_m)
            else:
                lp["_right_m"] = []

            self.final_lanelets.append(lp)

        # 共享边界坐标转换
        shared_bds = self.raw_data.get("shared_boundaries", [])
        self.shared_boundaries_m = []
        for sb in shared_bds:
            pts_px = sb.get("points", [])
            pts_m = convert_pts_list(pts_px, self.image_h, self.gsd_m)
            sb_m = dict(sb)
            sb_m["_pts_m"] = pts_m
            sb_m["_pts_px"] = list(pts_px)
            self.shared_boundaries_m.append(sb_m)

        print(f"  lanelet 总数: {len(self.final_lanelets)}")
        for ll in self.final_lanelets:
            label = ll.get("direction_label", "?")
            lt = ll.get("left_type", "?")
            rt = ll.get("right_type", "?")
            sr = ll.get("segment_range")
            n_left = len(ll.get("_left_m", []))
            n_right = len(ll.get("_right_m", []))
            sr_str = f" ({sr[0]}→{sr[1]})" if sr else ""
            print(f"    {label}{sr_str}: L={lt}({n_left}pts) "
                  f"R={rt}({n_right}pts)")

    # ─────────────────────────────────────────
    # Phase 3: 分配共享边界
    # ─────────────────────────────────────────

    def _assign_shared_boundaries(self):
        """Phase 3: 构建 shared_usage 映射, 标记被覆盖的边界"""
        print(f"\n[Phase 3] 分配共享边界")

        self._shared_usage = {}

        for sb in self.shared_boundaries_m:
            sb_type = sb.get("type")
            if sb_type == "same_direction":
                left_di = sb.get("left_direction_index")
                right_di = sb.get("right_direction_index")
                if left_di is not None:
                    self._shared_usage[(left_di, "right")] = sb
                if right_di is not None:
                    self._shared_usage[(right_di, "left")] = sb

            elif sb_type == "cross_direction":
                left_label = sb.get("left_label", "")
                segment = sb.get("segment", "")
                if left_label == "ramp" and segment:
                    self._shared_usage[("ramp", "left", segment)] = sb

        # 标记被 shared 覆盖的 lanelet 边界侧
        for ll in self.final_lanelets:
            di = ll.get("direction_index")
            sr = ll.get("segment_range")
            label = ll.get("direction_label", "")

            for side in ("left", "right"):
                if (di, side) in self._shared_usage:
                    ll[f"_{side}_shared_override"] = True
                    sb = self._shared_usage[(di, side)]
                    print(f"    {label}.{side} → shared 覆盖 ({sb['shared_id']})")
                    continue

                if sr:
                    seg_str = f"{sr[0]}→{sr[1]}"
                    if (label, side, seg_str) in self._shared_usage:
                        ll[f"_{side}_shared_override"] = True
                        sb = self._shared_usage[(label, side, seg_str)]
                        print(f"    {label} {seg_str}.{side} → shared 覆盖 ({sb['shared_id']})")

        print(f"  共享边界映射表 ({len(self._shared_usage)} 条):")
        for k, v in self._shared_usage.items():
            print(f"    {k} → {v['shared_id']}")

    # ─────────────────────────────────────────
    # Phase 4: 拆分 mixed 边界为多段
    # ─────────────────────────────────────────

    def _split_mixed_boundaries(self):
        """Phase 4: mixed → 多段, 非 mixed → 单段, shared 覆盖 → 空"""
        print(f"\n[Phase 4] 拆分 mixed 边界为多段")

        for ll_idx, ll in enumerate(self.final_lanelets):
            label = ll.get("direction_label", "?")
            sr = ll.get("segment_range")
            sr_str = f" ({sr[0]}→{sr[1]})" if sr else ""

            for side in ("left", "right"):
                pts_m = ll.get(f"_{side}_m", [])
                pts_px = ll.get(f"_{side}_px", [])
                boundary_type = ll.get(f"{side}_type", "solid")
                type_segments = ll.get(f"{side}_type_segments", [])

                if ll.get(f"_{side}_shared_override", False):
                    ll[f"_{side}_segments"] = []
                    continue

                if len(pts_m) < 2:
                    ll[f"_{side}_segments"] = []
                    continue

                if boundary_type == "mixed" and len(type_segments) > 0:
                    segs = self._do_split_mixed(
                        pts_m, pts_px, type_segments,
                        source=f"{label}{sr_str}.{side}")
                    ll[f"_{side}_segments"] = segs
                    print(f"    {label}{sr_str}.{side}: mixed → "
                          f"{len(segs)} 段 "
                          f"[{', '.join(s['type'] for s in segs)}]")
                else:
                    sid = self._register_segment(
                        boundary_type, pts_m, pts_px,
                        source=f"{label}{sr_str}.{side}")
                    ll[f"_{side}_segments"] = [self._segments[sid]]
                    print(f"    {label}{sr_str}.{side}: {boundary_type} → "
                          f"1 段 (seg_id={sid}, {len(pts_m)}pts)")

    def _do_split_mixed(self, pts_m, pts_px, type_segments, source=""):
        """按 type_segments 的 start/end (像素 px_x) 切割点列表为多段"""
        if not type_segments or len(pts_m) < 2:
            sid = self._register_segment("solid", pts_m, pts_px, source=source)
            return [self._segments[sid]]

        sorted_segs = sorted(type_segments, key=lambda s: s.get("start", 0))
        result_segments = []

        for seg_idx, tseg in enumerate(sorted_segs):
            seg_type = tseg.get("type", "solid")
            seg_start_px = tseg.get("start", 0)
            seg_end_px = tseg.get("end", float('inf'))

            seg_pts_m = []
            seg_pts_px = []

            for i, pm in enumerate(pts_m):
                pp = pts_px[i] if i < len(pts_px) else None
                px_x = pp[0] if pp else pm[0] / self.gsd_m

                if seg_start_px <= px_x <= seg_end_px:
                    seg_pts_m.append(pm)
                    if pp:
                        seg_pts_px.append(pp)

            if len(seg_pts_m) < 2:
                if seg_idx > 0 and result_segments:
                    prev_pts = result_segments[-1].get("pts_m", [])
                    if prev_pts:
                        seg_pts_m.insert(0, prev_pts[-1])
                if len(seg_pts_m) < 2:
                    continue

            sid = self._register_segment(
                seg_type, seg_pts_m, seg_pts_px,
                source=f"{source}[{seg_idx}]")
            result_segments.append(self._segments[sid])

        # 确保相邻段共享接续点
        for i in range(len(result_segments) - 1):
            cur_pts = result_segments[i]["pts_m"]
            nxt_pts = result_segments[i + 1]["pts_m"]
            if cur_pts and nxt_pts:
                dist = np.hypot(cur_pts[-1][0] - nxt_pts[0][0],
                                cur_pts[-1][1] - nxt_pts[0][1])
                if dist > 0.01:
                    nxt_pts.insert(0, cur_pts[-1])

        if not result_segments:
            sid = self._register_segment("solid", pts_m, pts_px, source=source)
            return [self._segments[sid]]

        return result_segments

    # ─────────────────────────────────────────
    # Phase 5: 解析合流拓扑 (仅标记 taper)
    # ─────────────────────────────────────────

    def _resolve_merge_topology(self):
        """Phase 5: 找到 ramp B→C 并标记 taper=True"""
        print(f"\n[Phase 5] 解析合流拓扑")

        ramp_bc_ll = None
        for ll in self.final_lanelets:
            if (ll.get("direction_label") == "ramp" and
                    ll.get("segment_range") == ["B", "C"]):
                ramp_bc_ll = ll
                break

        if ramp_bc_ll is None:
            print("  [skip] 未找到 ramp B→C")
            return

        ramp_bc_ll["taper"] = True
        print(f"  ramp B→C 标记 taper=True")

    # ─────────────────────────────────────────
    # Phase 6a: DP 简化所有 unique segments
    # ─────────────────────────────────────────

    def _simplify_all_segments(self):
        """Phase 6a: 对每个 unique seg_id 做 DP 简化"""
        print(f"\n[Phase 6a] DP 简化所有 segments")
        total_before = 0
        total_after = 0

        for sb in self.shared_boundaries_m:
            if sb.get("type") == "cross_direction":
                continue
            pts = sb.get("_pts_m", [])
            total_before += len(pts)
            if len(pts) > 2:
                pts = douglas_peucker(pts, self.dp_epsilon)
            total_after += len(pts)
            sb["_pts_m"] = pts

        simplified_ids = set()
        for sid, seg in self._segments.items():
            if sid in simplified_ids:
                continue
            pts = seg["pts_m"]
            total_before += len(pts)
            if len(pts) > 2:
                pts = douglas_peucker(pts, self.dp_epsilon)
            total_after += len(pts)
            seg["pts_m"] = pts
            simplified_ids.add(sid)

        print(f"  简化: {total_before} → {total_after} 点")

    # ─────────────────────────────────────────
    # Phase 6b2: 匝道端点自动连接 (修订版)
    # ─────────────────────────────────────────

    def _auto_connect_ramp_endpoints(self):
        """
        Phase 6b2: 方向突变检测 + 中间线 + 重切 rb.right + 端点对齐

        8 步流程:
          A. 拼接 rb 右边界完整点序列
          B. 检测方向突变点
          C. 投影点计算 (仅用于 rb.right 切割位置)
          D. 获取匝道侧合流线 (ramp B→C 原始左边界)
          E. 取平均得到中间线
          F. 重切 rb 右边界为 3~4 段
          G. 端点连接
          H. 匝道右边界纵向对齐
        """
        print(f"\n[Phase 6b2] 匝道端点自动连接 (修订版)")

        # ── 查找所需 lanelet ──
        rb_ll = None
        ramp_ab_ll = None
        ramp_bc_ll = None
        ramp_sa_ll = None  # start→A

        for ll in self.final_lanelets:
            dl = ll.get("direction_label", "")
            sr = ll.get("segment_range")
            if dl == "right_branch":
                rb_ll = ll
            elif dl == "ramp":
                if sr == ["A", "B"]:
                    ramp_ab_ll = ll
                elif sr == ["B", "C"]:
                    ramp_bc_ll = ll
                elif sr == ["start", "A"]:
                    ramp_sa_ll = ll

        if rb_ll is None:
            print("  [skip] 未找到 right_branch")
            return
        if ramp_bc_ll is None:
            print("  [skip] 未找到 ramp B→C")
            return
        if ramp_ab_ll is None:
            print("  [skip] 未找到 ramp A→B")
            return

        rb_right_segs = rb_ll.get("_right_segments", [])
        if not rb_right_segs:
            print("  [skip] right_branch 右边界无 segments")
            return

        # ────────────────────────────────────
        # Step A: 拼接 rb 右边界完整点序列
        # ────────────────────────────────────
        rb_right_full_pts = _concat_segments_pts(rb_right_segs)
        print(f"  Step A: rb.right 完整点序列 {len(rb_right_full_pts)} 点")

        if len(rb_right_full_pts) < 3:
            print("  [skip] rb.right 点数不足")
            return

        # ────────────────────────────────────
        # Step B: 检测方向突变点
        # ────────────────────────────────────
        breaks = _detect_direction_breaks(rb_right_full_pts, 15.0)
        if breaks is None:
            print("  [warn] 未检测到方向突变点, 跳过")
            return

        fwd_break_idx, fwd_break_pt, rev_break_idx, rev_break_pt = breaks
        print(f"  Step B: 正向突变 idx={fwd_break_idx} "
              f"({fwd_break_pt[0]:.2f}, {fwd_break_pt[1]:.2f})")
        print(f"          反向突变 idx={rev_break_idx} "
              f"({rev_break_pt[0]:.2f}, {rev_break_pt[1]:.2f})")

        if fwd_break_idx >= rev_break_idx:
            print("  [warn] fwd_break_idx >= rev_break_idx, 跳过")
            return

        # ────────────────────────────────────
        # Step C: 投影点计算 (仅用于切割位置)
        # ────────────────────────────────────
        proj_pt = None
        proj_idx = None

        # 用 ramp A→B 左边界起点投影到 rb.right
        ab_left_segs = ramp_ab_ll.get("_left_segments", [])
        if ab_left_segs:
            ab_left_pts = ab_left_segs[0].get("pts_m", [])
            if ab_left_pts:
                ab_left_start = ab_left_pts[0]
                proj_pt, proj_idx, proj_dist = _project_point_on_polyline(
                    ab_left_start, rb_right_full_pts)
                print(f"  Step C: A→B.left 起点 "
                      f"({ab_left_start[0]:.2f}, {ab_left_start[1]:.2f}) "
                      f"→ 投影 idx={proj_idx}, dist={proj_dist:.3f}m")

        # 验证 proj_idx 是否在 fwd_break_idx 之前
        if proj_idx is not None and proj_idx >= fwd_break_idx:
            print(f"  Step C: proj_idx({proj_idx}) >= fwd_break_idx({fwd_break_idx}), "
                  f"忽略投影")
            proj_pt = None
            proj_idx = None

        # ────────────────────────────────────
        # Step D: 获取匝道侧合流线 (原始红线)
        # ────────────────────────────────────
        ramp_side_pts = ramp_bc_ll.get("_left_m", [])
        use_fallback = False

        if not ramp_side_pts or len(ramp_side_pts) < 2:
            print("  Step D: [warn] ramp B→C 原始左边界不可用, 回退")
            ramp_side_pts = rb_right_full_pts[fwd_break_idx:rev_break_idx + 1]
            use_fallback = True
        else:
            print(f"  Step D: ramp B→C 原始左边界 {len(ramp_side_pts)} 点")
            print(f"          起点 ({ramp_side_pts[0][0]:.2f}, {ramp_side_pts[0][1]:.2f})")
            print(f"          终点 ({ramp_side_pts[-1][0]:.2f}, {ramp_side_pts[-1][1]:.2f})")

        # ────────────────────────────────────
        # Step E: 取平均得到中间线
        # ────────────────────────────────────
        rb_side_pts = rb_right_full_pts[fwd_break_idx:rev_break_idx + 1]

        if use_fallback:
            # 回退模式: 直接用 rb 侧
            mid_pts = list(rb_side_pts)
        else:
            mid_pts = _average_two_lines(rb_side_pts, ramp_side_pts)

        if len(mid_pts) < 2:
            print("  [warn] 中间线点数不足, 跳过")
            return

        mid_start = mid_pts[0]
        mid_end = mid_pts[-1]

        print(f"  Step E: 中间线 {len(mid_pts)} 点")
        print(f"          rb 侧:   {len(rb_side_pts)} 点, "
              f"起({rb_side_pts[0][0]:.2f},{rb_side_pts[0][1]:.2f}) "
              f"终({rb_side_pts[-1][0]:.2f},{rb_side_pts[-1][1]:.2f})")
        if not use_fallback:
            print(f"          匝道侧: {len(ramp_side_pts)} 点, "
                  f"起({ramp_side_pts[0][0]:.2f},{ramp_side_pts[0][1]:.2f}) "
                  f"终({ramp_side_pts[-1][0]:.2f},{ramp_side_pts[-1][1]:.2f})")
        print(f"          中间线:  起({mid_start[0]:.2f},{mid_start[1]:.2f}) "
              f"终({mid_end[0]:.2f},{mid_end[1]:.2f})")

                # ────────────────────────────────────
        # Step F: 重切 rb 右边界为 3~4 段
        # ────────────────────────────────────
        cut1 = proj_idx if proj_idx is not None else fwd_break_idx
        cut2 = fwd_break_idx
        cut3 = rev_break_idx

        print(f"  Step F: cut1={cut1}, cut2={cut2}, cut3={cut3}")

        # 删除旧的 rb right segments 中的 segment 注册
        old_seg_ids = [s.get("seg_id") for s in rb_right_segs if s.get("seg_id")]
        for old_sid in old_seg_ids:
            if old_sid in self._segments:
                del self._segments[old_sid]

        # 删除 ramp B→C 原始左边界的旧 segment
        old_bc_left_segs = ramp_bc_ll.get("_left_segments", [])
        for old_seg in old_bc_left_segs:
            old_sid = old_seg.get("seg_id")
            if old_sid and old_sid in self._segments:
                print(f"    删除 ramp B→C 旧左边界 seg_id={old_sid}")
                del self._segments[old_sid]

        new_rb_right_segs = []

        # 段1: [0 : cut1+1], road_border
        seg1_pts = list(rb_right_full_pts[0:cut1 + 1])
        # 如果有投影点, 段1终点替换为 proj_pt
        if proj_pt is not None and seg1_pts:
            seg1_pts[-1] = proj_pt
        if len(seg1_pts) >= 2:
            sid1 = self._register_segment("road_border", seg1_pts,
                                          source="rb.right[seg1:road_border]")
            new_rb_right_segs.append(self._segments[sid1])
            print(f"    段1: road_border, {len(seg1_pts)} pts, seg_id={sid1}")

        # 段2: [cut1 : cut2+1], solid (仅当 cut1 < cut2 时存在)
        if cut1 < cut2:
            seg2_pts = list(rb_right_full_pts[cut1:cut2 + 1])
            # 段2起点替换为 proj_pt (投影点)
            if proj_pt is not None:
                seg2_pts[0] = proj_pt
            # 段2终点替换为 mid_start
            seg2_pts[-1] = mid_start
            # 同步计算 pts_px
            seg2_pts_px = []
            for lx, ly in seg2_pts:
                px_x = lx / self.gsd_m
                px_y = self.image_h - ly / self.gsd_m
                seg2_pts_px.append((px_x, px_y))

            if len(seg2_pts) >= 2:
                sid2 = self._register_segment("solid", seg2_pts, seg2_pts_px,
                                              source="rb.right[seg2:solid]")
                new_rb_right_segs.append(self._segments[sid2])
                print(f"    段2: solid, {len(seg2_pts)} pts, seg_id={sid2}")
        else:
            # cut1 == cut2: 段1末点直接连接到 mid_start
            if new_rb_right_segs:
                seg1_ref = new_rb_right_segs[-1]
                seg1_ref["pts_m"][-1] = mid_start
                print(f"    段2: 跳过 (cut1==cut2), 段1末点已替换为 mid_start")

        # 段3: 中间线, dashed (同步计算 pts_px)
        mid_pts_px = []
        for lx, ly in mid_pts:
            px_x = lx / self.gsd_m
            px_y = self.image_h - ly / self.gsd_m
            mid_pts_px.append((px_x, px_y))
        sid3 = self._register_segment("dashed", mid_pts, mid_pts_px,
                                      source="rb.right[seg3:dashed/midline]")
        seg3_ref = self._segments[sid3]
        new_rb_right_segs.append(seg3_ref)
        print(f"    段3: dashed (中间线), {len(mid_pts)} pts, seg_id={sid3}")

        # 段4: [cut3 : 末尾], road_border (同步计算 pts_px)
        seg4_pts = list(rb_right_full_pts[cut3:])
        # 段4第一个点替换为 mid_end
        if seg4_pts:
            seg4_pts[0] = mid_end
        # 同步计算 pts_px
        seg4_pts_px = []
        for lx, ly in seg4_pts:
            px_x = lx / self.gsd_m
            px_y = self.image_h - ly / self.gsd_m
            seg4_pts_px.append((px_x, px_y))

        if len(seg4_pts) >= 2:
            sid4 = self._register_segment("road_border", seg4_pts, seg4_pts_px,
                                          source="rb.right[seg4:road_border]")
            new_rb_right_segs.append(self._segments[sid4])
            print(f"    段4: road_border, {len(seg4_pts)} pts, seg_id={sid4}")

        # 替换 rb._right_segments
        rb_ll["_right_segments"] = new_rb_right_segs
        print(f"    rb._right_segments 更新: {len(new_rb_right_segs)} 段")

        # 段3同时赋给 ramp B→C._left_segments
        ramp_bc_ll["_left_segments"] = [seg3_ref]
        ramp_bc_ll["_left_shared_override"] = True
        print(f"    ramp B→C._left_segments → seg_id={sid3} (中间线共享)")

        # ────────────────────────────────────
        # Step G: 端点连接
        # ────────────────────────────────────
        print(f"  Step G: 端点连接")

          # G0: A→B.left 起点前插入 proj_pt1 (横向连线: proj_pt1 → 原起点)
        if proj_pt is not None:
            ab_left_segs = ramp_ab_ll.get("_left_segments", [])
            if ab_left_segs:
                ab_left_pts = ab_left_segs[0].get("pts_m", [])
                if ab_left_pts:
                    old_start = ab_left_pts[0]
                    dist_g0 = np.hypot(proj_pt[0] - old_start[0],
                                       proj_pt[1] - old_start[1])
                    ab_left_pts.insert(0, proj_pt)
                    print(f"    G0: A→B.left 起点前插入 proj_pt, "
                          f"横向连线长度 {dist_g0:.3f}m")
                        
        # G1: A→B.left[-1] 终点 = mid_start
        ab_left_segs = ramp_ab_ll.get("_left_segments", [])
        if ab_left_segs:
            ab_left_seg = ab_left_segs[-1]
            ab_left_pts = ab_left_seg.get("pts_m", [])
            if ab_left_pts:
                old_pt = ab_left_pts[-1]
                ab_left_pts[-1] = mid_start
                dist_g1 = np.hypot(old_pt[0] - mid_start[0],
                                   old_pt[1] - mid_start[1])
                print(f"    G1: A→B.left[-1] = mid_start, "
                      f"移动 {dist_g1:.3f}m")

        # G2: B→C.left = 中间线 (已在 Step F 中设置)
        print(f"    G2: B→C.left = 中间线 (已在 Step F 设置)")

        # G3: B→C.right[-1] 终点 = mid_end
        bc_right_segs = ramp_bc_ll.get("_right_segments", [])
        if bc_right_segs:
            bc_right_seg = bc_right_segs[-1]
            bc_right_pts = bc_right_seg.get("pts_m", [])
            if bc_right_pts:
                old_pt = bc_right_pts[-1]
                bc_right_pts[-1] = mid_end
                dist_g3 = np.hypot(old_pt[0] - mid_end[0],
                                   old_pt[1] - mid_end[1])
                print(f"    G3: B→C.right[-1] = mid_end, "
                      f"移动 {dist_g3:.3f}m (taper 闭合)")

        # ────────────────────────────────────
        # Step H: 匝道右边界纵向对齐
        # ────────────────────────────────────
        print(f"  Step H: 匝道右边界纵向对齐")

        # H3: A→B.right[-1] = B→C.right[0]
        ab_right_segs = ramp_ab_ll.get("_right_segments", [])
        bc_right_segs = ramp_bc_ll.get("_right_segments", [])
        if ab_right_segs and bc_right_segs:
            ab_right_last = ab_right_segs[-1].get("pts_m", [])
            bc_right_first = bc_right_segs[0].get("pts_m", [])
            if ab_right_last and bc_right_first:
                target_pt = bc_right_first[0]
                old_pt = ab_right_last[-1]
                dist_h3 = np.hypot(old_pt[0] - target_pt[0],
                                   old_pt[1] - target_pt[1])
                ab_right_last[-1] = target_pt
                print(f"    H3: A→B.right[-1] = B→C.right[0], "
                      f"移动 {dist_h3:.3f}m")

        # H4: start→A.right[-1] = A→B.right[0]
        if ramp_sa_ll is not None:
            sa_right_segs = ramp_sa_ll.get("_right_segments", [])
            ab_right_segs = ramp_ab_ll.get("_right_segments", [])
            if sa_right_segs and ab_right_segs:
                sa_right_last = sa_right_segs[-1].get("pts_m", [])
                ab_right_first = ab_right_segs[0].get("pts_m", [])
                if sa_right_last and ab_right_first:
                    target_pt = ab_right_first[0]
                    old_pt = sa_right_last[-1]
                    dist_h4 = np.hypot(old_pt[0] - target_pt[0],
                                       old_pt[1] - target_pt[1])
                    sa_right_last[-1] = target_pt
                    print(f"    H4: start→A.right[-1] = A→B.right[0], "
                          f"移动 {dist_h4:.3f}m")

        print(f"  Phase 6b2 完成")

    # ─────────────────────────────────────────
    # Phase 6b: taper 闭合
    # ─────────────────────────────────────────

    def _apply_taper_closure(self):
        """Phase 6b: ramp B→C 末端 right[-1] = left[-1]"""
        print(f"\n[Phase 6b] taper 闭合")

        for ll in self.final_lanelets:
            if not ll.get("taper", False):
                continue
            if ll.get("direction_label") != "ramp":
                continue
            if ll.get("segment_range") != ["B", "C"]:
                continue

            left_segs = ll.get("_left_segments", [])
            right_segs = ll.get("_right_segments", [])

            if not left_segs or not right_segs:
                print("  [skip] taper 段缺少 segments")
                continue

            left_pts = left_segs[-1]["pts_m"]
            right_pts = right_segs[-1]["pts_m"]

            if not left_pts or not right_pts:
                print("  [skip] taper 段点列表为空")
                continue

            converge_pt = left_pts[-1]
            dist = np.hypot(right_pts[-1][0] - converge_pt[0],
                            right_pts[-1][1] - converge_pt[1])

            if dist < 0.001:
                print(f"  ramp B→C: 已闭合 (距离 {dist:.4f}m), 跳过")
                continue

            if dist > 5.0:
                print(f"  [warn] taper 闭合距离 {dist:.2f}m > 5m")

            right_pts[-1] = converge_pt
            print(f"  ramp B→C: right[-1] = left[-1], 距离 {dist:.2f}m")

    # ─────────────────────────────────────────
    # Phase 6c: 全局点池注册
    # ─────────────────────────────────────────

    def _register_point_pool(self):
        """Phase 6c: 创建 PointPool, 注册所有点"""
        print(f"\n[Phase 6c] 全局点池注册 (grid 哈希)")

        effective_tol = max(self.point_merge_tol, self.dp_epsilon)
        self.point_pool = PointPool(merge_tolerance=effective_tol)
        print(f"  点合并容差: {effective_tol}m")

        # 1. 先注册共享边界
        for sb in self.shared_boundaries_m:
            if sb.get("type") == "cross_direction":
                continue
            pts = sb.get("_pts_m", [])
            if len(pts) >= 2:
                pids = self.point_pool.register_points(pts)
                sb["_point_ids"] = pids

        # 2. 注册所有 unique segments
        registered_ids = set()
        for sid, seg in self._segments.items():
            if sid in registered_ids:
                continue
            pts = seg["pts_m"]
            if len(pts) >= 2:
                pids = self.point_pool.register_points(pts)
                seg["point_ids"] = pids
            else:
                seg["point_ids"] = []
            registered_ids.add(sid)

        print(f"  全局点池: {len(self.point_pool)} 个唯一点")

    # ─────────────────────────────────────────
    # Phase 7: Linestring (Way) 构建
    # ─────────────────────────────────────────

    def _alloc_way_id(self):
        wid = self._next_way_id
        self._next_way_id += 1
        return wid

    def _create_way(self, point_ids, tags):
        wid = self._alloc_way_id()
        self.ways[wid] = {
            "id": wid,
            "point_ids": list(point_ids),
            "tags": dict(tags),
        }
        return wid

    def _build_linestrings(self):
        """Phase 7: 每个 unique seg_id → 一个 way"""
        print(f"\n[Phase 7] Linestring (Way) 构建")

        # Step 1: same_direction 共享边界 → way
        for sb in self.shared_boundaries_m:
            if sb.get("type") == "cross_direction":
                continue
            pids = sb.get("_point_ids", [])
            if len(pids) < 2:
                continue
            boundary_type = sb.get("boundary_type", "dashed")
            tags = map_boundary_type_to_tags(boundary_type)
            wid = self._create_way(pids, tags)
            self._shared_way_map[sb["shared_id"]] = wid
            print(f"  共享 way: id={wid}, {sb['shared_id']} "
                  f"({boundary_type}), {len(pids)} pts")

        # Step 2: unique segment → way
        built_seg_ids = set()
        for sid, seg in self._segments.items():
            if sid in built_seg_ids:
                continue
            pids = seg.get("point_ids", [])
            if len(pids) < 2:
                continue
            tags = map_boundary_type_to_tags(seg["type"])
            wid = self._create_way(pids, tags)
            seg["way_id"] = wid
            built_seg_ids.add(sid)
            print(f"  seg way: id={wid}, seg_id={sid}, "
                  f"type={seg['type']}, {len(pids)} pts")

        # Step 3: 每个 lanelet 每侧 → way_ids 列表
        for ll_idx, ll in enumerate(self.final_lanelets):
            label = ll.get("direction_label", "?")
            di = ll.get("direction_index")
            sr = ll.get("segment_range")

            for side in ("left", "right"):
                way_ids = []

                sb_match = self._shared_usage.get((di, side))
                if sb_match is None and sr:
                    seg_str = f"{sr[0]}→{sr[1]}"
                    sb_match = self._shared_usage.get((label, side, seg_str))

                if (sb_match is not None and
                        sb_match.get("type") != "cross_direction"):
                    shared_wid = self._shared_way_map.get(sb_match["shared_id"])
                    if shared_wid is not None:
                        way_ids = [shared_wid]
                        ll[f"_{side}_way_ids"] = way_ids
                        continue

                segs = ll.get(f"_{side}_segments", [])
                for seg in segs:
                    wid = seg.get("way_id")
                    if wid is not None:
                        way_ids.append(wid)

                if not way_ids:
                    sr_str = f" ({sr[0]}→{sr[1]})" if sr else ""
                    print(f"  [warn] {label}{sr_str}[{ll_idx}].{side} 无 way")

                ll[f"_{side}_way_ids"] = way_ids

        print(f"  总 way 数: {len(self.ways)}")

    # ─────────────────────────────────────────
    # Phase 8: Lanelet (Relation) 构建 + 拓扑
    # ─────────────────────────────────────────

    def _alloc_rel_id(self):
        rid = self._next_rel_id
        self._next_rel_id += 1
        return rid

    def _build_lanelets(self):
        """构建所有 Lanelet (relation), 支持多 way member"""
        print(f"\n[Phase 8] Lanelet (Relation) 构建")

        lanelet_id_map = {}

        for ll_idx, ll in enumerate(self.final_lanelets):
            left_wids = ll.get("_left_way_ids", [])
            right_wids = ll.get("_right_way_ids", [])

            if not left_wids or not right_wids:
                label = ll.get("direction_label", "?")
                sr = ll.get("segment_range")
                sr_str = f" ({sr[0]}→{sr[1]})" if sr else ""
                print(f"  [skip] {label}{sr_str}: 缺少边界 way")
                continue

            rid = self._alloc_rel_id()
            lanelet_id_map[ll_idx] = rid

            subtype = map_lanelet_subtype(ll)
            tags = {
                "type": "lanelet",
                "subtype": subtype,
                "location": "urban",
                "one_way": "yes",
            }

            left_type = ll.get("left_type", "solid")
            right_type = ll.get("right_type", "solid")

            if left_type == "dashed":
                tags["lane_change_left"] = "yes"
            if right_type == "dashed":
                tags["lane_change_right"] = "yes"

            if ll.get("taper", False):
                tags["taper"] = "yes"

            self.relations[rid] = {
                "id": rid,
                "left_way_ids": list(left_wids),
                "right_way_ids": list(right_wids),
                "tags": tags,
                "_ll_idx": ll_idx,
                "_label": ll.get("direction_label", ""),
                "_segment_range": ll.get("segment_range"),
                "_split_index": ll.get("_split_index"),
            }

            label = ll.get("direction_label", "?")
            sr = ll.get("segment_range")
            sr_str = f" ({sr[0]}→{sr[1]})" if sr else ""
            print(f"  lanelet {rid}: {label}{sr_str} "
                  f"subtype={subtype}, "
                  f"L={left_wids}, R={right_wids}")

        # ── 拓扑 ──
        print(f"\n  拓扑关系:")

        # 匝道子段纵向连接
        ramp_rels = [(rid, rel) for rid, rel in self.relations.items()
                     if rel["_label"] == "ramp" and rel["_segment_range"]]
        ramp_rels.sort(key=lambda x: (
            {"start": 0, "A": 1, "B": 2, "C": 3}.get(
                x[1]["_segment_range"][0], 99)))

        for i in range(len(ramp_rels) - 1):
            cur_rid, cur_rel = ramp_rels[i]
            nxt_rid, nxt_rel = ramp_rels[i + 1]
            if cur_rel["_segment_range"][1] == nxt_rel["_segment_range"][0]:
                cur_rel.setdefault("succeeding", []).append(nxt_rid)
                nxt_rel.setdefault("preceding", []).append(cur_rid)
                print(f"    ramp: {cur_rid}({cur_rel['_segment_range']}) "
                      f"→ {nxt_rid}({nxt_rel['_segment_range']})")

        # 横向邻接
        for sb in self.shared_boundaries_m:
            if sb.get("type") == "cross_direction":
                continue
            shared_wid = self._shared_way_map.get(sb["shared_id"])
            if shared_wid is None:
                continue

            users = []
            for rid, rel in self.relations.items():
                if shared_wid in rel.get("left_way_ids", []):
                    users.append((rid, "left"))
                if shared_wid in rel.get("right_way_ids", []):
                    users.append((rid, "right"))

            if len(users) >= 2:
                for i in range(len(users)):
                    for j in range(i + 1, len(users)):
                        rid_a, side_a = users[i]
                        rid_b, side_b = users[j]

                        if side_a == "right" and side_b == "left":
                            self.relations[rid_a].setdefault(
                                "adjacentRight", []).append(rid_b)
                            self.relations[rid_b].setdefault(
                                "adjacentLeft", []).append(rid_a)
                            print(f"    邻接: {rid_a} <-> {rid_b} "
                                  f"(via {sb['shared_id']})")
                        elif side_a == "left" and side_b == "right":
                            self.relations[rid_b].setdefault(
                                "adjacentRight", []).append(rid_a)
                            self.relations[rid_a].setdefault(
                                "adjacentLeft", []).append(rid_b)
                            print(f"    邻接: {rid_b} <-> {rid_a} "
                                  f"(via {sb['shared_id']})")

        # ── 合流拓扑 (ramp B→C ↔ right_branch) ──
        # 找到 ramp B→C (taper) 和 right_branch
        ramp_bc_rel = None
        ramp_bc_rid = None
        right_branch_rel = None
        right_branch_rid = None

        for rid, rel in self.relations.items():
            if (rel.get("_label") == "ramp" and
                    rel.get("_segment_range") == ["B", "C"]):
                ramp_bc_rel = rel
                ramp_bc_rid = rid
            elif rel.get("_label") == "right_branch":
                right_branch_rel = rel
                right_branch_rid = rid

        if ramp_bc_rel and right_branch_rel:
            # 检查是否共享 midline way
            # ramp B→C.left_way_ids 和 right_branch.right_way_ids 有交集
            ramp_left_ways = set(ramp_bc_rel.get("left_way_ids", []))
            rb_right_ways = set(right_branch_rel.get("right_way_ids", []))
            shared_ways = ramp_left_ways & rb_right_ways

            if shared_ways:
                shared_wid = list(shared_ways)[0]

                # adjacentLeft: ramp B→C 的左边是 right_branch
                ramp_bc_rel.setdefault("adjacentLeft", []).append(right_branch_rid)
                # adjacentRight: right_branch 的右边是 ramp B→C
                right_branch_rel.setdefault("adjacentRight", []).append(ramp_bc_rid)
                print(f"    合流邻接: ramp B→C({ramp_bc_rid}) <-> "
                      f"right_branch({right_branch_rid}) (via way {shared_wid})")

                # succeeding: ramp B→C 的后继是 right_branch (合流后进入主线)
                ramp_bc_rel.setdefault("succeeding", []).append(right_branch_rid)
                right_branch_rel.setdefault("preceding", []).append(ramp_bc_rid)
                print(f"    合流后继: ramp B→C({ramp_bc_rid}) → "
                      f"right_branch({right_branch_rid})")
            else:
                print(f"    [warn] ramp B→C 与 right_branch 无共享 way, 跳过合流拓扑")

        print(f"\n  总 lanelet 数: {len(self.relations)}")

    # ─────────────────────────────────────────
    # Phase 9: 输出 OSM XML
    # ─────────────────────────────────────────

    def write_osm(self, output_path):
        """输出 Lanelet2 .osm 文件 (支持多 way member)"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n[Phase 9] 输出: {output_path}")

        root = ET.Element("osm")
        root.set("version", "0.6")
        root.set("generator", "step04_lanelet2_gen")

        # ── node ──
        for pid, (x, y) in self.point_pool.points.items():
            lat, lon = local_m_to_latlon(x, y, self.origin_lat, self.origin_lon)
            node = ET.SubElement(root, "node")
            node.set("id", str(-pid))
            node.set("visible", "true")
            node.set("version", "1")
            node.set("lat", f"{lat:.10f}")
            node.set("lon", f"{lon:.10f}")
            for k, v in [("ele", "0.0"),
                         ("local_x", f"{x:.4f}"),
                         ("local_y", f"{y:.4f}")]:
                tag = ET.SubElement(node, "tag")
                tag.set("k", k)
                tag.set("v", v)

        # ── way ──
        for wid, way in self.ways.items():
            w_elem = ET.SubElement(root, "way")
            w_elem.set("id", str(-wid))
            w_elem.set("visible", "true")
            w_elem.set("version", "1")

            for pid in way["point_ids"]:
                nd = ET.SubElement(w_elem, "nd")
                nd.set("ref", str(-pid))

            for k, v in way["tags"].items():
                tag = ET.SubElement(w_elem, "tag")
                tag.set("k", k)
                tag.set("v", str(v))

        # ── relation (多 way member 同 role) ──
        for rid, rel in self.relations.items():
            r_elem = ET.SubElement(root, "relation")
            r_elem.set("id", str(-rid))
            r_elem.set("visible", "true")
            r_elem.set("version", "1")

            for lwid in rel.get("left_way_ids", []):
                m = ET.SubElement(r_elem, "member")
                m.set("type", "way")
                m.set("ref", str(-lwid))
                m.set("role", "left")

            for rwid in rel.get("right_way_ids", []):
                m = ET.SubElement(r_elem, "member")
                m.set("type", "way")
                m.set("ref", str(-rwid))
                m.set("role", "right")

            for k, v in rel["tags"].items():
                tag = ET.SubElement(r_elem, "tag")
                tag.set("k", k)
                tag.set("v", str(v))

        # ── 格式化输出 ──
        rough_string = ET.tostring(root, encoding="unicode")
        parsed = minidom.parseString(rough_string)
        pretty_xml = parsed.toprettyxml(indent="  ", encoding="UTF-8")

        with open(output_path, "wb") as f:
            f.write(pretty_xml)

        n_nodes = len(self.point_pool)
        n_ways = len(self.ways)
        n_rels = len(self.relations)
        file_size = output_path.stat().st_size
        print(f"  写入完成:")
        print(f"    节点 (node):     {n_nodes}")
        print(f"    边界线 (way):    {n_ways}")
        print(f"    车道 (relation): {n_rels}")
        print(f"    文件大小:        {file_size / 1024:.1f} KB")

    # ─────────────────────────────────────────
    # 写出摘要 JSON
    # ─────────────────────────────────────────

    def write_summary(self, output_path):
        """输出地图摘要信息 JSON"""
        output_path = Path(output_path)

        summary = {
            "n_nodes": len(self.point_pool),
            "n_ways": len(self.ways),
            "n_lanelets": len(self.relations),
            "n_segments": len(self._segments),
            "gsd_m": self.gsd_m,
            "image_size": [self.image_h, self.image_w],
            "origin_lat": self.origin_lat,
            "origin_lon": self.origin_lon,
            "dp_epsilon_m": self.dp_epsilon,
            "point_merge_tol_m": self.point_merge_tol,
            "lanelets": [],
            "ways": [],
        }

        for rid, rel in self.relations.items():
            summary["lanelets"].append({
                "id": -rid,
                "label": rel.get("_label", ""),
                "subtype": rel["tags"].get("subtype", ""),
                "segment_range": rel.get("_segment_range"),
                "left_way_ids": [(-x) for x in rel.get("left_way_ids", [])],
                "right_way_ids": [(-x) for x in rel.get("right_way_ids", [])],
                "preceding": [(-x) for x in rel.get("preceding", [])],
                "succeeding": [(-x) for x in rel.get("succeeding", [])],
                "adjacentLeft": [(-x) for x in rel.get("adjacentLeft", [])],
                "adjacentRight": [(-x) for x in rel.get("adjacentRight", [])],
            })

        for wid, way in self.ways.items():
            summary["ways"].append({
                "id": -wid,
                "n_points": len(way["point_ids"]),
                "tags": way["tags"],
            })

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"  摘要: {output_path}")

    # ─────────────────────────────────────────
    # Phase 10: 叠加可视化 (从 .osm 文件读取)
    # ─────────────────────────────────────────

    def overlay_from_osm(self, osm_path, base_image_path, output_path,
                         line_thickness=2, origin_lat=0.0, origin_lon=0.0,
                         gsd_m=0.0269, image_h=None):
        """
        从生成的 .osm 文件读取数据并叠加到底图上

        Args:
            osm_path: Lanelet2 .osm 文件路径
            base_image_path: 底图路径
            output_path: 输出叠加图片路径
            line_thickness: 线宽 (像素)
            origin_lat: WGS84 原点纬度
            origin_lon: WGS84 原点经度
            gsd_m: 地面采样距离 (米/像素)
            image_h: 图像高度 (如为 None 则自动获取)
        """
        osm_path = Path(osm_path)
        base_image_path = Path(base_image_path)
        output_path = Path(output_path)

        if not osm_path.exists():
            print(f"  [warn] OSM 文件不存在: {osm_path}")
            return

        if not base_image_path.exists():
            print(f"  [warn] 底图不存在: {base_image_path}")
            return

        print(f"\n[Phase 10] 叠加可视化 (从 OSM)")
        print(f"  OSM: {osm_path}")
        print(f"  底图: {base_image_path}")

        # 读取底图
        base_img = cv2.imread(str(base_image_path), cv2.IMREAD_COLOR)
        if base_img is None:
            print(f"  [error] 无法读取底图")
            return

        img_h, img_w = base_img.shape[:2]
        if image_h is None:
            image_h = img_h
        print(f"  底图尺寸: {img_w}x{img_h}")

        # ── 解析 OSM 文件 ──
        tree = ET.parse(osm_path)
        root = tree.getroot()

        # 读取所有 node (带 local_x, local_y)
        nodes = {}
        for node in root.findall("node"):
            nid = int(node.get("id"))
            local_x = None
            local_y = None
            for tag in node.findall("tag"):
                if tag.get("k") == "local_x":
                    local_x = float(tag.get("v"))
                elif tag.get("k") == "local_y":
                    local_y = float(tag.get("v"))
            if local_x is not None and local_y is not None:
                nodes[nid] = (local_x, local_y)

        print(f"  解析节点: {len(nodes)} 个")

        # 读取所有 way 及其 tags
        ways = {}
        for way in root.findall("way"):
            wid = int(way.get("id"))
            point_refs = [int(nd.get("ref")) for nd in way.findall("nd")]
            tags = {}
            for tag in way.findall("tag"):
                tags[tag.get("k")] = tag.get("v")
            ways[wid] = {
                "point_refs": point_refs,
                "tags": tags,
            }

        print(f"  解析 way: {len(ways)} 条")

        # 读取所有 relation (lanelet)
        relations = []
        for rel in root.findall("relation"):
            rid = int(rel.get("id"))
            left_ways = []
            right_ways = []
            tags = {}
            for member in rel.findall("member"):
                if member.get("role") == "left":
                    left_ways.append(int(member.get("ref")))
                elif member.get("role") == "right":
                    right_ways.append(int(member.get("ref")))
            for tag in rel.findall("tag"):
                tags[tag.get("k")] = tag.get("v")
            if left_ways and right_ways:
                relations.append({
                    "id": rid,
                    "left_ways": left_ways,
                    "right_ways": right_ways,
                    "tags": tags,
                })

        print(f"  解析 lanelet: {len(relations)} 个")

        # 颜色映射: 不同边界类型用不同颜色
        color_map = {
            ("line_thin", "solid"): (0, 0, 255),      # 红色 - 实线
            ("line_thin", "dashed"): (0, 255, 255),   # 黄色 - 虚线
            ("curbstone", "high"): (255, 0, 0),       # 蓝色 - 路缘
            ("virtual", None): (128, 128, 128),       # 灰色 - 虚拟
        }
        default_color = (0, 255, 0)  # 绿色 - 默认

        def get_way_color(tags):
            way_type = tags.get("type", "")
            subtype = tags.get("subtype", None)
            key = (way_type, subtype)
            if key in color_map:
                return color_map[key]
            # 回退匹配
            if way_type == "curbstone":
                return (255, 0, 0)
            if way_type == "virtual":
                return (128, 128, 128)
            if subtype == "solid":
                return (0, 0, 255)
            if subtype == "dashed":
                return (0, 255, 255)
            return default_color

        # ── 绘制 lanelet 填充 (半透明) ──
        overlay = base_img.copy()
        for rel in relations:
            # 收集所有左边界点
            left_pts = []
            for wid in rel["left_ways"]:
                way = ways.get(wid)
                if way:
                    for ref in way["point_refs"]:
                        if ref in nodes:
                            lx, ly = nodes[ref]
                            px_x = lx / gsd_m
                            px_y = image_h - ly / gsd_m
                            left_pts.append((px_x, px_y))

            # 收集所有右边界点
            right_pts = []
            for wid in rel["right_ways"]:
                way = ways.get(wid)
                if way:
                    for ref in way["point_refs"]:
                        if ref in nodes:
                            lx, ly = nodes[ref]
                            px_x = lx / gsd_m
                            px_y = image_h - ly / gsd_m
                            right_pts.append((px_x, px_y))

            if len(left_pts) >= 2 and len(right_pts) >= 2:
                # 构建多边形: left 正序 + right 逆序
                polygon_pts = []
                for p in left_pts:
                    polygon_pts.append([int(p[0]), int(p[1])])
                for p in reversed(right_pts):
                    polygon_pts.append([int(p[0]), int(p[1])])

                if len(polygon_pts) >= 3:
                    pts_int = np.array(polygon_pts, dtype=np.int32)
                    cv2.fillPoly(overlay, [pts_int], (100, 100, 100))

        # 半透明叠加
        alpha = 0.15
        base_img = cv2.addWeighted(overlay, alpha, base_img, 1 - alpha, 0)

        # ── 绘制所有 way ──
        drawn_ways = 0
        for wid, way in ways.items():
            point_refs = way["point_refs"]
            if len(point_refs) < 2:
                continue

            # 获取像素坐标
            pts_px = []
            for ref in point_refs:
                if ref in nodes:
                    lx, ly = nodes[ref]
                    px_x = lx / gsd_m
                    px_y = image_h - ly / gsd_m
                    pts_px.append((px_x, px_y))

            if len(pts_px) < 2:
                continue

            color = get_way_color(way["tags"])
            pts_int = np.array([[int(p[0]), int(p[1])] for p in pts_px],
                               dtype=np.int32)
            cv2.polylines(base_img, [pts_int], False, color, line_thickness)
            drawn_ways += 1

        print(f"  绘制 way: {drawn_ways} 条")

        # ── 保存 ──
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), base_img)
        print(f"  叠加图已保存: {output_path}")

    def overlay_on_image(self, base_image_path, output_path, line_thickness=2):
        """
        将 Lanelet2 边界线叠加到底图上并输出
        (兼容旧接口，内部调用 overlay_from_osm)
        """
        # 如果已生成 osm 文件，优先从 osm 读取
        osm_path = Path(output_path).parent / "lanelet2_map.osm"
        if osm_path.exists():
            return self.overlay_from_osm(
                osm_path, base_image_path, output_path,
                line_thickness=line_thickness,
                origin_lat=self.origin_lat,
                origin_lon=self.origin_lon,
                gsd_m=self.gsd_m,
                image_h=self.image_h,
            )

        # 否则使用旧的绘制逻辑 (备用)
        base_image_path = Path(base_image_path)
        output_path = Path(output_path)

        if not base_image_path.exists():
            print(f"  [warn] 底图不存在: {base_image_path}")
            return

        print(f"\n[Phase 10] 叠加可视化")
        print(f"  底图: {base_image_path}")

        # 读取底图
        base_img = cv2.imread(str(base_image_path), cv2.IMREAD_COLOR)
        if base_img is None:
            print(f"  [error] 无法读取底图")
            return

        img_h, img_w = base_img.shape[:2]
        print(f"  底图尺寸: {img_w}x{img_h}")

        # 颜色映射: 不同边界类型用不同颜色
        color_map = {
            "solid": (0, 0, 255),        # 红色 - 实线
            "dashed": (0, 255, 255),      # 黄色 - 虚线
            "road_border": (255, 0, 0),   # 蓝色 - 路缘
            "virtual": (128, 128, 128),   # 灰色 - 虚拟
        }
        default_color = (0, 255, 0)       # 绿色 - 默认

        # ── 绘制共享边界 ──
        for sb in self.shared_boundaries_m:
            if sb.get("type") == "cross_direction":
                continue
            pts_px = sb.get("_pts_px", [])
            if len(pts_px) < 2:
                continue
            boundary_type = sb.get("boundary_type", "dashed")
            color = color_map.get(boundary_type, default_color)
            pts_int = np.array([[int(p[0]), int(p[1])] for p in pts_px],
                               dtype=np.int32)
            cv2.polylines(base_img, [pts_int], False, color, line_thickness)

        # ── 绘制所有 unique segment (总是从 pts_m 重新计算) ──
        drawn_seg_ids = set()
        for sid, seg in self._segments.items():
            if sid in drawn_seg_ids:
                continue
            boundary_type = seg.get("type", "solid")
            color = color_map.get(boundary_type, default_color)

            # 从 pts_m 重新计算 pts_px
            pts_m = seg.get("pts_m", [])
            if len(pts_m) < 2:
                continue

            pts_px = []
            for lx, ly in pts_m:
                px_x = lx / self.gsd_m
                px_y = self.image_h - ly / self.gsd_m
                pts_px.append((px_x, px_y))

            pts_int = np.array([[int(p[0]), int(p[1])] for p in pts_px],
                               dtype=np.int32)
            cv2.polylines(base_img, [pts_int], False, color, line_thickness)
            drawn_seg_ids.add(sid)

        # ── 绘制 lanelet 填充 (半透明) ──
        overlay = base_img.copy()
        for ll in self.final_lanelets:
            left_px = ll.get("_left_px", [])
            right_px = ll.get("_right_px", [])
            if len(left_px) < 2 or len(right_px) < 2:
                continue

            # 构建多边形: left 正序 + right 逆序
            polygon_pts = []
            for p in left_px:
                polygon_pts.append([int(p[0]), int(p[1])])
            for p in reversed(right_px):
                polygon_pts.append([int(p[0]), int(p[1])])

            if len(polygon_pts) >= 3:
                pts_int = np.array(polygon_pts, dtype=np.int32)
                cv2.fillPoly(overlay, [pts_int], (100, 100, 100))

        # 半透明叠加
        alpha = 0.15
        base_img = cv2.addWeighted(overlay, alpha, base_img, 1 - alpha, 0)

        # ── 保存 ──
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), base_img)
        print(f"  叠加图已保存: {output_path}")

    # ─────────────────────────────────────────
    # 主入口
    # ─────────────────────────────────────────

    def build(self):
        """执行完整构建流程"""
        # Phase 2: 坐标转换
        self._convert_coords()

        # Phase 3: 分配共享边界
        self._assign_shared_boundaries()

        # Phase 4: 拆分 mixed 边界为多段
        self._split_mixed_boundaries()

        # Phase 5: 解析合流拓扑 (仅标记 taper)
        self._resolve_merge_topology()

        # Phase 6a: DP 简化所有 segments
        self._simplify_all_segments()

        # Phase 6b2: 匝道端点自动连接 (修订版)
        self._auto_connect_ramp_endpoints()

        # Phase 6b: taper 闭合
        self._apply_taper_closure()

        # Phase 6c: 全局点池注册
        self._register_point_pool()

        # Phase 7: 构建 Linestring (way)
        self._build_linestrings()

        # Phase 8: 构建 Lanelet (relation) + 拓扑
        self._build_lanelets()

    def run(self, json_path, output_dir="outputs/map/lanelet2", base_image_path=None):
        """一键运行: 加载 → 构建 → 输出"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 60}")
        print(f"Step 04: 生成 Lanelet2 地图")
        print(f"{'=' * 60}")

        self.load(json_path)
        self.build()
        self.write_osm(output_dir / "lanelet2_map.osm")
        self.write_summary(output_dir / "lanelet2_summary.json")

        # 叠加可视化
        if base_image_path is None:
            base_image_path = Path("data/orthomosaic_utm.tif")
        self.overlay_on_image(base_image_path, output_dir / "lanelet2_overlay.png")

        print(f"\n{'=' * 60}")
        print(f"完成! 输出目录: {output_dir}")
        print(f"{'=' * 60}")

        return str(output_dir / "lanelet2_map.osm")


# ════════════════════════════════════════════════════════════
# 外部调用入口
# ════════════════════════════════════════════════════════════

def generate_lanelet2_map(json_path,
                          output_dir="outputs/map/lanelet2",
                          dp_epsilon=0.05,
                          point_merge_tol=0.02,
                          origin_lat=0.0,
                          origin_lon=0.0,
                          base_image_path=None):
    """从 step03 的 all_lanes.json 生成 Lanelet2 地图"""
    builder = Lanelet2Builder(
        dp_epsilon=dp_epsilon,
        point_merge_tol=point_merge_tol,
        origin_lat=origin_lat,
        origin_lon=origin_lon,
    )
    return builder.run(json_path, output_dir, base_image_path)


# ════════════════════════════════════════════════════════════
# CLI 入口
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Step 04: 从车道检测结果生成 Lanelet2 地图")
    parser.add_argument("--input", default="outputs/map/lane_detect/all_lanes.json",
                        help="step03 输出的 all_lanes.json 路径")
    parser.add_argument("--output", default="outputs/map/lanelet2",
                        help="输出目录")
    parser.add_argument("--dp-epsilon", type=float, default=0.05,
                        help="Douglas-Peucker 容差 (米)")
    parser.add_argument("--merge-tol", type=float, default=0.02,
                        help="点合并容差 (米)")
    parser.add_argument("--origin-lat", type=float, default=0.0,
                        help="WGS84 原点纬度")
    parser.add_argument("--origin-lon", type=float, default=0.0,
                        help="WGS84 原点经度")
    parser.add_argument("--base-image", default="data/orthomosaic_utm.tif",
                        help="叠加可视化的底图路径 (默认: data/orthomosaic_utm.tif)")

    args = parser.parse_args()

    generate_lanelet2_map(
        json_path=args.input,
        output_dir=args.output,
        dp_epsilon=args.dp_epsilon,
        point_merge_tol=args.merge_tol,
        origin_lat=args.origin_lat,
        origin_lon=args.origin_lon,
        base_image_path=args.base_image,
    )
# src/map/step05_point_density_standardize.py
"""
Step 05: 点密度标准化

输入: outputs/map/lanelet2/lanelet2_map.osm
输出: outputs/map/lanelet2/lanelet2_map_standardized.osm
      outputs/map/lanelet2/lanelet2_standardized_overlay.png

功能:
  1. 解析 OSM XML → nodes, ways, relations
  2. 建立 way → relation 映射
  3. 为每条 Way 确定区域类别和最大目标间距
  4. 自适应重采样 (基于局部曲率)
  5. 生成中心线
  6. 检测并处理三角区 (gore area)
  7. 输出标准化 OSM 和可视化

目标间距规则:
  - 三角区边界: 0.5m
  - taper 段边界: 1.5m
  - 中间线共享 Way: 1.5m
  - 虚拟边界: 2.0m
  - 弯曲段 (R<250m): min(5.0, sqrt(0.4*R))
  - 直线段 (R>=250m): 5.0m
"""

import xml.etree.ElementTree as ET
from xml.dom import minidom
import numpy as np
import cv2
from pathlib import Path
from collections import OrderedDict, defaultdict
from typing import Dict, List, Tuple, Optional, Set


# ════════════════════════════════════════════════════════════
# 常量定义
# ════════════════════════════════════════════════════════════

# 曲率半径阈值 (小于此值为弯曲)
CURVATURE_RADIUS_THRESHOLD = 250.0  # meters

# 弦偏差阈值
CHORD_DEVIATION_THRESHOLD = 0.05  # meters

# 目标间距
TARGET_SPACING = {
    "gore_boundary": 0.5,
    "taper": 1.5,
    "midline": 1.5,
    "virtual": 2.0,
    "default_max": 5.0,
}

# 中心线采样间距
CENTERLINE_SAMPLING_INTERVAL = 1.0  # meters


# ════════════════════════════════════════════════════════════
# 曲率计算
# ════════════════════════════════════════════════════════════

def calculate_curvature_radius(p1: Tuple[float, float],
                               p2: Tuple[float, float],
                               p3: Tuple[float, float]) -> float:
    """
    三点法计算曲率半径 (外接圆半径)

    Parameters
    ----------
    p1, p2, p3 : (x, y)
        三个连续的点

    Returns
    -------
    R : float
        曲率半径 (米), 如果三点共线返回 inf
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3

    # 计算三角形边长
    a = np.hypot(x2 - x3, y2 - y3)
    b = np.hypot(x1 - x3, y1 - y3)
    c = np.hypot(x1 - x2, y1 - y2)

    # 三角形面积 (海伦公式)
    s = (a + b + c) / 2.0
    area_sq = s * (s - a) * (s - b) * (s - c)

    if area_sq <= 1e-12:
        # 三点共线或近乎共线
        return float('inf')

    area = np.sqrt(area_sq)

    # 外接圆半径 R = abc / (4 * area)
    R = (a * b * c) / (4.0 * area)

    return R


def calculate_local_curvature_radius(points: List[Tuple[float, float]],
                                     idx: int) -> float:
    """
    计算某点处的局部曲率半径

    使用滑动窗口: 取当前点前后各一点计算
    """
    n = len(points)
    if n < 3:
        return float('inf')

    # 边界处理
    if idx == 0:
        return calculate_curvature_radius(points[0], points[1], points[2])
    elif idx == n - 1:
        return calculate_curvature_radius(points[n-3], points[n-2], points[n-1])
    else:
        return calculate_curvature_radius(points[idx-1], points[idx], points[idx+1])


def calculate_arc_length(points: List[Tuple[float, float]]) -> List[float]:
    """计算累积弧长"""
    n = len(points)
    if n == 0:
        return []

    arc_lengths = [0.0]
    for i in range(1, n):
        dist = np.hypot(points[i][0] - points[i-1][0],
                       points[i][1] - points[i-1][1])
        arc_lengths.append(arc_lengths[-1] + dist)
    return arc_lengths


# ════════════════════════════════════════════════════════════
# 自适应重采样
# ════════════════════════════════════════════════════════════

def interpolate_point(points: List[Tuple[float, float]],
                      arc_lengths: List[float],
                      target_arc: float) -> Tuple[float, float]:
    """
    在弧长 target_arc 处线性插值得到新点
    """
    if target_arc <= 0:
        return points[0]
    if target_arc >= arc_lengths[-1]:
        return points[-1]

    # 找到 target_arc 所在的区间
    for i in range(len(arc_lengths) - 1):
        if arc_lengths[i] <= target_arc <= arc_lengths[i + 1]:
            seg_len = arc_lengths[i + 1] - arc_lengths[i]
            if seg_len < 1e-12:
                return points[i]
            t = (target_arc - arc_lengths[i]) / seg_len
            x = points[i][0] + t * (points[i + 1][0] - points[i][0])
            y = points[i][1] + t * (points[i + 1][1] - points[i][1])
            return (x, y)

    return points[-1]


def calculate_adaptive_step(curvature_radius: float, max_step: float) -> float:
    """
    根据曲率半径计算自适应采样步长

    step = min(max_step, sqrt(0.4 * R))
    同时保证弦偏差 <= 0.05m
    """
    if curvature_radius < 1e-6 or curvature_radius == float('inf'):
        return max_step

    # 基于曲率的步长
    step = np.sqrt(0.4 * curvature_radius)
    step = min(step, max_step)

    # 弦偏差约束: chord_deviation = R - sqrt(R^2 - (step/2)^2) <= 0.05
    # 简化: step <= 2 * sqrt(2 * R * deviation)
    max_step_chord = 2 * np.sqrt(2 * curvature_radius * CHORD_DEVIATION_THRESHOLD)
    step = min(step, max_step_chord)

    return max(step, 0.1)  # 最小步长 0.1m


def adaptive_resample(points: List[Tuple[float, float]],
                     max_target_spacing: float,
                     way_id: int = 0) -> List[Tuple[float, float]]:
    """
    自适应重采样

    Parameters
    ----------
    points : list of (x, y)
        原始点序列
    max_target_spacing : float
        最大目标间距
    way_id : int
        Way ID (用于日志)

    Returns
    -------
    new_points : list of (x, y)
        重采样后的点序列 (保留首尾端点)
    """
    n = len(points)
    if n < 2:
        return list(points)

    # 计算累积弧长
    arc_lengths = calculate_arc_length(points)
    total_length = arc_lengths[-1]

    if total_length < 0.01:
        return list(points)

    # 新点序列 (始终保留首尾端点)
    new_points = [points[0]]

    current_arc = 0.0
    last_idx = 0

    while current_arc < total_length:
        # 在当前位置找对应的原始点索引
        for i in range(last_idx, len(arc_lengths) - 1):
            if arc_lengths[i] <= current_arc < arc_lengths[i + 1]:
                last_idx = i
                break

        # 计算当前位置的局部曲率半径
        # 使用线性插值找到当前弧长对应的点
        current_pt = interpolate_point(points, arc_lengths, current_arc)

        # 找最近的原始点来计算曲率
        nearest_idx = min(range(len(arc_lengths)),
                         key=lambda i: abs(arc_lengths[i] - current_arc))
        R = calculate_local_curvature_radius(points, nearest_idx)

        # 计算自适应步长
        step = calculate_adaptive_step(R, max_target_spacing)

        # 前进
        next_arc = current_arc + step

        # 检查是否会超过终点
        if next_arc >= total_length:
            break

        # 插值得到新点
        new_pt = interpolate_point(points, arc_lengths, next_arc)
        new_points.append(new_pt)

        current_arc = next_arc

    # 始终添加终点
    if new_points[-1] != points[-1]:
        # 检查最后一个点与终点的距离
        last_dist = np.hypot(new_points[-1][0] - points[-1][0],
                            new_points[-1][1] - points[-1][1])
        if last_dist > 0.01:  # 如果距离大于 1cm，保留终点
            new_points.append(points[-1])
        else:
            new_points[-1] = points[-1]  # 替换为精确终点

    print(f"    Way {way_id}: {n} → {len(new_points)} 点, "
          f"总长 {total_length:.2f}m, 目标间距 {max_target_spacing:.2f}m")

    return new_points


# ════════════════════════════════════════════════════════════
# OSM 解析和构建
# ════════════════════════════════════════════════════════════

class OSMData:
    """OSM 数据结构"""

    def __init__(self):
        self.nodes: Dict[int, Tuple[float, float]] = {}  # id -> (x, y)
        self.ways: Dict[int, Dict] = {}  # id -> {point_refs, tags}
        self.relations: Dict[int, Dict] = {}  # id -> {members, tags}
        self.way_to_relations: Dict[int, List[int]] = defaultdict(list)  # way_id -> [rel_id]

    def parse(self, osm_path: Path):
        """解析 OSM 文件"""
        print(f"\n[Phase 1] 解析 OSM: {osm_path}")

        tree = ET.parse(osm_path)
        root = tree.getroot()

        # 解析节点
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
                self.nodes[nid] = (local_x, local_y)

        print(f"  节点: {len(self.nodes)} 个")

        # 解析 way
        for way in root.findall("way"):
            wid = int(way.get("id"))
            point_refs = [int(nd.get("ref")) for nd in way.findall("nd")]
            tags = {}
            for tag in way.findall("tag"):
                tags[tag.get("k")] = tag.get("v")
            self.ways[wid] = {
                "point_refs": point_refs,
                "tags": tags,
            }

        print(f"  Way: {len(self.ways)} 条")

        # 解析 relation
        for rel in root.findall("relation"):
            rid = int(rel.get("id"))
            members = []
            for member in rel.findall("member"):
                members.append({
                    "type": member.get("type"),
                    "ref": int(member.get("ref")),
                    "role": member.get("role"),
                })
            tags = {}
            for tag in rel.findall("tag"):
                tags[tag.get("k")] = tag.get("v")
            self.relations[rid] = {
                "members": members,
                "tags": tags,
            }

        print(f"  Relation: {len(self.relations)} 个")

        # 建立 way -> relation 映射
        self._build_way_to_relation_map()

    def _build_way_to_relation_map(self):
        """建立 way → relation 映射"""
        for rid, rel in self.relations.items():
            for member in rel.get("members", []):
                if member.get("type") == "way":
                    wid = member.get("ref")
                    self.way_to_relations[wid].append(rid)

    def get_way_points(self, way_id: int) -> List[Tuple[float, float]]:
        """获取 Way 的点坐标序列"""
        way = self.ways.get(way_id)
        if not way:
            return []
        points = []
        for ref in way["point_refs"]:
            if ref in self.nodes:
                points.append(self.nodes[ref])
        return points

    def get_relation_way_ids(self, rid: int, role: str = None) -> List[int]:
        """获取 Relation 中指定 role 的 way IDs"""
        rel = self.relations.get(rid)
        if not rel:
            return []
        way_ids = []
        for member in rel.get("members", []):
            if member.get("type") == "way":
                if role is None or member.get("role") == role:
                    way_ids.append(member.get("ref"))
        return way_ids


# ════════════════════════════════════════════════════════════
# 区域分类和目标间距确定
# ════════════════════════════════════════════════════════════

def determine_way_target_spacing(way_id: int,
                                 way_tags: Dict,
                                 way_to_relations: Dict[int, List[int]],
                                 relations: Dict[int, Dict],
                                 nodes: Dict[int, Tuple[float, float]],
                                 way_points: Dict[int, List[Tuple[float, float]]],
                                 gore_way_ids: Set[int]) -> float:
    """
    确定 Way 的目标间距

    优先级 (从高到低):
    1. 三角区边界: 0.5m
    2. taper 段边界: 1.5m
    3. 中间线共享 Way: 1.5m
    4. 虚拟边界: 2.0m
    5. 弯曲段: min(5.0, sqrt(0.4*R))
    6. 直线段: 5.0m
    """
    # 1. 三角区边界
    if way_id in gore_way_ids:
        return TARGET_SPACING["gore_boundary"]

    # 2. taper 段边界
    rel_ids = way_to_relations.get(way_id, [])
    for rid in rel_ids:
        rel = relations.get(rid)
        if rel and rel.get("tags", {}).get("taper") == "yes":
            return TARGET_SPACING["taper"]

    # 3. 中间线共享 Way (type=dashed 且被多个 relation 共享)
    way_type = way_tags.get("type", "")
    subtype = way_tags.get("subtype", "")
    if subtype == "dashed" and len(rel_ids) >= 2:
        # 检查是否属于 right_branch.right 和 ramp B→C.left
        is_midline = False
        for rid in rel_ids:
            rel = relations.get(rid)
            if not rel:
                continue
            rel_tags = rel.get("tags", {})
            # 检查是否是 ramp 或 right_branch
            for member in rel.get("members", []):
                if member.get("type") == "way" and member.get("ref") == way_id:
                    role = member.get("role", "")
                    # 如果在不同 relation 中有不同 role，可能是中间线
                    # 这里简化处理: dashed + 多个 relation = 可能是中间线
                    is_midline = True
                    break
        if is_midline:
            return TARGET_SPACING["midline"]

    # 4. 虚拟边界
    if way_type == "virtual":
        return TARGET_SPACING["virtual"]

    # 5/6. 根据曲率判断
    points = way_points.get(way_id, [])
    if len(points) >= 3:
        # 计算平均曲率半径
        radii = []
        for i in range(len(points)):
            R = calculate_local_curvature_radius(points, i)
            if R != float('inf') and R > 0:
                radii.append(R)

        if radii:
            avg_R = np.mean(radii)
            if avg_R < CURVATURE_RADIUS_THRESHOLD:
                return calculate_adaptive_step(avg_R, TARGET_SPACING["default_max"])

    return TARGET_SPACING["default_max"]


# ════════════════════════════════════════════════════════════
# 三角区 (Gore Area) 检测
# ════════════════════════════════════════════════════════════

def detect_gore_areas(osm_data: OSMData) -> List[Dict]:
    """
    检测三角区 (人字形导流区)

    识别条件:
    - type=line_thin + subtype=solid
    - 两条 Way 起点相同 + 终点相同

    Returns
    -------
    gore_areas : list of dict
        每个元素包含 {way_ids: [wid1, wid2], node_ids: [start, end]}
    """
    print(f"\n[Phase 2] 检测三角区")

    # 找到所有 type=line_thin + subtype=solid 的 way
    solid_ways = []
    for wid, way in osm_data.ways.items():
        tags = way.get("tags", {})
        if tags.get("type") == "line_thin" and tags.get("subtype") == "solid":
            point_refs = way.get("point_refs", [])
            if len(point_refs) >= 2:
                solid_ways.append(wid)

    print(f"  solid 线: {len(solid_ways)} 条")

    # 检测首尾共享的 way 对
    gore_areas = []
    used_ways = set()

    for i, wid1 in enumerate(solid_ways):
        if wid1 in used_ways:
            continue
        way1 = osm_data.ways[wid1]
        refs1 = way1["point_refs"]
        start1, end1 = refs1[0], refs1[-1]

        for wid2 in solid_ways[i+1:]:
            if wid2 in used_ways:
                continue
            way2 = osm_data.ways[wid2]
            refs2 = way2["point_refs"]
            start2, end2 = refs2[0], refs2[-1]

            # 检查首尾是否相同
            if start1 == start2 and end1 == end2:
                gore_areas.append({
                    "way_ids": [wid1, wid2],
                    "node_ids": [start1, end1],
                })
                used_ways.add(wid1)
                used_ways.add(wid2)
                print(f"  发现三角区: Way {wid1} + {wid2}, "
                      f"节点 [{start1}] → [{end2}]")
                break

    if not gore_areas:
        print("  未检测到三角区")

    return gore_areas


# ════════════════════════════════════════════════════════════
# 中心线生成
# ════════════════════════════════════════════════════════════

def generate_centerline(left_points: List[Tuple[float, float]],
                       right_points: List[Tuple[float, float]],
                       interval: float = CENTERLINE_SAMPLING_INTERVAL
                       ) -> List[Tuple[float, float]]:
    """
    生成中心线

    Parameters
    ----------
    left_points : list of (x, y)
        左边界点序列
    right_points : list of (x, y)
        右边界点序列
    interval : float
        采样间隔 (米)

    Returns
    -------
    centerline : list of (x, y)
        中心线点序列
    """
    if len(left_points) < 2 or len(right_points) < 2:
        return []

    # 计算弧长
    left_arc = calculate_arc_length(left_points)
    right_arc = calculate_arc_length(right_points)

    left_len = left_arc[-1]
    right_len = right_arc[-1]

    if left_len < 0.1 or right_len < 0.1:
        return []

    # 使用较短的总长度
    total_len = min(left_len, right_len)

    # 每隔 interval 采样
    centerline = []
    arc = 0.0
    while arc <= total_len:
        # 在左边界插值
        left_t = arc / left_len if left_len > 0 else 0
        left_t = min(1.0, left_t)
        left_pt = interpolate_by_t(left_points, left_arc, left_t)

        # 在右边界插值
        right_t = arc / right_len if right_len > 0 else 0
        right_t = min(1.0, right_t)
        right_pt = interpolate_by_t(right_points, right_arc, right_t)

        # 取中点
        center_pt = ((left_pt[0] + right_pt[0]) / 2,
                    (left_pt[1] + right_pt[1]) / 2)
        centerline.append(center_pt)

        arc += interval

    return centerline


def interpolate_by_t(points: List[Tuple[float, float]],
                     arc_lengths: List[float],
                     t: float) -> Tuple[float, float]:
    """按参数 t (0~1) 插值"""
    if t <= 0:
        return points[0]
    if t >= 1:
        return points[-1]

    total_len = arc_lengths[-1]
    target_arc = t * total_len
    return interpolate_point(points, arc_lengths, target_arc)


# ════════════════════════════════════════════════════════════
# 点密度标准化处理器
# ════════════════════════════════════════════════════════════

class PointDensityStandardizer:
    """点密度标准化处理器"""

    def __init__(self):
        self.osm_data = OSMData()
        self.gore_areas = []
        self.new_nodes: Dict[int, Tuple[float, float]] = {}
        self.new_ways: Dict[int, Dict] = {}
        self.new_relations: Dict[int, Dict] = {}
        self.centerlines: Dict[int, List[Tuple[float, float]]] = {}  # rel_id -> points

        self._next_node_id = None
        self._next_way_id = None
        self._centerline_way_map: Dict[int, int] = {}  # rel_id -> centerline_way_id

    def load(self, osm_path: Path):
        """加载 OSM 文件"""
        self.osm_data.parse(osm_path)

        # 初始化 ID 分配器
        min_node_id = min(self.osm_data.nodes.keys())
        min_way_id = min(self.osm_data.ways.keys())
        self._next_node_id = min_node_id - 1
        self._next_way_id = min_way_id - 1

        print(f"  初始 ID: node={self._next_node_id}, way={self._next_way_id}")

    def _alloc_node_id(self) -> int:
        """分配新节点 ID"""
        nid = self._next_node_id
        self._next_node_id -= 1
        return nid

    def _alloc_way_id(self) -> int:
        """分配新 Way ID"""
        wid = self._next_way_id
        self._next_way_id -= 1
        return wid

    def detect_gore_areas(self):
        """检测三角区"""
        self.gore_areas = detect_gore_areas(self.osm_data)

    def standardize_ways(self):
        """标准化所有 Way 的点密度"""
        print(f"\n[Phase 3] Way 点密度标准化")

        gore_way_ids = set()
        for gore in self.gore_areas:
            gore_way_ids.update(gore["way_ids"])

        # 预计算所有 way 的点序列
        way_points = {}
        for wid in self.osm_data.ways:
            way_points[wid] = self.osm_data.get_way_points(wid)

        # 处理每条 way
        for wid, way in self.osm_data.ways.items():
            tags = way.get("tags", {})
            points = way_points.get(wid, [])

            if len(points) < 2:
                # 点数不足, 直接复制
                self.new_ways[wid] = dict(way)
                print(f"    Way {wid}: 点数不足 ({len(points)}), 跳过")
                continue

            # 三角区边界不重采样，保持原始点
            if wid in gore_way_ids:
                # 直接使用原始节点
                new_point_refs = list(way["point_refs"])
                for ref in new_point_refs:
                    if ref in self.osm_data.nodes:
                        self.new_nodes[ref] = self.osm_data.nodes[ref]
                self.new_ways[wid] = {
                    "point_refs": new_point_refs,
                    "tags": dict(tags),
                }
                print(f"    Way {wid}: 三角区边界，保持原始 {len(points)} 点 (不重采样)")
                continue

            # 确定目标间距
            target_spacing = determine_way_target_spacing(
                wid, tags,
                self.osm_data.way_to_relations,
                self.osm_data.relations,
                self.osm_data.nodes,
                way_points,
                gore_way_ids
            )

            # 自适应重采样
            new_points = adaptive_resample(points, target_spacing, wid)

            # 注册新节点
            new_point_refs = []
            for pt in new_points:
                nid = self._alloc_node_id()
                self.new_nodes[nid] = pt
                new_point_refs.append(nid)

            # 创建新 way
            self.new_ways[wid] = {
                "point_refs": new_point_refs,
                "tags": dict(tags),
            }

        print(f"  处理完成: {len(self.new_ways)} 条 Way")

    def generate_centerlines(self):
        """为每个 Lanelet 生成中心线，相邻段首尾连接"""
        print(f"\n[Phase 4] 中心线生成 (首尾连接)")

        # 收集三角区 boundary way IDs
        gore_way_ids = set()
        for gore in self.gore_areas:
            gore_way_ids.update(gore["way_ids"])

        # 建立相邻关系映射 (succeeding/preceding)
        adjacent_map = {}  # rid -> {"start": adj_rid, "end": adj_rid}
        for rid, rel in self.osm_data.relations.items():
            tags = rel.get("tags", {})
            if tags.get("type") != "lanelet":
                continue
            preceding = rel.get("preceding", [])
            succeeding = rel.get("succeeding", [])
            adjacent_map[rid] = {
                "start": preceding[0] if preceding else None,
                "end": succeeding[0] if succeeding else None,
            }

        # 存储每个 relation 的边界中心点
        # key: (rid, "start"/"end"), value: (x, y)
        self._boundary_center_points = {}

        # 第一遍：计算所有边界中心点
        for rid, rel in self.osm_data.relations.items():
            tags = rel.get("tags", {})
            if tags.get("type") != "lanelet":
                continue

            left_way_ids = self._get_way_ids_by_role(rel, "left")
            right_way_ids = self._get_way_ids_by_role(rel, "right")

            if not left_way_ids or not right_way_ids:
                continue

            # 起点中心 = 左边界起点和右边界的平均值
            left_start = self._get_way_endpoint(left_way_ids[0], "start")
            right_start = self._get_way_endpoint(right_way_ids[0], "start")
            if left_start and right_start:
                self._boundary_center_points[(rid, "start")] = (
                    (left_start[0] + right_start[0]) / 2,
                    (left_start[1] + right_start[1]) / 2,
                )

            # 终点中心 = 左边界终点和右边界的平均值
            left_end = self._get_way_endpoint(left_way_ids[-1], "end")
            right_end = self._get_way_endpoint(right_way_ids[-1], "end")
            if left_end and right_end:
                self._boundary_center_points[(rid, "end")] = (
                    (left_end[0] + right_end[0]) / 2,
                    (left_end[1] + right_end[1]) / 2,
                )

        # 第二遍：生成中心线，确保首尾连接
        # 按拓扑顺序处理（先处理没有 preceding 的，再按 succeeding 链处理）
        processed_rids = set()
        process_order = []

        # 找出所有没有前驱的 relations（起点）
        start_rids = []
        for rid, rel in self.osm_data.relations.items():
            tags = rel.get("tags", {})
            if tags.get("type") != "lanelet":
                continue
            preceding = rel.get("preceding", [])
            if not preceding:
                start_rids.append(rid)

        # 从起点开始，沿 succeeding 链处理
        for start_rid in start_rids:
            current_rid = start_rid
            while current_rid is not None and current_rid not in processed_rids:
                process_order.append(current_rid)
                processed_rids.add(current_rid)
                # 获取后继
                rel = self.osm_data.relations.get(current_rid)
                if rel:
                    succeeding = rel.get("succeeding", [])
                    current_rid = succeeding[0] if succeeding else None
                else:
                    current_rid = None

        # 处理未被遍历到的 relations
        for rid in self.osm_data.relations:
            tags = self.osm_data.relations[rid].get("tags", {})
            if tags.get("type") == "lanelet" and rid not in processed_rids:
                process_order.append(rid)

        print(f"  处理顺序: {process_order}")

        for rid in process_order:
            rel = self.osm_data.relations[rid]

            # 获取左右边界 way IDs
            left_way_ids = []
            right_way_ids = []
            for member in rel.get("members", []):
                if member.get("type") == "way":
                    if member.get("role") == "left":
                        left_way_ids.append(member.get("ref"))
                    elif member.get("role") == "right":
                        right_way_ids.append(member.get("ref"))

            if not left_way_ids or not right_way_ids:
                continue

            # 收集左右边界所有点
            left_points = []
            left_has_gore = False
            for wid in left_way_ids:
                way = self.new_ways.get(wid)
                if way:
                    if wid in gore_way_ids:
                        left_has_gore = True
                        # 对于三角区边界，只取直线部分（排除折角）
                        straight_points = self._extract_straight_portion(way)
                        for ref in straight_points:
                            if ref in self.new_nodes:
                                left_points.append(self.new_nodes[ref])
                    else:
                        for ref in way["point_refs"]:
                            if ref in self.new_nodes:
                                left_points.append(self.new_nodes[ref])

            right_points = []
            right_has_gore = False
            for wid in right_way_ids:
                way = self.new_ways.get(wid)
                if way:
                    if wid in gore_way_ids:
                        right_has_gore = True
                        # 对于三角区边界，只取直线部分（排除折角）
                        straight_points = self._extract_straight_portion(way)
                        for ref in straight_points:
                            if ref in self.new_nodes:
                                right_points.append(self.new_nodes[ref])
                    else:
                        for ref in way["point_refs"]:
                            if ref in self.new_nodes:
                                right_points.append(self.new_nodes[ref])

            if len(left_points) < 2 or len(right_points) < 2:
                print(f"    Relation {rid}: 点数不足, 跳过")
                continue

            # 生成中心线
            centerline = generate_centerline(left_points, right_points)

            if len(centerline) < 2:
                print(f"    Relation {rid}: 中心线点数不足, 跳过")
                continue

            # 强制首尾端点使用共享的边界中心点
            adj_info = adjacent_map.get(rid, {})

            # 起点：如果有前驱 relation，使用共享点
            start_adj = adj_info.get("start")
            if start_adj is not None:
                shared_start = self._boundary_center_points.get((start_adj, "end"))
                if shared_start:
                    centerline[0] = shared_start
            # 注意：不再强制使用自己计算的起点，保留中心线生成的实际起点

            # 终点：如果有后继 relation，使用共享点
            end_adj = adj_info.get("end")
            if end_adj is not None:
                shared_end = self._boundary_center_points.get((end_adj, "start"))
                if shared_end:
                    centerline[-1] = shared_end

            # 更新边界中心点为实际中心线的端点（供后续 relation 使用）
            self._boundary_center_points[(rid, "start")] = centerline[0]
            self._boundary_center_points[(rid, "end")] = centerline[-1]

            # 注册中心线节点
            centerline_refs = []
            for pt in centerline:
                nid = self._alloc_node_id()
                self.new_nodes[nid] = pt
                centerline_refs.append(nid)

            # 创建中心线 way
            centerline_wid = self._alloc_way_id()
            self.new_ways[centerline_wid] = {
                "point_refs": centerline_refs,
                "tags": {"type": "centerline"},
            }

            # 保存中心线
            self.centerlines[rid] = centerline

            # 记录中心线 way ID，稍后添加到 relation
            if rid not in self._centerline_way_map:
                self._centerline_way_map[rid] = centerline_wid

            gore_note = " (排除三角区折角)" if (left_has_gore or right_has_gore) else ""
            print(f"    Relation {rid}: 中心线 {len(centerline)} 点, way={centerline_wid}{gore_note}")

        # 合并匝道三段中心线为一条完整的中心线
        self._merge_ramp_centerlines()

    def _get_way_ids_by_role(self, rel: Dict, role: str) -> List[int]:
        """获取 relation 中指定 role 的 way IDs"""
        way_ids = []
        for member in rel.get("members", []):
            if member.get("type") == "way" and member.get("role") == role:
                way_ids.append(member.get("ref"))
        return way_ids

    def _get_way_endpoint(self, way_id: int, endpoint: str) -> Optional[Tuple[float, float]]:
        """获取 way 的起点或终点坐标"""
        way = self.new_ways.get(way_id) or self.osm_data.ways.get(way_id)
        if not way:
            return None
        point_refs = way.get("point_refs", [])
        if not point_refs:
            return None

        if endpoint == "start":
            ref = point_refs[0]
        else:
            ref = point_refs[-1]

        if ref in self.new_nodes:
            return self.new_nodes[ref]
        elif ref in self.osm_data.nodes:
            return self.osm_data.nodes[ref]
        return None

    def _merge_ramp_centerlines(self):
        """
        合并匝道三段中心线（start→A, A→B, B→C）为一条完整的中心线

        顺序：start→A → A→B → B→C
        """
        print(f"\n  合并匝道中心线...")

        # 尝试从 summary JSON 读取拓扑信息
        summary_path = Path("outputs/map/lanelet2/lanelet2_summary.json")
        if not summary_path.exists():
            print("    未找到 summary JSON，跳过合并")
            return

        import json
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

        # 找出所有匝道 lanelets
        ramp_lanelets = []
        for ll in summary.get("lanelets", []):
            if ll.get("label") == "ramp":
                ramp_lanelets.append(ll)

        if len(ramp_lanelets) < 2:
            print("    匝道段不足，跳过合并")
            return

        # 按 segment_range 排序: start→A, A→B, B→C
        def segment_order(ll):
            sr = ll.get("segment_range")
            if not sr:
                return 99
            start_order = {"start": 0, "A": 1, "B": 2, "C": 3}
            return start_order.get(sr[0], 99)

        ramp_lanelets.sort(key=segment_order)
        ramp_chain = [ll["id"] for ll in ramp_lanelets]

        print(f"    匝道链: {ramp_chain}")

        # 收集所有中心线点
        merged_points = []
        for rid in ramp_chain:
            if rid in self.centerlines:
                pts = self.centerlines[rid]
                if merged_points:
                    # 跳过第一个点（与前一段的最后一个点重合）
                    merged_points.extend(pts[1:])
                else:
                    merged_points.extend(pts)

        if len(merged_points) < 2:
            print("    合并后点数不足，跳过")
            return

        # 注册合并后的中心线节点
        merged_refs = []
        for pt in merged_points:
            nid = self._alloc_node_id()
            self.new_nodes[nid] = pt
            merged_refs.append(nid)

        # 创建合并后的中心线 way
        merged_wid = self._alloc_way_id()
        self.new_ways[merged_wid] = {
            "point_refs": merged_refs,
            "tags": {"type": "centerline", "subtype": "ramp"},
        }

        # 删除原来的三段中心线 way
        for rid in ramp_chain:
            old_wid = self._centerline_way_map.get(rid)
            if old_wid and old_wid in self.new_ways:
                del self.new_ways[old_wid]

        # 更新 centerline_way_map，所有匝道段都指向合并后的 way
        for rid in ramp_chain:
            self._centerline_way_map[rid] = merged_wid

        # 保存合并后的中心线
        self._merged_ramp_centerline = {
            "way_id": merged_wid,
            "points": merged_points,
            "relations": ramp_chain,
        }

        print(f"    合并完成: {len(ramp_chain)} 段 → 1 条, "
              f"共 {len(merged_points)} 点, way={merged_wid}")

    def _extract_straight_portion(self, way: Dict) -> List[int]:
        """
        从三角区边界 Way 中提取直线部分（排除折角）

        通过检测方向突变来找到折角位置，只返回折角之后的点
        """
        point_refs = way.get("point_refs", [])
        if len(point_refs) < 3:
            return list(point_refs)

        # 获取点坐标
        points = []
        for ref in point_refs:
            if ref in self.new_nodes:
                points.append(self.new_nodes[ref])
            elif ref in self.osm_data.nodes:
                points.append(self.osm_data.nodes[ref])

        if len(points) < 3:
            return list(point_refs)

        # 检测方向突变点
        angle_threshold = np.radians(30)  # 30度阈值

        for i in range(1, len(points) - 1):
            v1 = (points[i][0] - points[i-1][0], points[i][1] - points[i-1][1])
            v2 = (points[i+1][0] - points[i][0], points[i+1][1] - points[i][1])

            mag1 = np.hypot(v1[0], v1[1])
            mag2 = np.hypot(v2[0], v2[1])

            if mag1 < 1e-9 or mag2 < 1e-9:
                continue

            dot = v1[0] * v2[0] + v1[1] * v2[1]
            cos_val = max(-1.0, min(1.0, dot / (mag1 * mag2)))
            angle = np.arccos(cos_val)

            if angle > angle_threshold:
                # 找到折角，返回折角之后的点（包含折角点）
                print(f"      检测到折角在点 {i} (角度 {np.degrees(angle):.1f}°)")
                return list(point_refs[i:])

        # 没有检测到折角，返回全部点
        return list(point_refs)

    def create_gore_areas(self):
        """创建三角区 Area"""
        print(f"\n[Phase 5] 创建三角区 Area")

        for gore in self.gore_areas:
            way_ids = gore["way_ids"]
            if len(way_ids) != 2:
                continue

            wid1, wid2 = way_ids
            way1 = self.new_ways.get(wid1)
            way2 = self.new_ways.get(wid2)

            if not way1 or not way2:
                continue

            # 收集闭合环的点: way1 正序 + way2 逆序
            ring_refs = list(way1["point_refs"])
            way2_refs = list(way2["point_refs"])
            ring_refs.extend(reversed(way2_refs[1:-1]))  # 跳过首尾避免重复

            if len(ring_refs) < 3:
                print(f"    三角区 {wid1}+{wid2}: 点数不足, 跳过")
                continue

            # 创建 Area relation
            area_rid = self._alloc_way_id()  # 复用 way ID 分配器
            self.new_relations[area_rid] = {
                "members": [
                    {"type": "way", "ref": wid1, "role": "outer"},
                    {"type": "way", "ref": wid2, "role": "outer"},
                ],
                "tags": {
                    "type": "area",
                    "subtype": "gore",
                    "access": "no",
                },
            }

            print(f"    三角区 Area: relation={area_rid}, "
                  f"ways=[{wid1}, {wid2}], {len(ring_refs)} 节点")

    def copy_relations(self):
        """复制原有 relations，并添加中心线成员"""
        print(f"\n[Phase 6] 复制 Relations + 添加中心线")

        for rid, rel in self.osm_data.relations.items():
            new_rel = dict(rel)
            members = list(rel.get("members", []))

            # 如果有中心线，添加为 centerline role
            centerline_wid = self._centerline_way_map.get(rid)
            if centerline_wid is not None:
                members.append({
                    "type": "way",
                    "ref": centerline_wid,
                    "role": "centerline",
                })
                print(f"    Relation {rid}: 添加中心线 way={centerline_wid}")

            new_rel["members"] = members
            self.new_relations[rid] = new_rel

        print(f"  处理 {len(self.osm_data.relations)} 个 Relation")

    def write_osm(self, output_path: Path):
        """输出标准化 OSM 文件"""
        print(f"\n[Phase 7] 输出 OSM: {output_path}")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        root = ET.Element("osm")
        root.set("version", "0.6")
        root.set("generator", "step05_point_density_standardize")

        # 写入节点
        for nid, (x, y) in sorted(self.new_nodes.items(), reverse=True):
            node = ET.SubElement(root, "node")
            node.set("id", str(nid))
            node.set("visible", "true")
            node.set("version", "1")
            # lat/lon 使用简化值 (原点为 0,0)
            lat = y / 111319.0
            lon = x / 111319.0
            node.set("lat", f"{lat:.10f}")
            node.set("lon", f"{lon:.10f}")
            for k, v in [("ele", "0.0"), ("local_x", f"{x:.4f}"), ("local_y", f"{y:.4f}")]:
                tag = ET.SubElement(node, "tag")
                tag.set("k", k)
                tag.set("v", v)

        # 写入 way
        for wid, way in sorted(self.new_ways.items(), reverse=True):
            w_elem = ET.SubElement(root, "way")
            w_elem.set("id", str(wid))
            w_elem.set("visible", "true")
            w_elem.set("version", "1")
            for ref in way["point_refs"]:
                nd = ET.SubElement(w_elem, "nd")
                nd.set("ref", str(ref))
            for k, v in way["tags"].items():
                tag = ET.SubElement(w_elem, "tag")
                tag.set("k", k)
                tag.set("v", str(v))

        # 写入 relation
        for rid, rel in sorted(self.new_relations.items(), reverse=True):
            r_elem = ET.SubElement(root, "relation")
            r_elem.set("id", str(rid))
            r_elem.set("visible", "true")
            r_elem.set("version", "1")
            for member in rel.get("members", []):
                m = ET.SubElement(r_elem, "member")
                m.set("type", member.get("type", "way"))
                m.set("ref", str(member.get("ref")))
                m.set("role", member.get("role", ""))
            for k, v in rel.get("tags", {}).items():
                tag = ET.SubElement(r_elem, "tag")
                tag.set("k", k)
                tag.set("v", str(v))

        # 格式化输出
        rough_string = ET.tostring(root, encoding="unicode")
        parsed = minidom.parseString(rough_string)
        pretty_xml = parsed.toprettyxml(indent="  ", encoding="UTF-8")

        with open(output_path, "wb") as f:
            f.write(pretty_xml)

        print(f"  写入完成:")
        print(f"    节点: {len(self.new_nodes)}")
        print(f"    Way: {len(self.new_ways)}")
        print(f"    Relation: {len(self.new_relations)}")

    def generate_overlay(self, osm_path: Path, base_image_path: Path,
                        output_path: Path, gsd_m: float = 0.0269):
        """生成可视化叠加图"""
        print(f"\n[Phase 8] 生成叠加图")

        if not base_image_path.exists():
            print(f"  [warn] 底图不存在: {base_image_path}")
            return

        # 从 summary JSON 读取 image_h 和 gsd_m
        summary_path = Path("outputs/map/lanelet2/lanelet2_summary.json")
        image_h = None
        if summary_path.exists():
            import json
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
                image_h = summary.get("image_size", [None, None])[1]
                gsd_m = summary.get("gsd_m", gsd_m)

        if image_h is None:
            image_h = 1000  # 默认值

        # 读取底图
        base_img = cv2.imread(str(base_image_path), cv2.IMREAD_COLOR)
        if base_img is None:
            print(f"  [error] 无法读取底图")
            return

        img_h, img_w = base_img.shape[:2]
        print(f"  底图尺寸: {img_w}x{img_h}, 坐标系 image_h={image_h}")

        # 检查节点坐标范围
        if self.new_nodes:
            xs = [p[0] for p in self.new_nodes.values()]
            ys = [p[1] for p in self.new_nodes.values()]
            print(f"  节点坐标范围: X=[{min(xs):.1f}, {max(xs):.1f}], Y=[{min(ys):.1f}, {max(ys):.1f}]")
            print(f"  像素范围 (GSD={gsd_m}): X=[{min(xs)/gsd_m:.0f}, {max(xs)/gsd_m:.0f}], Y=[{image_h-max(ys)/gsd_m:.0f}, {image_h-min(ys)/gsd_m:.0f}]")
        else:
            print(f"  [warn] new_nodes 为空!")

        # 颜色映射
        color_map = {
            ("line_thin", "solid"): (0, 0, 255),      # 红色 - 实线
            ("line_thin", "dashed"): (0, 255, 255),   # 黄色 - 虚线
            ("curbstone", "high"): (255, 0, 0),       # 蓝色 - 路缘
            ("virtual", None): (128, 128, 128),       # 灰色 - 虚拟
            ("centerline", None): (0, 255, 0),        # 绿色 - 中心线
        }
        default_color = (255, 255, 255)  # 白色

        def get_color(tags):
            way_type = tags.get("type", "")
            subtype = tags.get("subtype", None)
            key = (way_type, subtype)
            if key in color_map:
                return color_map[key]
            if way_type in ["curbstone", "virtual", "centerline"]:
                return color_map.get((way_type, None), default_color)
            if subtype in ["solid", "dashed"]:
                return color_map.get(("line_thin", subtype), default_color)
            return default_color

        # 绘制所有 way
        for wid, way in self.new_ways.items():
            point_refs = way.get("point_refs", [])
            if len(point_refs) < 2:
                continue

            pts_px = []
            for ref in point_refs:
                if ref in self.new_nodes:
                    x, y = self.new_nodes[ref]
                    px_x = x / gsd_m
                    px_y = image_h - y / gsd_m
                    pts_px.append((int(px_x), int(px_y)))

            if len(pts_px) < 2:
                continue

            color = get_color(way.get("tags", {}))
            pts_int = np.array(pts_px, dtype=np.int32)
            cv2.polylines(base_img, [pts_int], False, color, 2)

        # 保存
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), base_img)
        print(f"  叠加图已保存: {output_path}")

    def run(self, input_path: Path, output_dir: Path,
            base_image_path: Path = None, gsd_m: float = 0.0269):
        """执行完整流程"""
        print(f"\n{'='*60}")
        print(f"Step 05: 点密度标准化")
        print(f"{'='*60}")

        # Phase 1: 加载
        self.load(input_path)

        # Phase 2: 检测三角区
        self.detect_gore_areas()

        # Phase 3: 标准化 Way
        self.standardize_ways()

        # Phase 4: 生成中心线
        self.generate_centerlines()

        # Phase 5: 创建三角区 Area
        self.create_gore_areas()

        # Phase 6: 复制 Relations
        self.copy_relations()

        # Phase 7: 输出 OSM
        output_osm = output_dir / "lanelet2_map_standardized.osm"
        self.write_osm(output_osm)

        # Phase 8: 生成叠加图
        if base_image_path:
            output_overlay = output_dir / "lanelet2_standardized_overlay.png"
            self.generate_overlay(output_osm, base_image_path, output_overlay, gsd_m)

        print(f"\n{'='*60}")
        print(f"完成! 输出目录: {output_dir}")
        print(f"{'='*60}")

        return str(output_osm)


# ════════════════════════════════════════════════════════════
# CLI 入口
# ════════════════════════════════════════════════════════════

def standardize_point_density(input_path: str,
                             output_dir: str = "outputs/map/lanelet2",
                             base_image_path: str = None,
                             gsd_m: float = 0.0269):
    """点密度标准化主入口"""
    standardizer = PointDensityStandardizer()
    return standardizer.run(
        Path(input_path),
        Path(output_dir),
        Path(base_image_path) if base_image_path else None,
        gsd_m
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Step 05: Lanelet2 地图点密度标准化")
    parser.add_argument("--input", default="outputs/map/lanelet2/lanelet2_map.osm",
                       help="输入 OSM 文件路径")
    parser.add_argument("--output", default="outputs/map/lanelet2",
                       help="输出目录")
    parser.add_argument("--base-image", default="data/orthomosaic_utm.tif",
                       help="叠加可视化的底图路径")
    parser.add_argument("--gsd", type=float, default=0.0269,
                       help="地面采样距离 (米/像素)")

    args = parser.parse_args()

    standardize_point_density(
        input_path=args.input,
        output_dir=args.output,
        base_image_path=args.base_image,
        gsd_m=args.gsd
    )

# src/map/step02_tools.py
"""
五个编辑工具:
  1. ArrowRegionTool  - 多边形圈选箭头区域
  2. BridgeTool       - 多边形填充掩码
  3. SupplementTool   - 两点连直线补充标线
  4. EraseTool        - 多边形擦除
  5. DirectionLineTool - 画方向折线 (v2: 支持合流节点标记)
"""

import numpy as np
import cv2
from PyQt5.QtCore import Qt


def _local_line_width(mask, x, y, max_search=30):
    """
    估算 mask 中 (x, y) 附近的标线宽度 (像素)。

    分别沿水平和垂直方向测量连续白色像素宽度，
    取较小值作为标线的实际宽度。

    Parameters
    ----------
    mask       : (H, W) uint8
    x, y       : int, 像素坐标
    max_search : int, 最大搜索半径

    Returns
    -------
    width : int, 估算的标线宽度 (0 = 该点不在标线上)
    """
    h, w = mask.shape
    if not (0 <= x < w and 0 <= y < h):
        return 0
    if mask[y, x] == 0:
        return 0

    # 水平方向
    left = x
    while left > max(0, x - max_search) and mask[y, left] > 0:
        left -= 1
    right = x
    while right < min(w - 1, x + max_search) and mask[y, right] > 0:
        right += 1
    h_width = right - left

    # 垂直方向
    top = y
    while top > max(0, y - max_search) and mask[top, x] > 0:
        top -= 1
    bottom = y
    while bottom < min(h - 1, y + max_search) and mask[bottom, x] > 0:
        bottom += 1
    v_width = bottom - top

    # 标线宽度 = 两个方向中较小的那个
    return min(h_width, v_width)


class BaseTool:
    """工具基类。"""

    name = "base"

    def __init__(self, editor):
        self.editor = editor

    def on_press(self, x, y, button):
        pass

    def on_move(self, x, y):
        pass

    def on_release(self, x, y, button):
        pass

    def on_double_click(self, x, y, button):
        pass

    def on_key(self, key):
        pass

    def activate(self):
        pass

    def deactivate(self):
        pass

    def _in_bounds(self, x, y):
        h, w = self.editor.current_mask.shape
        return 0 <= int(x) < w and 0 <= int(y) < h


# ════════════════════════════════════════════════════════════
# 工具 1: 圈选箭头区域
# ════════════════════════════════════════════════════════════

class ArrowRegionTool(BaseTool):
    """
    多边形圈选箭头区域。

    操作:
      左键点击 → 添加顶点
      双击 / Enter → 闭合并确认
      Escape → 取消
    """
    name = "arrow_region"

    def __init__(self, editor):
        super().__init__(editor)
        self._vertices = []

    def activate(self):
        self._vertices = []
        self.editor.set_status(
            "箭头圈选: 左键添加顶点, 双击/Enter 闭合, Esc 取消"
        )

    def deactivate(self):
        self._vertices = []
        self.editor.refresh_annotations()

    def on_press(self, x, y, button):
        if button == Qt.LeftButton and self._in_bounds(x, y):
            self._vertices.append([int(x), int(y)])
            self.editor.refresh_annotations(
                temp_polygon=self._vertices
            )
            self.editor.set_status(
                f"箭头圈选: {len(self._vertices)} 个顶点, "
                f"双击/Enter 闭合"
            )

    def on_move(self, x, y):
        if self._vertices:
            self.editor.refresh_annotations(
                temp_polygon=self._vertices,
                temp_cursor=[int(x), int(y)]
            )

    def on_double_click(self, x, y, button):
        if button == Qt.LeftButton:
            self._close_polygon()

    def on_key(self, key):
        if key == Qt.Key_Return or key == Qt.Key_Enter:
            self._close_polygon()
        elif key == Qt.Key_Escape:
            self._vertices = []
            self.editor.refresh_annotations()
            self.editor.set_status("箭头圈选: 已取消")

    def _close_polygon(self):
        if len(self._vertices) < 3:
            self.editor.set_status("箭头圈选: 至少需要 3 个顶点")
            return

        polygon = self._vertices.copy()
        self.editor.session.add_operation(
            "arrow_region", polygon=polygon
        )
        self._vertices = []
        self.editor.apply_all_operations()
        self.editor.set_status(
            f"箭头圈选: 已添加 ({len(polygon)} 顶点)"
        )


# ════════════════════════════════════════════════════════════
# 工具 2: 多边形填充掩码
# ════════════════════════════════════════════════════════════

class BridgeTool(BaseTool):
    """
    多边形填充掩码 — 用于桥接断口或补充大面积标线。

    操作:
      左键点击 → 添加多边形顶点
      双击 / Enter → 闭合多边形, 内部填充为白色
      Escape → 取消
    """
    name = "bridge"

    def __init__(self, editor):
        super().__init__(editor)
        self._vertices = []

    def activate(self):
        self._vertices = []
        self.editor.set_status(
            "多边形填充: 左键添加顶点, 双击/Enter 闭合填充, Esc 取消"
        )

    def deactivate(self):
        self._vertices = []
        self.editor.refresh_annotations()

    def on_press(self, x, y, button):
        if button == Qt.LeftButton and self._in_bounds(x, y):
            self._vertices.append([int(x), int(y)])
            self.editor.refresh_annotations(
                temp_bridge_polygon=self._vertices
            )
            self.editor.set_status(
                f"多边形填充: {len(self._vertices)} 个顶点, "
                f"双击/Enter 闭合填充"
            )

    def on_move(self, x, y):
        if self._vertices:
            self.editor.refresh_annotations(
                temp_bridge_polygon=self._vertices,
                temp_cursor=[int(x), int(y)]
            )

    def on_double_click(self, x, y, button):
        if button == Qt.LeftButton:
            self._close_and_fill()

    def on_key(self, key):
        if key == Qt.Key_Return or key == Qt.Key_Enter:
            self._close_and_fill()
        elif key == Qt.Key_Escape:
            self._vertices = []
            self.editor.refresh_annotations()
            self.editor.set_status("多边形填充: 已取消")

    def _close_and_fill(self):
        if len(self._vertices) < 3:
            self.editor.set_status("多边形填充: 至少需要 3 个顶点")
            return

        polygon = self._vertices.copy()
        self.editor.session.add_operation(
            "bridge", polygon=polygon
        )
        self._vertices = []
        self.editor.apply_all_operations()

        temp = np.zeros(self.editor.current_mask.shape, dtype=np.uint8)
        pts = np.array(polygon, dtype=np.int32)
        cv2.fillPoly(temp, [pts], 255)
        n_filled = (temp > 0).sum()

        self.editor.set_status(
            f"多边形填充: 已填充 ({len(polygon)} 顶点, "
            f"{n_filled:,} px)"
        )


# ════════════════════════════════════════════════════════════
# 工具 3: 两点连直线
# ════════════════════════════════════════════════════════════

class SupplementTool(BaseTool):
    """
    两点连直线补充标线。

    操作:
      左键点击第 1 个点 → 显示起点
      左键点击第 2 个点 → 画直线连接
      +/- 键 → 调节线宽
      Escape → 取消当前起点
    """
    name = "supplement"

    def __init__(self, editor):
        super().__init__(editor)
        self._pt1 = None
        self.line_width = 6

    def activate(self):
        self._pt1 = None
        self.editor.set_status(
            f"补充标线: 左键点击起点, +/- 调线宽  "
            f"(当前 {self.line_width}px)"
        )

    def deactivate(self):
        self._pt1 = None
        self.editor.refresh_annotations()

    def on_press(self, x, y, button):
        if button != Qt.LeftButton or not self._in_bounds(x, y):
            return

        ix, iy = int(x), int(y)

        if self._pt1 is None:
            self._pt1 = [ix, iy]
            self.editor.refresh_annotations(
                supplement_start=self._pt1
            )
            self.editor.set_status(
                f"补充标线: 起点 ({ix}, {iy}), "
                f"点击终点  线宽={self.line_width}px"
            )
        else:
            pt2 = [ix, iy]
            width = self._decide_width(self._pt1, pt2)

            self.editor.session.add_operation(
                "supplement",
                pt1=self._pt1,
                pt2=pt2,
                width=width,
            )
            self._pt1 = None
            self.editor.apply_all_operations()
            self.editor.set_status(
                f"补充标线: 已连接, 线宽={width}px"
            )

    def on_move(self, x, y):
        if self._pt1 is not None:
            self.editor.refresh_annotations(
                supplement_start=self._pt1,
                supplement_cursor=[int(x), int(y)],
                supplement_width=self.line_width,
            )

    def on_key(self, key):
        if key == Qt.Key_Plus or key == Qt.Key_Equal:
            self.line_width = min(self.line_width + 1, 50)
            self.editor.set_status(
                f"补充标线: 线宽 {self.line_width}px"
            )
        elif key == Qt.Key_Minus:
            self.line_width = max(self.line_width - 1, 1)
            self.editor.set_status(
                f"补充标线: 线宽 {self.line_width}px"
            )
        elif key == Qt.Key_Escape:
            self._pt1 = None
            self.editor.refresh_annotations()
            self.editor.set_status("补充标线: 已取消起点")

    def _decide_width(self, pt1, pt2):
        mask = self.editor.current_mask
        widths = []
        for pt in [pt1, pt2]:
            w = _local_line_width(mask, pt[0], pt[1])
            if w > 0:
                widths.append(w)
        if widths:
            return max(int(np.mean(widths)), 2)
        return self.line_width


# ════════════════════════════════════════════════════════════
# 工具 4: 多边形擦除
# ════════════════════════════════════════════════════════════

class EraseTool(BaseTool):
    """
    多边形擦除 — 框选区域清除 Mask。

    操作:
      左键点击 → 添加多边形顶点
      双击 / Enter → 闭合多边形, 内部清除为黑色 (从 Mask 删除)
      Escape → 取消当前多边形
    """
    name = "erase"

    def __init__(self, editor):
        super().__init__(editor)
        self._vertices = []
        self.eraser_radius = 10

    def activate(self):
        self._vertices = []
        self.editor.set_status(
            "多边形擦除: 左键添加顶点, 双击/Enter 闭合擦除, Esc 取消"
        )

    def deactivate(self):
        self._vertices = []
        self.editor.refresh_annotations()

    def on_press(self, x, y, button):
        if button == Qt.LeftButton and self._in_bounds(x, y):
            self._vertices.append([int(x), int(y)])
            self.editor.refresh_annotations(
                temp_erase_polygon=self._vertices
            )
            self.editor.set_status(
                f"多边形擦除: {len(self._vertices)} 个顶点, "
                f"双击/Enter 闭合擦除"
            )

    def on_move(self, x, y):
        if self._vertices:
            self.editor.refresh_annotations(
                temp_erase_polygon=self._vertices,
                temp_cursor=[int(x), int(y)]
            )

    def on_double_click(self, x, y, button):
        if button == Qt.LeftButton:
            self._close_and_erase()

    def on_key(self, key):
        if key == Qt.Key_Return or key == Qt.Key_Enter:
            self._close_and_erase()
        elif key == Qt.Key_Escape:
            self._vertices = []
            self.editor.refresh_annotations()
            self.editor.set_status("多边形擦除: 已取消")

    def _close_and_erase(self):
        if len(self._vertices) < 3:
            self.editor.set_status("多边形擦除: 至少需要 3 个顶点")
            return

        polygon = self._vertices.copy()
        self.editor.session.add_operation(
            "erase", polygon=polygon
        )
        self._vertices = []
        self.editor.apply_all_operations()

        temp = np.zeros(self.editor.current_mask.shape, dtype=np.uint8)
        pts = np.array(polygon, dtype=np.int32)
        cv2.fillPoly(temp, [pts], 255)
        n_erased = (temp > 0).sum()

        self.editor.set_status(
            f"多边形擦除: 已清除 ({len(polygon)} 顶点, "
            f"{n_erased:,} px)"
        )


# ════════════════════════════════════════════════════════════
# 工具 5: 画方向线 (多点折线版, v2: 支持合流节点)
# ════════════════════════════════════════════════════════════

class DirectionLineTool(BaseTool):
    """
    画方向折线 — 定义道路行车方向。

    v2 新增: 对 ramp 标签支持三阶段合流节点标记 (A/B/C)

    操作 (普通模式):
      左键点击 → 依次添加折线顶点 (沿道路走向)
      双击 / Enter → 结束折线, 弹出标签选择
      Escape → 取消当前折线

    操作 (节点标记模式, 仅 ramp):
      折线完成并选择 ramp 标签后自动进入
      左键点击 → 标记当前节点 (按 A→B→C 顺序)
      Enter → 确认全部节点
      Escape → 跳过节点标记, 保存无节点的折线

    折线约定:
      第一个点 = 上游端 (行车起点方向)
      最后一个点 = 下游端 (行车终点方向)
      起点→终点 = 正向行驶方向

    输出数据:
      points: [[x1,y1], [x2,y2], ..., [xN,yN]]  折线顶点
      segments: [
          {"pt1":[x1,y1], "pt2":[x2,y2], "angle_deg": float, "length_px": float},
          ...
      ]
      avg_angle_deg: float   加权平均方向角 (以段长度加权)
      merge_nodes: {         (仅 ramp)
          "A": {"point_index": int, "coords": [x, y]},
          "B": {"point_index": int, "coords": [x, y]},
          "C": {"point_index": int, "coords": [x, y]},
      }
      lanelet_segments: [...]  (仅 ramp, 自动生成)
    """
    name = "direction_line"

    LABELS = ["mainline", "left_branch", "right_branch", "ramp"]
    LABEL_NAMES = {
        "mainline":     "主路",
        "left_branch":  "左分支",
        "right_branch": "右分支",
        "ramp":         "匝道",
    }
    LABEL_COLORS_BGRA = {
        "mainline":     (255, 255, 255, 220),
        "left_branch":  (255, 150,   0, 220),
        "right_branch": (0,     0, 255, 220),
        "ramp":         (0,   200, 200, 220),
    }

    # 节点标记模式的顺序和提示
    _NODE_SEQUENCE = ["A", "B", "C"]
    _NODE_PROMPTS = {
        "A": "点击标记 Point A (物理鼻端): 匝道物理隔离结束位置",
        "B": "点击标记 Point B (实线结束点): 加速车道实线变虚线位置",
        "C": "点击标记 Point C (汇合消失点): 车道完全汇入主线位置",
    }

    def __init__(self, editor):
        super().__init__(editor)
        self._vertices = []
        self._current_label_idx = 0
        # 节点标记模式
        self._seg_mode = False      # 是否在节点标记模式
        self._seg_node_idx = 0      # 当前标记到第几个节点
        self._merge_nodes = {}      # {"A": {...}, "B": {...}, "C": {...}}
        self._pending_points = None # 暂存折线点
        self._pending_segments = None
        self._pending_label = None
        self._pending_avg_angle = 0
        self._pending_overall_angle = 0

    def activate(self):
        self._vertices = []
        self._seg_mode = False
        self._merge_nodes = {}
        self.editor.set_status(
            "方向折线: 左键沿道路依次点击, 双击/Enter 结束, Esc 取消"
        )

    def deactivate(self):
        self._vertices = []
        self._seg_mode = False
        self._merge_nodes = {}
        self.editor.refresh_annotations()

    def on_press(self, x, y, button):
        if button != Qt.LeftButton or not self._in_bounds(x, y):
            return

        if self._seg_mode:
            # 节点标记模式: 标记当前节点
            self._mark_node(int(x), int(y))
            return

        # 普通绘制模式
        self._vertices.append([int(x), int(y)])
        self.editor.refresh_annotations(
            temp_direction_polyline=self._vertices
        )
        self.editor.set_status(
            f"方向折线: {len(self._vertices)} 个点, "
            f"双击/Enter 结束"
        )

    def on_move(self, x, y):
        if self._seg_mode:
            # 节点标记模式: 显示折线 + 已标记节点 + 光标
            self.editor.refresh_annotations(
                temp_direction_polyline=self._pending_points,
                temp_cursor=[int(x), int(y)],
                temp_merge_nodes=self._merge_nodes,
            )
            return

        if self._vertices:
            self.editor.refresh_annotations(
                temp_direction_polyline=self._vertices,
                temp_cursor=[int(x), int(y)]
            )

    def on_double_click(self, x, y, button):
        if button == Qt.LeftButton and not self._seg_mode:
            self._finish_polyline()

    def on_key(self, key):
        if self._seg_mode:
            if key == Qt.Key_Return or key == Qt.Key_Enter:
                # 确认已标记的节点, 完成保存
                self._finalize_with_nodes()
            elif key == Qt.Key_Escape:
                # 跳过节点标记, 保存无节点的折线
                self._save_without_nodes()
            return

        if key == Qt.Key_Return or key == Qt.Key_Enter:
            self._finish_polyline()
        elif key == Qt.Key_Escape:
            self._vertices = []
            self.editor.refresh_annotations()
            self.editor.set_status("方向折线: 已取消")

    def _mark_node(self, x, y):
        """标记合流节点 (A/B/C)"""
        if self._seg_node_idx >= len(self._NODE_SEQUENCE):
            return

        node_name = self._NODE_SEQUENCE[self._seg_node_idx]

        # 找到折线上最近的点
        best_idx = 0
        best_dist = float('inf')
        for i, pt in enumerate(self._pending_points):
            d = np.hypot(x - pt[0], y - pt[1])
            if d < best_dist:
                best_dist = d
                best_idx = i

        # 使用折线上的最近点 (或用户点击的原始位置)
        snap_dist = 30  # 30 像素内吸附到折线点
        if best_dist < snap_dist:
            coords = list(self._pending_points[best_idx])
        else:
            coords = [x, y]

        self._merge_nodes[node_name] = {
            "point_index": best_idx,
            "coords": coords,
        }

        self._seg_node_idx += 1

        # 刷新显示
        self.editor.refresh_annotations(
            temp_direction_polyline=self._pending_points,
            temp_merge_nodes=self._merge_nodes,
        )

        if self._seg_node_idx < len(self._NODE_SEQUENCE):
            next_node = self._NODE_SEQUENCE[self._seg_node_idx]
            self.editor.set_status(
                f"已标记 {node_name}={coords}  |  "
                f"{self._NODE_PROMPTS[next_node]}"
            )
        else:
            self.editor.set_status(
                f"已标记全部节点 (A/B/C)  |  按 Enter 确认, Esc 跳过"
            )

    def _enter_segmentation_mode(self, points, segments, label, avg_angle,
                                  overall_angle):
        """进入节点标记模式"""
        self._seg_mode = True
        self._seg_node_idx = 0
        self._merge_nodes = {}
        self._pending_points = points
        self._pending_segments = segments
        self._pending_label = label
        self._pending_avg_angle = avg_angle
        self._pending_overall_angle = overall_angle

        self.editor.set_status(
            f"匝道节点标记模式  |  {self._NODE_PROMPTS['A']}"
        )
        self.editor.refresh_annotations(
            temp_direction_polyline=points,
            temp_merge_nodes=self._merge_nodes,
        )

    def _generate_lanelet_segments(self):
        """根据标记的节点生成 Lanelet 分段属性"""
        segments = []
        has_a = "A" in self._merge_nodes
        has_b = "B" in self._merge_nodes
        has_c = "C" in self._merge_nodes

        if has_a:
            segments.append({
                "start_node": "start", "end_node": "A",
                "subtype": "ramp",
                "left_boundary_type": "solid",
                "right_boundary_type": "solid",
            })
        if has_a and has_b:
            segments.append({
                "start_node": "A", "end_node": "B",
                "subtype": "acceleration_lane",
                "left_boundary_type": "solid",
                "left_boundary_ref": "mainline_right",
            })
        if has_b and has_c:
            segments.append({
                "start_node": "B", "end_node": "C",
                "subtype": "acceleration_lane",
                "left_boundary_type": "dashed",
                "left_boundary_ref": "mainline_right",
                "taper": True,
            })

        return segments

    def _finalize_with_nodes(self):
        """带节点信息保存方向线"""
        lanelet_segments = self._generate_lanelet_segments()

        self.editor.session.add_operation(
            "direction_line",
            points=self._pending_points,
            segments=self._pending_segments,
            label=self._pending_label,
            avg_angle_deg=round(self._pending_avg_angle, 2),
            overall_angle_deg=round(self._pending_overall_angle, 2),
            merge_nodes=self._merge_nodes,
            lanelet_segments=lanelet_segments,
            # 保留兼容字段
            pt1=self._pending_points[0],
            pt2=self._pending_points[-1],
            angle_deg=round(self._pending_avg_angle, 2),
        )

        self._seg_mode = False
        self._vertices = []
        self.editor.apply_all_operations()

        n_nodes = len(self._merge_nodes)
        label_cn = self.LABEL_NAMES.get(self._pending_label,
                                         self._pending_label)
        self.editor.set_status(
            f"方向折线: [{label_cn}] {len(self._pending_points)}点  "
            f"合流节点={n_nodes}个  "
            f"Lanelet段={len(lanelet_segments)}段"
        )

    def _save_without_nodes(self):
        """不带节点信息保存方向线 (Esc 跳过)"""
        self.editor.session.add_operation(
            "direction_line",
            points=self._pending_points,
            segments=self._pending_segments,
            label=self._pending_label,
            avg_angle_deg=round(self._pending_avg_angle, 2),
            overall_angle_deg=round(self._pending_overall_angle, 2),
            # 保留兼容字段
            pt1=self._pending_points[0],
            pt2=self._pending_points[-1],
            angle_deg=round(self._pending_avg_angle, 2),
        )

        self._seg_mode = False
        self._vertices = []
        self.editor.apply_all_operations()

        label_cn = self.LABEL_NAMES.get(self._pending_label,
                                         self._pending_label)
        self.editor.set_status(
            f"方向折线: [{label_cn}] {len(self._pending_points)}点  "
            f"(跳过节点标记)"
        )

    def _finish_polyline(self):
        if len(self._vertices) < 2:
            self.editor.set_status("方向折线: 至少需要 2 个点")
            return

        points = self._vertices.copy()

        # 计算每段的方向角和长度
        segments = []
        for i in range(len(points) - 1):
            p1 = points[i]
            p2 = points[i + 1]
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            angle = float(np.degrees(np.arctan2(dy, dx)))
            length = float(np.sqrt(dx*dx + dy*dy))
            segments.append({
                "pt1": p1,
                "pt2": p2,
                "angle_deg": angle,
                "length_px": round(length, 1),
            })

        # 加权平均方向角 (按段长度加权)
        avg_angle = self._weighted_avg_angle(segments)

        # 整体方向: 起点→终点
        dx_total = points[-1][0] - points[0][0]
        dy_total = points[-1][1] - points[0][1]
        overall_angle = float(np.degrees(np.arctan2(dy_total, dx_total)))

        # 弹出标签选择
        label = self._ask_label()
        if label is None:
            self.editor.set_status("方向折线: 已取消")
            self._vertices = []
            self.editor.refresh_annotations()
            return

        # ★ 如果是 ramp, 进入节点标记模式
        if label == "ramp":
            self._enter_segmentation_mode(
                points, segments, label, avg_angle, overall_angle
            )
            return

        # 非 ramp: 直接保存
        self.editor.session.add_operation(
            "direction_line",
            points=points,
            segments=segments,
            label=label,
            avg_angle_deg=round(avg_angle, 2),
            overall_angle_deg=round(overall_angle, 2),
            # 保留兼容字段
            pt1=points[0],
            pt2=points[-1],
            angle_deg=round(avg_angle, 2),
        )

        self._vertices = []
        self.editor.apply_all_operations()

        label_cn = self.LABEL_NAMES.get(label, label)
        self.editor.set_status(
            f"方向折线: [{label_cn}] {len(points)}点  "
            f"平均角度={avg_angle:.1f}°  "
            f"整体角度={overall_angle:.1f}°"
        )

    @staticmethod
    def _weighted_avg_angle(segments):
        """
        加权平均方向角。

        角度平均不能直接算术平均 (0° 和 359° 的平均不是 179.5°)
        用向量分量加权求和再转回角度。
        """
        sum_cos = 0.0
        sum_sin = 0.0
        total_weight = 0.0

        for seg in segments:
            angle_rad = np.radians(seg["angle_deg"])
            weight = seg["length_px"]
            sum_cos += weight * np.cos(angle_rad)
            sum_sin += weight * np.sin(angle_rad)
            total_weight += weight

        if total_weight < 1e-6:
            return 0.0

        avg_rad = np.arctan2(sum_sin / total_weight, sum_cos / total_weight)
        return float(np.degrees(avg_rad))

    def _ask_label(self):
        from PyQt5.QtWidgets import QInputDialog
        items = [
            f"{self.LABEL_NAMES[k]} ({k})" for k in self.LABELS
        ]
        item, ok = QInputDialog.getItem(
            self.editor, "方向线标签",
            "选择这条方向线的类型:",
            items, self._current_label_idx, False,
        )
        if not ok:
            return None
        idx = items.index(item)
        self._current_label_idx = idx
        return self.LABELS[idx]
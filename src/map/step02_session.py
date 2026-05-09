# src/map/step02_session.py
"""
编辑会话的序列化/反序列化 + 自动保存。

会话数据结构:
  {
    "version": 2,
    "raw_mask_path": "...",
    "index_image_path": "...",
    "step2_operations": [...],  # Step 02 操作历史
    "step3_operations": [...],  # Step 03 操作历史
    "step2_undo_stack": [...],  # Step 02 撤销栈
    "step3_undo_stack": [...],  # Step 03 撤销栈
    "last_saved": "2025-01-01T00:00:00",
  }

Step 02 工具: arrow_region, bridge, supplement, erase
Step 03 工具: direction_line
"""

import json
import time
import numpy as np
import cv2
from pathlib import Path
from copy import deepcopy


class EditSession:
    """编辑会话管理器，支持 Step 02 / Step 03 独立操作历史。"""

    VERSION = 2  # 升级版本号

    # Step 02 工具类型
    STEP2_TYPES = {"arrow_region", "bridge", "supplement", "erase"}
    # Step 03 工具类型
    STEP3_TYPES = {"direction_line"}

    def __init__(self, raw_mask_path, index_image_path, session_path=None):
        self.raw_mask_path = str(raw_mask_path)
        self.index_image_path = str(index_image_path)
        self.session_path = session_path or self._default_session_path()

        # 独立的操作列表
        self.step2_operations = []  # Step 02 操作
        self.step3_operations = []  # Step 03 操作

        # 独立的撤销栈
        self._step2_undo_stack = []
        self._step3_undo_stack = []

        self._op_counter = 0

        # 当前活动步骤 (2 或 3)
        self._current_step = 2

    def _default_session_path(self):
        return str(Path(self.raw_mask_path).parent / "edit_session.json")

    # ── 当前步骤管理 ──

    def set_current_step(self, step):
        """设置当前活动步骤 (2 或 3)。"""
        self._current_step = step

    def get_current_step(self):
        """获取当前活动步骤。"""
        return self._current_step

    # ── 操作记录 ──

    def add_operation(self, op_type, **kwargs):
        """添加一个操作记录，自动根据类型分配到对应步骤。"""
        self._op_counter += 1
        op = {
            "type": op_type,
            "id": self._op_counter,
            "timestamp": time.time(),
            **kwargs,
        }

        # 根据操作类型分配到对应的操作列表
        if op_type in self.STEP2_TYPES:
            self.step2_operations.append(op)
            self._step2_undo_stack.clear()
        elif op_type in self.STEP3_TYPES:
            self.step3_operations.append(op)
            self._step3_undo_stack.clear()
        else:
            # 未知类型，按当前步骤分配
            if self._current_step == 2:
                self.step2_operations.append(op)
                self._step2_undo_stack.clear()
            else:
                self.step3_operations.append(op)
                self._step3_undo_stack.clear()

        return op

    def undo(self, step=None):
        """撤销指定步骤的最后一个操作，返回被撤销的操作（或 None）。"""
        step = step or self._current_step

        if step == 2:
            if not self.step2_operations:
                return None
            op = self.step2_operations.pop()
            self._step2_undo_stack.append(op)
            return op
        else:
            if not self.step3_operations:
                return None
            op = self.step3_operations.pop()
            self._step3_undo_stack.append(op)
            return op

    def redo(self, step=None):
        """重做指定步骤的上一个撤销操作，返回操作（或 None）。"""
        step = step or self._current_step

        if step == 2:
            if not self._step2_undo_stack:
                return None
            op = self._step2_undo_stack.pop()
            self.step2_operations.append(op)
            return op
        else:
            if not self._step3_undo_stack:
                return None
            op = self._step3_undo_stack.pop()
            self.step3_operations.append(op)
            return op

    def can_undo(self, step=None):
        step = step or self._current_step
        if step == 2:
            return len(self.step2_operations) > 0
        else:
            return len(self.step3_operations) > 0

    def can_redo(self, step=None):
        step = step or self._current_step
        if step == 2:
            return len(self._step2_undo_stack) > 0
        else:
            return len(self._step3_undo_stack) > 0

    # ── 兼容旧接口: operations 属性 ──

    @property
    def operations(self):
        """返回所有操作 (兼容旧代码)。"""
        return self.step2_operations + self.step3_operations

    # ── 查询 ──

    def get_operations_by_type(self, op_type):
        """查询指定类型的操作。"""
        if op_type in self.STEP2_TYPES:
            return [op for op in self.step2_operations if op["type"] == op_type]
        else:
            return [op for op in self.step3_operations if op["type"] == op_type]

    def get_arrow_regions(self):
        return self.get_operations_by_type("arrow_region")

    def get_bridges(self):
        return self.get_operations_by_type("bridge")

    def get_direction_lines(self):
        return self.get_operations_by_type("direction_line")

    def get_mainline_direction_line(self):
        """返回标签为 mainline 的第一条方向线 (或 None)。"""
        for dl in self.get_direction_lines():
            if dl.get("label") == "mainline":
                return dl
        return None

    # ── 统计 ──

    def get_step2_count(self):
        """返回 Step 02 操作数量。"""
        return len(self.step2_operations)

    def get_step3_count(self):
        """返回 Step 03 操作数量。"""
        return len(self.step3_operations)

    # ── 序列化 ──

    def save(self, path=None):
        """保存会话到 JSON。"""
        path = path or self.session_path
        data = {
            "version": self.VERSION,
            "raw_mask_path": self.raw_mask_path,
            "index_image_path": self.index_image_path,
            "step2_operations": self._serialize_operations(self.step2_operations),
            "step3_operations": self._serialize_operations(self.step3_operations),
            "step2_undo_stack": self._serialize_operations(self._step2_undo_stack),
            "step3_undo_stack": self._serialize_operations(self._step3_undo_stack),
            "op_counter": self._op_counter,
            "last_saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        return path

    def _serialize_operations(self, ops):
        """将操作列表转为 JSON 可序列化格式。"""
        result = []
        for op in ops:
            serialized = {}
            for k, v in op.items():
                if isinstance(v, np.ndarray):
                    serialized[k] = v.tolist()
                elif isinstance(v, (np.integer, np.floating)):
                    serialized[k] = v.item()
                elif isinstance(v, dict):
                    serialized[k] = self._serialize_value(v)
                elif isinstance(v, list):
                    serialized[k] = self._serialize_value(v)
                else:
                    serialized[k] = v
            result.append(serialized)
        return result

    def _serialize_value(self, val):
        """递归序列化值 (处理嵌套的 numpy 类型)。"""
        if isinstance(val, np.ndarray):
            return val.tolist()
        elif isinstance(val, (np.integer,)):
            return int(val)
        elif isinstance(val, (np.floating,)):
            return float(val)
        elif isinstance(val, dict):
            return {k: self._serialize_value(v) for k, v in val.items()}
        elif isinstance(val, list):
            return [self._serialize_value(item) for item in val]
        return val

    @classmethod
    def load(cls, path):
        """从 JSON 加载会话。"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        session = cls(
            raw_mask_path=data["raw_mask_path"],
            index_image_path=data["index_image_path"],
            session_path=str(path),
        )

        version = data.get("version", 1)

        if version >= 2:
            # 新版本: 独立的操作列表
            session.step2_operations = data.get("step2_operations", [])
            session.step3_operations = data.get("step3_operations", [])
            session._step2_undo_stack = data.get("step2_undo_stack", [])
            session._step3_undo_stack = data.get("step3_undo_stack", [])
        else:
            # 旧版本: 迁移操作到对应的步骤
            old_ops = data.get("operations", [])
            for op in old_ops:
                op_type = op.get("type", "")
                if op_type in cls.STEP2_TYPES:
                    session.step2_operations.append(op)
                else:
                    session.step3_operations.append(op)

        session._op_counter = data.get("op_counter", len(session.operations))
        return session

    @classmethod
    def exists(cls, path):
        return Path(path).exists()

    # ── Mask 重建 (仅 Step 02 操作) ──

    def rebuild_mask(self, raw_mask):
        """从原始 Mask + Step 02 操作历史重建当前 Mask。"""
        mask = raw_mask.copy()
        h, w = mask.shape
        arrow_mask = np.zeros((h, w), dtype=np.uint8)

        for op in self.step2_operations:
            op_type = op["type"]

            if op_type == "bridge":
                polygon = np.array(op["polygon"], dtype=np.int32)
                cv2.fillPoly(mask, [polygon], 255)

            elif op_type == "supplement":
                pt1 = tuple(int(v) for v in op["pt1"])
                pt2 = tuple(int(v) for v in op["pt2"])
                width = int(op.get("width", 6))
                cv2.line(mask, pt1, pt2, 255, thickness=width)

            elif op_type == "arrow_region":
                polygon = np.array(op["polygon"], dtype=np.int32)
                cv2.fillPoly(arrow_mask, [polygon], 255)

            elif op_type == "erase":
                if "polygon" in op:
                    polygon = np.array(op["polygon"], dtype=np.int32)
                    cv2.fillPoly(mask, [polygon], 0)
                elif "strokes" in op:
                    for stroke in op["strokes"]:
                        points = stroke.get("points", [])
                        radius = stroke.get("radius", 3)
                        if points:
                            pts = np.array(points, dtype=np.int32).reshape(-1, 2)
                            cv2.polylines(mask, [pts], False, 0, thickness=radius * 2)

        return mask, arrow_mask
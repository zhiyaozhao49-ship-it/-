# src/map/step02_editor.py
"""
标线编辑器 — 支持 Step02 / Step03 双模式。

Step 02 模式: 编辑标线 (圈箭头/填充/补线/擦除)
Step 03 模式: 定义道路结构 (画方向线), mask 只读

启动方式:
  # Step 02 模式 (默认)
  python src/step02_editor.py --index outputs/map/color_index.png --mask outputs/map/masks/raw_mask.png

  # Step 03 模式 (直接加载编辑好的 mask)
  python src/step02_editor.py --index outputs/map/color_index.png --mask outputs/map/masks/mask_lines.png --step 3
"""

import sys
import argparse
import cv2
import numpy as np
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QStatusBar, QMessageBox,
    QButtonGroup, QGroupBox, QSpinBox, QSplitter,
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QKeySequence

from step02_canvas import ImageCanvas
from step02_tools import (
    ArrowRegionTool, BridgeTool, SupplementTool,
    EraseTool, DirectionLineTool,
)
from step02_session import EditSession


class Step02Editor(QMainWindow):
    """标线编辑器主窗口, 支持 Step02/Step03 模式切换。"""

    def __init__(self, index_path, mask_path, session_path=None,
                 initial_step=2):
        super().__init__()

        self._index_path = str(index_path)
        self._mask_path = str(mask_path)

        # ── 加载底图 ──
        self.index_bgr = cv2.imread(self._index_path, cv2.IMREAD_UNCHANGED)
        if self.index_bgr is None:
            raise FileNotFoundError(f"无法读取指数图: {self._index_path}")
        if self.index_bgr.ndim == 3 and self.index_bgr.shape[2] == 4:
            self.index_bgr = self.index_bgr[:, :, :3]

        # ── 加载 Mask ──
        self.raw_mask = cv2.imread(self._mask_path, cv2.IMREAD_GRAYSCALE)
        if self.raw_mask is None:
            raise FileNotFoundError(f"无法读取 Mask: {self._mask_path}")

        # ── 尺寸检查 ──
        h_idx, w_idx = self.index_bgr.shape[:2]
        h_mask, w_mask = self.raw_mask.shape
        if (h_idx, w_idx) != (h_mask, w_mask):
            raise ValueError(
                f"尺寸不匹配! 指数图: {w_idx}x{h_idx}, "
                f"Mask: {w_mask}x{h_mask}"
            )
        self.h, self.w = h_idx, w_idx
        print(f"[editor] 图像: {self.w} x {self.h}")

        # ── 会话 ──
        self.session_path = session_path or str(
            Path(self._mask_path).parent / "edit_session.json"
        )
        if EditSession.exists(self.session_path):
            reply = QMessageBox.question(
                self, "恢复会话",
                f"发现已有编辑会话:\n{self.session_path}\n\n是否恢复?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
            )
            if reply == QMessageBox.Yes:
                self.session = EditSession.load(self.session_path)
                n_step2 = self.session.get_step2_count()
                n_step3 = self.session.get_step3_count()
                print(f"[editor] 恢复: Step 02 {n_step2} 个操作, Step 03 {n_step3} 个操作")
            else:
                self.session = EditSession(
                    self._mask_path, self._index_path, self.session_path
                )
        else:
            self.session = EditSession(
                self._mask_path, self._index_path, self.session_path
            )

        # ── Mask 状态 ──
        self.current_mask = None
        self.arrow_mask = None

        # ── 当前步骤 ──
        self._current_step = initial_step

        # ── 工具实例 (全部创建, 按步骤显隐) ──
        self.tools = {
            "arrow_region": ArrowRegionTool(self),
            "bridge": BridgeTool(self),
            "supplement": SupplementTool(self),
            "erase": EraseTool(self),
            "direction_line": DirectionLineTool(self),
        }
        self.current_tool = None

        # ── UI ──
        self._init_ui()
        self._init_autosave()

        # ── 根据步骤初始化 ──
        self._switch_step(self._current_step, first_load=True)

        QTimer.singleShot(100, self.canvas.fit_in_view)

    # ═══════════════════════════════════════════
    # UI 构建
    # ═══════════════════════════════════════════

    def _init_ui(self):
        self.setWindowTitle("标线编辑器")
        self.setMinimumSize(1200, 800)

        # ── 画布 ──
        self.canvas = ImageCanvas()
        self.canvas.set_background(self.index_bgr)
        self.canvas.mouse_moved.connect(self._on_mouse_moved)

        # ── 右侧面板 ──
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(8)

        # ═══ 步骤切换 ═══
        step_group = QGroupBox("当前步骤")
        step_layout = QHBoxLayout(step_group)

        self._btn_step2 = QPushButton("Step 02\n标线编辑")
        self._btn_step2.setCheckable(True)
        self._btn_step2.setMinimumHeight(50)
        self._btn_step2.clicked.connect(lambda: self._switch_step(2))

        self._btn_step3 = QPushButton("Step 03\n道路结构")
        self._btn_step3.setCheckable(True)
        self._btn_step3.setMinimumHeight(50)
        self._btn_step3.clicked.connect(lambda: self._switch_step(3))

        self._step_btn_group = QButtonGroup(self)
        self._step_btn_group.setExclusive(True)
        self._step_btn_group.addButton(self._btn_step2)
        self._step_btn_group.addButton(self._btn_step3)

        step_layout.addWidget(self._btn_step2)
        step_layout.addWidget(self._btn_step3)
        right_layout.addWidget(step_group)

        # ═══ Step 02 工具面板 ═══
        self._step2_panel = QGroupBox("标线编辑工具")
        s2_layout = QVBoxLayout(self._step2_panel)

        self._tool_buttons = {}
        self._tool_btn_group = QButtonGroup(self)
        self._tool_btn_group.setExclusive(True)

        step2_tools = [
            ("arrow_region", "🔲 圈选箭头区域",   "1"),
            ("bridge",       "🔷 多边形填充掩码",  "2"),
            ("supplement",   "📏 两点补充标线",    "3"),
            ("erase",        "🗑️ 多边形擦除",     "4"),
        ]
        for tool_name, label, shortcut in step2_tools:
            btn = QPushButton(f"{label}  [{shortcut}]")
            btn.setCheckable(True)
            btn.setMinimumHeight(34)
            btn.setStyleSheet("""
                QPushButton { text-align:left; padding-left:10px; font-size:13px; }
                QPushButton:checked { background-color:#4a9eff; color:white; }
            """)
            btn.clicked.connect(
                lambda checked, tn=tool_name: self._select_tool(tn)
            )
            self._tool_btn_group.addButton(btn)
            s2_layout.addWidget(btn)
            self._tool_buttons[tool_name] = btn

        right_layout.addWidget(self._step2_panel)

        # ═══ Step 03 工具面板 ═══
        self._step3_panel = QGroupBox("道路结构工具")
        s3_layout = QVBoxLayout(self._step3_panel)

        # 加载 mask 按钮
        btn_load = QPushButton("📂 加载 mask_lines.png")
        btn_load.setMinimumHeight(34)
        btn_load.clicked.connect(self._load_mask_lines)
        s3_layout.addWidget(btn_load)

        # 方向线工具
        btn_dir = QPushButton("📐 画方向线  [5]")
        btn_dir.setCheckable(True)
        btn_dir.setMinimumHeight(34)
        btn_dir.setStyleSheet("""
            QPushButton { text-align:left; padding-left:10px; font-size:13px; }
            QPushButton:checked { background-color:#e67e22; color:white; }
        """)
        btn_dir.clicked.connect(
            lambda: self._select_tool("direction_line")
        )
        self._tool_btn_group.addButton(btn_dir)
        s3_layout.addWidget(btn_dir)
        self._tool_buttons["direction_line"] = btn_dir

        # 方向线信息
        self._direction_info = QLabel("未画方向线")
        self._direction_info.setWordWrap(True)
        self._direction_info.setStyleSheet("font-size:11px; color:#888;")
        s3_layout.addWidget(self._direction_info)

        # 运行车道检测
        btn_detect = QPushButton("▶️ 运行车道检测")
        btn_detect.setMinimumHeight(40)
        btn_detect.setStyleSheet(
            "QPushButton { background-color:#9b59b6; color:white; "
            "font-weight:bold; font-size:13px; }"
        )
        btn_detect.clicked.connect(self._run_lane_detection)
        s3_layout.addWidget(btn_detect)

        right_layout.addWidget(self._step3_panel)

        # ═══ 工具大小 ═══
        self._size_group = QGroupBox("工具大小 [+/-]")
        size_layout = QHBoxLayout(self._size_group)
        size_layout.addWidget(QLabel("大小:"))
        self._size_spin = QSpinBox()
        self._size_spin.setRange(1, 100)
        self._size_spin.setValue(6)
        self._size_spin.valueChanged.connect(self._on_size_changed)
        size_layout.addWidget(self._size_spin)
        right_layout.addWidget(self._size_group)

        # ═══ 操作 ═══
        action_group = QGroupBox("操作")
        action_layout = QVBoxLayout(action_group)
        for text, cb in [
            ("↩️ 撤销 [Ctrl+Z]", self.do_undo),
            ("↪️ 重做 [Ctrl+Y]", self.do_redo),
            ("🔍 适应窗口 [F]", self.canvas.fit_in_view),
        ]:
            btn = QPushButton(text)
            btn.setMinimumHeight(30)
            btn.clicked.connect(cb)
            action_layout.addWidget(btn)
        right_layout.addWidget(action_group)

        # ═══ 保存/导出 ═══
        save_group = QGroupBox("保存")
        save_layout = QVBoxLayout(save_group)

        btn_save = QPushButton("💾 保存会话 [Ctrl+S]")
        btn_save.setMinimumHeight(34)
        btn_save.clicked.connect(self.do_save)
        save_layout.addWidget(btn_save)

        self._btn_export = QPushButton("📤 导出")
        self._btn_export.setMinimumHeight(40)
        self._btn_export.setStyleSheet(
            "QPushButton { background-color:#2ecc71; color:white; "
            "font-weight:bold; font-size:14px; }"
        )
        self._btn_export.clicked.connect(self.do_export)
        save_layout.addWidget(self._btn_export)

        right_layout.addWidget(save_group)

        # ═══ 统计 ═══
        self._stats_label = QLabel("")
        self._stats_label.setWordWrap(True)
        self._stats_label.setStyleSheet("font-size:11px; color:#666;")
        right_layout.addWidget(self._stats_label)

        right_layout.addStretch()
        right_panel.setFixedWidth(260)

        # ── 布局 ──
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.canvas)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        self.setCentralWidget(splitter)

        # ── 状态栏 ──
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)

        # ── 快捷键 ──
        self._setup_shortcuts()

    def _setup_shortcuts(self):
        from PyQt5.QtWidgets import QShortcut
        QShortcut(QKeySequence("1"), self,
                  lambda: self._select_tool("arrow_region"))
        QShortcut(QKeySequence("2"), self,
                  lambda: self._select_tool("bridge"))
        QShortcut(QKeySequence("3"), self,
                  lambda: self._select_tool("supplement"))
        QShortcut(QKeySequence("4"), self,
                  lambda: self._select_tool("erase"))
        QShortcut(QKeySequence("5"), self,
                  lambda: self._select_tool("direction_line"))
        QShortcut(QKeySequence("Ctrl+Z"), self, self.do_undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, self.do_redo)
        QShortcut(QKeySequence("Ctrl+S"), self, self.do_save)
        QShortcut(QKeySequence("F"), self, self.canvas.fit_in_view)

    def _init_autosave(self):
        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(self._autosave)
        self._autosave_timer.start(10000)

    def _autosave(self):
        try:
            self.session.save()
        except Exception as e:
            print(f"[autosave] 错误: {e}")

    # ═══════════════════════════════════════════
    # 步骤切换
    # ═══════════════════════════════════════════

    def _switch_step(self, step, first_load=False):
        """切换 Step 02 / Step 03 模式。"""
        # 停掉当前工具
        if self.current_tool:
            self.current_tool.deactivate()
            self.current_tool = None
        self.canvas.set_tool(None)

        # 取消工具按钮选中
        checked = self._tool_btn_group.checkedButton()
        if checked:
            self._tool_btn_group.setExclusive(False)
            checked.setChecked(False)
            self._tool_btn_group.setExclusive(True)

        self._current_step = step
        # 更新会话中的当前步骤
        self.session.set_current_step(step)

        if step == 2:
            self._btn_step2.setChecked(True)
            self._btn_step2.setStyleSheet(
                "QPushButton { background-color:#3498db; color:white; "
                "font-weight:bold; }"
            )
            self._btn_step3.setStyleSheet("")

            self._step2_panel.show()
            self._step3_panel.hide()
            self._size_group.show()

            # Step 02: 从 raw_mask + 操作历史重建
            self._rebuild_mask_step2()

            self._btn_export.setText("📤 导出 Mask")
            self.setWindowTitle("Step 02 — 标线编辑")
            self.set_status("Step 02: 标线编辑模式")

        elif step == 3:
            self._btn_step3.setChecked(True)
            self._btn_step3.setStyleSheet(
                "QPushButton { background-color:#e67e22; color:white; "
                "font-weight:bold; }"
            )
            self._btn_step2.setStyleSheet("")

            self._step2_panel.hide()
            self._step3_panel.show()
            self._size_group.hide()

            # Step 03: 加载已完成的 mask_lines (不重放历史)
            self._load_mask_lines_auto()

            self._btn_export.setText("📤 导出道路结构")
            self.setWindowTitle("Step 03 — 道路结构定义")
            self.set_status("Step 03: 道路结构模式 (Mask只读)")

        # ═══ 关键: 彻底刷新两个叠加层 ═══
        self.refresh_display()       # 刷新 Mask overlay
        self.refresh_annotations()   # 刷新标注层 (按步骤过滤)

    # ═══════════════════════════════════════════
    # 工具切换
    # ═══════════════════════════════════════════

    def _select_tool(self, tool_name):
        """切换工具, 自动检查当前步骤是否允许。"""
        step2_tools = {"arrow_region", "bridge", "supplement", "erase"}
        step3_tools = {"direction_line"}

        if tool_name in step2_tools and self._current_step != 2:
            self.set_status("该工具仅在 Step 02 模式下可用")
            return
        if tool_name in step3_tools and self._current_step != 3:
            # 自动切换到 Step 03
            self._switch_step(3)

        if self.current_tool:
            self.current_tool.deactivate()

        self.current_tool = self.tools.get(tool_name)
        if self.current_tool:
            self.current_tool.activate()
            self.canvas.set_tool(self.current_tool)

        btn = self._tool_buttons.get(tool_name)
        if btn:
            btn.setChecked(True)

        if tool_name == "supplement":
            self._size_spin.setValue(self.tools["supplement"].line_width)

    def _on_size_changed(self, value):
        if self.current_tool:
            if isinstance(self.current_tool, SupplementTool):
                self.current_tool.line_width = value

    # ═══════════════════════════════════════════
    # Mask 刷新
    # ═══════════════════════════════════════════

    def apply_all_operations(self):
        """重建 mask 并刷新 (仅 Step 02 需要重放)。"""
        if self._current_step == 2:
            self._rebuild_mask_step2()
        # Step 03: 方向线不改 mask, 只刷新标注层
        self.refresh_display()
        self.refresh_annotations()

    def _rebuild_mask_step2(self):
        """Step 02: 从 raw_mask + 操作历史重建当前 mask。"""
        self.current_mask, self.arrow_mask = self.session.rebuild_mask(
            self.raw_mask
        )

    def _load_mask_lines_auto(self):
        """Step 03: 加载 mask_lines.png 作为当前 mask (只读模式)。"""
        mask_path = "outputs/map/masks/mask_lines.png"
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            self.set_status(f"无法加载: {mask_path}")
            return
        n_white = (mask > 0).sum()
        print(f"[step3] 加载 mask: {mask_path}  ({n_white:,} px)")
        self.current_mask = mask
        self.arrow_mask = np.zeros_like(mask)
        # 注意: 不在这里调用 refresh_display，由调用者负责

    def _load_mask_lines(self):
        """按钮点击: 重新加载 mask_lines.png"""
        self._load_mask_lines_auto()
        self.set_status("已重新加载 mask_lines.png")

    def refresh_display(self):
        """更新画布叠加层。"""
        if self.current_mask is not None:
            self.canvas.update_overlay(self.current_mask, self.arrow_mask)
        self._update_stats()
        self.refresh_annotations()

    def refresh_annotations(self, **kwargs):
        """更新标注层, 按当前步骤过滤显示内容。"""
        h, w = self.h, self.w
        anno = np.zeros((h, w, 4), dtype=np.uint8)

        # ═══════════════════════════════════════
        # Step 02 的标注: 仅在 Step 02 模式显示
        # ═══════════════════════════════════════
        if self._current_step == 2:
            # 已有箭头区域
            for op in self.session.get_arrow_regions():
                poly = np.array(op["polygon"], dtype=np.int32)
                cv2.polylines(anno, [poly], True, (255, 200, 0, 200), 2)

            # 已有桥接区域
            for op in self.session.get_bridges():
                poly = np.array(op["polygon"], dtype=np.int32)
                cv2.polylines(anno, [poly], True, (0, 255, 0, 200), 2)
                fill = np.zeros((h, w, 4), dtype=np.uint8)
                cv2.fillPoly(fill, [poly], (0, 255, 0, 60))
                m = fill[:, :, 3] > 0
                anno[m] = fill[m]

            # 已有补充标线
            for op in self.session.get_operations_by_type("supplement"):
                pt1 = tuple(int(v) for v in op["pt1"])
                pt2 = tuple(int(v) for v in op["pt2"])
                lw = int(op.get("width", 6))
                cv2.line(anno, pt1, pt2, (0, 255, 255, 200), max(lw, 2))
                cv2.circle(anno, pt1, 4, (0, 255, 255, 200), -1)
                cv2.circle(anno, pt2, 4, (0, 255, 255, 200), -1)

            # 已有擦除区域
            for op in self.session.get_operations_by_type("erase"):
                if "polygon" in op:
                    poly = np.array(op["polygon"], dtype=np.int32)
                    cv2.polylines(anno, [poly], True, (0, 0, 255, 200), 2)
                    fill = np.zeros((h, w, 4), dtype=np.uint8)
                    cv2.fillPoly(fill, [poly], (0, 0, 255, 60))
                    m = fill[:, :, 3] > 0
                    anno[m] = fill[m]
                elif "strokes" in op:
                    for stroke in op["strokes"]:
                        points = stroke.get("points", [])
                        radius = stroke.get("radius", 3)
                        if points:
                            pts = np.array(points, dtype=np.int32).reshape(-1, 2)
                            cv2.polylines(anno, [pts], False,
                                          (0, 0, 255, 200), thickness=radius * 2)

        # ═══════════════════════════════════════
        # 方向折线: Step 02 和 Step 03 都显示
        # ═══════════════════════════════════════
        for op in self.session.get_direction_lines():
            label = op.get("label", "mainline")
            color = DirectionLineTool.LABEL_COLORS_BGRA.get(
                label, (255, 255, 255, 220)
            )

            points = op.get("points", None)
            if points and len(points) >= 2:
                for i in range(len(points) - 1):
                    p1 = tuple(int(v) for v in points[i])
                    p2 = tuple(int(v) for v in points[i + 1])
                    cv2.line(anno, p1, p2, color, 3)

                for i, pt in enumerate(points):
                    p = tuple(int(v) for v in pt)
                    radius = 7 if i == 0 else 4
                    cv2.circle(anno, p, radius, color, -1)

                p_last = tuple(int(v) for v in points[-1])
                p_prev = tuple(int(v) for v in points[-2])
                self._draw_arrow(anno, p_prev, p_last, color, 20)

                mid_idx = len(points) // 2
                mid_pt = points[mid_idx]
                label_cn = DirectionLineTool.LABEL_NAMES.get(label, label)
                avg_angle = op.get("avg_angle_deg", 0)
                text = f"{label_cn} avg={avg_angle:.0f}deg"
                cv2.putText(anno, text,
                            (int(mid_pt[0]) + 10, int(mid_pt[1])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                segments = op.get("segments", [])
                for seg in segments:
                    sp1 = seg["pt1"]
                    sp2 = seg["pt2"]
                    smid = ((sp1[0]+sp2[0])//2, (sp1[1]+sp2[1])//2)
                    a = seg["angle_deg"]
                    faint = tuple(list(color[:3]) + [color[3]//2])
                    cv2.putText(anno, f"{a:.0f}",
                                (smid[0]+5, smid[1]-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, faint, 1)
            else:
                # 兼容旧版两点
                pt1 = tuple(int(v) for v in op["pt1"])
                pt2 = tuple(int(v) for v in op["pt2"])
                cv2.line(anno, pt1, pt2, color, 3)
                self._draw_arrow(anno, pt1, pt2, color, 20)
                cv2.circle(anno, pt1, 6, color, -1)

        # ═══════════════════════════════════════
        # 临时图形: 只画当前工具的
        # ═══════════════════════════════════════
        self._draw_temp_annotations(anno, **kwargs)

        self.canvas.update_annotations(anno)

    def _draw_temp_annotations(self, anno, **kwargs):
        """绘制当前工具的临时交互图形。"""
        temp_cursor = kwargs.get("temp_cursor")

        # 临时多边形 (箭头圈选)
        verts = kwargs.get("temp_polygon")
        if verts and len(verts) >= 1:
            self._draw_temp_poly(anno, verts, temp_cursor,
                                 (255, 255, 0, 200))

        # 临时多边形 (填充)
        verts = kwargs.get("temp_bridge_polygon")
        if verts and len(verts) >= 1:
            self._draw_temp_poly(anno, verts, temp_cursor,
                                 (0, 255, 0, 200), close_preview=True)

        # 临时多边形 (擦除)
        verts = kwargs.get("temp_erase_polygon")
        if verts and len(verts) >= 1:
            self._draw_temp_poly(anno, verts, temp_cursor,
                                 (0, 0, 255, 200), close_preview=True)

        # 临时补充标线起点
        start = kwargs.get("supplement_start")
        if start:
            pt = tuple(start)
            cv2.circle(anno, pt, 6, (0, 255, 255, 220), -1)
            cursor = kwargs.get("supplement_cursor")
            if cursor:
                sw = kwargs.get("supplement_width", 6)
                cv2.line(anno, pt, tuple(cursor),
                         (0, 255, 255, 150), max(sw, 2))

        # 临时方向折线
        verts = kwargs.get("temp_direction_polyline")
        if verts and len(verts) >= 1:
            color = (255, 165, 0, 220)
            faint = (255, 165, 0, 120)
            pts = [tuple(p) for p in verts]

            # 起点大圆
            cv2.circle(anno, pts[0], 8, color, -1)
            # 其他顶点小圆
            for p in pts[1:]:
                cv2.circle(anno, p, 5, color, -1)
            # 已有线段
            if len(pts) >= 2:
                for i in range(len(pts) - 1):
                    cv2.line(anno, pts[i], pts[i + 1], color, 3)
            # 鼠标预览线
            if temp_cursor:
                cv2.line(anno, pts[-1], tuple(temp_cursor), faint, 2)
                self._draw_arrow(anno, pts[-1], tuple(temp_cursor),
                                 faint, 12)
        """更新标注层。"""
        h, w = self.h, self.w
        anno = np.zeros((h, w, 4), dtype=np.uint8)

        # ── 已有箭头区域 ──
        for op in self.session.get_arrow_regions():
            poly = np.array(op["polygon"], dtype=np.int32)
            cv2.polylines(anno, [poly], True, (255, 200, 0, 200), 2)

        # ── 已有桥接区域 ──
        for op in self.session.get_bridges():
            poly = np.array(op["polygon"], dtype=np.int32)
            cv2.polylines(anno, [poly], True, (0, 255, 0, 200), 2)
            fill = np.zeros((h, w, 4), dtype=np.uint8)
            cv2.fillPoly(fill, [poly], (0, 255, 0, 60))
            m = fill[:, :, 3] > 0
            anno[m] = fill[m]

        # ── 已有补充标线 ──
        for op in self.session.get_operations_by_type("supplement"):
            pt1 = tuple(int(v) for v in op["pt1"])
            pt2 = tuple(int(v) for v in op["pt2"])
            lw = int(op.get("width", 6))
            cv2.line(anno, pt1, pt2, (0, 255, 255, 200), max(lw, 2))
            cv2.circle(anno, pt1, 4, (0, 255, 255, 200), -1)
            cv2.circle(anno, pt2, 4, (0, 255, 255, 200), -1)

        # ── 已有擦除区域 ──
        for op in self.session.get_operations_by_type("erase"):
            if "polygon" in op:
                poly = np.array(op["polygon"], dtype=np.int32)
                cv2.polylines(anno, [poly], True, (0, 0, 255, 200), 2)
                fill = np.zeros((h, w, 4), dtype=np.uint8)
                cv2.fillPoly(fill, [poly], (0, 0, 255, 60))
                m = fill[:, :, 3] > 0
                anno[m] = fill[m]
            elif "strokes" in op:
                for stroke in op["strokes"]:
                    points = stroke.get("points", [])
                    radius = stroke.get("radius", 3)
                    if points:
                        pts = np.array(points, dtype=np.int32).reshape(-1, 2)
                        cv2.polylines(anno, [pts], False,
                                      (0, 0, 255, 200), thickness=radius * 2)

        # ── 已有方向线 ──
        for op in self.session.get_direction_lines():
            pt1 = tuple(int(v) for v in op["pt1"])
            pt2 = tuple(int(v) for v in op["pt2"])
            label = op.get("label", "mainline")
            color = DirectionLineTool.LABEL_COLORS_BGRA.get(
                label, (255, 255, 255, 220)
            )
            cv2.line(anno, pt1, pt2, color, 3)
            self._draw_arrow(anno, pt1, pt2, color, 20)
            cv2.circle(anno, pt1, 6, color, -1)

            mid = ((pt1[0]+pt2[0])//2, (pt1[1]+pt2[1])//2)
            label_cn = DirectionLineTool.LABEL_NAMES.get(label, label)
            angle = op.get("angle_deg", 0)
            cv2.putText(anno, f"{label_cn} {angle:.0f}deg",
                        (mid[0]+10, mid[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # ── 临时图形 ──
        self._draw_temp_annotations(anno, **kwargs)

        self.canvas.update_annotations(anno)

    def _draw_temp_annotations(self, anno, **kwargs):
        """绘制当前工具的临时交互图形。"""
        temp_cursor = kwargs.get("temp_cursor")

        # 临时多边形 (箭头圈选)
        verts = kwargs.get("temp_polygon")
        if verts and len(verts) >= 1:
            self._draw_temp_poly(anno, verts, temp_cursor,
                                 (255, 255, 0, 200))

        # 临时多边形 (填充)
        verts = kwargs.get("temp_bridge_polygon")
        if verts and len(verts) >= 1:
            self._draw_temp_poly(anno, verts, temp_cursor,
                                 (0, 255, 0, 200), close_preview=True)

        # 临时多边形 (擦除)
        verts = kwargs.get("temp_erase_polygon")
        if verts and len(verts) >= 1:
            self._draw_temp_poly(anno, verts, temp_cursor,
                                 (0, 0, 255, 200), close_preview=True)

        # 临时补充标线起点
        start = kwargs.get("supplement_start")
        if start:
            pt = tuple(start)
            cv2.circle(anno, pt, 6, (0, 255, 255, 220), -1)
            cursor = kwargs.get("supplement_cursor")
            if cursor:
                sw = kwargs.get("supplement_width", 6)
                cv2.line(anno, pt, tuple(cursor),
                         (0, 255, 255, 150), max(sw, 2))

        # 临时方向线起点
        start = kwargs.get("direction_start")
        if start:
            pt = tuple(start)
            cv2.circle(anno, pt, 8, (255, 165, 0, 220), -1)
            cursor = kwargs.get("direction_cursor")
            if cursor:
                cv2.line(anno, pt, tuple(cursor),
                         (255, 165, 0, 150), 3)
                self._draw_arrow(anno, pt, tuple(cursor),
                                 (255, 165, 0, 180), 15)

    @staticmethod
    def _draw_temp_poly(anno, verts, cursor, color, close_preview=False):
        """绘制临时多边形。"""
        pts = [tuple(p) for p in verts]
        for p in pts:
            cv2.circle(anno, p, 4, color, -1)
        if len(pts) >= 2:
            for i in range(len(pts)-1):
                cv2.line(anno, pts[i], pts[i+1], color, 2)
        if cursor:
            faint = tuple(list(color[:3]) + [color[3]//2])
            cv2.line(anno, pts[-1], tuple(cursor), faint, 1)
            if close_preview and len(pts) >= 2:
                cv2.line(anno, tuple(cursor), pts[0], faint, 1)

    @staticmethod
    def _draw_arrow(img, pt1, pt2, color, size=20):
        pt1 = np.array(pt1, dtype=np.float64)
        pt2 = np.array(pt2, dtype=np.float64)
        d = pt2 - pt1
        length = np.linalg.norm(d)
        if length < 1:
            return
        d /= length
        perp = np.array([-d[1], d[0]])
        tip = pt2
        left = tip - d*size + perp*size*0.4
        right = tip - d*size - perp*size*0.4
        pts = np.array([tip, left, right], dtype=np.int32)
        cv2.fillPoly(img, [pts], color)

    # ═══════════════════════════════════════════
    # Step 03: 车道检测
    # ═══════════════════════════════════════════

    def _run_lane_detection(self):
        """在 GUI 内运行完整流水线: 车道检测 → Lanelet2 生成 → 点密度标准化。"""
        dirs = self.session.get_direction_lines()
        if not dirs:
            QMessageBox.warning(self, "缺少方向线",
                                "请先画至少一条方向线 (工具 5)")
            return

        if self.current_mask is None or self.current_mask.sum() == 0:
            QMessageBox.warning(self, "Mask 为空",
                                "请先加载 mask_lines.png")
            return

        # 保存当前 mask
        mask_dir = Path(self._mask_path).parent
        temp_mask = str(mask_dir / "_temp_step3_mask.png")
        cv2.imwrite(temp_mask, self.current_mask)

        output_dir = str(mask_dir.parent / "lane_detect")
        lanelet2_dir = str(mask_dir.parent / "lanelet2")

        try:
            # ═══ 步骤 1/4: 车道检测 (含 mask 预处理) ═══
            self.set_status("步骤 1/4: 车道检测 (Mask 预处理 + 车道提取)...")
            QApplication.processEvents()

            from step03_lane_detect import detect_all_lanes
            result = detect_all_lanes(
                mask_lines_path=temp_mask,
                direction_lines=dirs,
                gsd_m=0.0269,
                output_dir=output_dir,
                preprocess_mask=True,
            )

            total = result.get("total_lanes", 0)
            n_dir = result.get("n_direction_lines", 0)

            # ═══ 步骤 2/4: Lanelet2 地图生成 ═══
            self.set_status("步骤 2/4: Lanelet2 地图生成...")
            QApplication.processEvents()

            from step04_lanelet2_gen import generate_lanelet2_map
            json_path = str(Path(output_dir) / "all_lanes.json")
            osm_path = generate_lanelet2_map(
                json_path=json_path,
                output_dir=lanelet2_dir,
            )

            # ═══ 步骤 3/4: 点密度标准化 ═══
            self.set_status("步骤 3/4: 点密度标准化...")
            QApplication.processEvents()

            from step05_point_density_standardize import standardize_point_density
            standardized_path = standardize_point_density(
                input_path=osm_path,
                output_dir=lanelet2_dir,
                gsd_m=0.0269,
            )

            # ═══ 步骤 4/4: 汇总结果 ═══
            QMessageBox.information(
                self, "流水线完成",
                f"步骤 1 — 车道检测:\n"
                f"  {n_dir} 条方向线 → {total} 条车道\n"
                f"  输出: {output_dir}/\n\n"
                f"步骤 2 — Lanelet2 地图:\n"
                f"  {osm_path}\n\n"
                f"步骤 3 — 点密度标准化:\n"
                f"  {standardized_path}"
            )
            self.set_status(f"流水线完成: {total} 条车道, Lanelet2 已生成")

        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "流水线失败", str(e))
            self.set_status(f"流水线失败: {e}")

    # ═══════════════════════════════════════════
    # 操作
    # ═══════════════════════════════════════════

    def do_undo(self):
        # 使用当前步骤的独立撤销栈
        op = self.session.undo(step=self._current_step)
        if op:
            self.apply_all_operations()
            self.set_status(f"撤销 (Step {self._current_step:02d}): {op['type']}")
        else:
            self.set_status(f"Step {self._current_step:02d} 没有可撤销的操作")

    def do_redo(self):
        # 使用当前步骤的独立重做栈
        op = self.session.redo(step=self._current_step)
        if op:
            self.apply_all_operations()
            self.set_status(f"重做 (Step {self._current_step:02d}): {op['type']}")
        else:
            self.set_status(f"Step {self._current_step:02d} 没有可重做的操作")

    def do_save(self):
        path = self.session.save()
        self.set_status(f"已保存: {path}")

    def do_export(self):
        """根据当前步骤导出。"""
        if self._current_step == 2:
            self._export_step2()
        else:
            self._export_step3()

    def _export_step2(self):
        """导出 Step 02 结果。"""
        reply = QMessageBox.question(
            self, "导出 Step 02",
            "导出编辑后的 Mask?\n"
            "将生成 mask_lines.png, scanline_mask.png 等",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
        )
        if reply != QMessageBox.Yes:
            return

        self.session.save()

        direction_lines = self.session.get_direction_lines()
        road_angle = None
        for dl in direction_lines:
            if dl.get("label") == "mainline":
                road_angle = dl.get("angle_deg")
                break

        output_dir = str(Path(self._mask_path).parent)
        try:
            from step02_export import export_final
            results = export_final(
                self.current_mask, self.arrow_mask,
                road_angle_deg=road_angle,
                output_dir=output_dir,
                direction_lines=direction_lines,
            )
            QMessageBox.information(
                self, "导出完成",
                f"已导出到 {output_dir}/\n"
                f"可切换到 Step 03 继续"
            )
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))

    def _export_step3(self):
        """导出 Step 03 结果 (方向线 + 车道结构)。"""
        self.session.save()

        dirs = self.session.get_direction_lines()
        if not dirs:
            QMessageBox.warning(self, "未画方向线",
                                "请先画方向线再导出")
            return

        # 保存方向线到 road_angle.json
        output_dir = Path(self._mask_path).parent.parent
        road_angle = dirs[0].get("angle_deg", 90.0)
        for dl in dirs:
            if dl.get("label") == "mainline":
                road_angle = dl.get("angle_deg")
                break

        import json
        export_data = {
            "road_angle_deg": road_angle,
            "road_angle_rad": float(np.radians(road_angle)),
            "direction_lines": [
                {k: v for k, v in dl.items() if k != "timestamp"}
                for dl in dirs
            ],
        }
        angle_path = str(output_dir / "road_angle.json")
        with open(angle_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)

        QMessageBox.information(
            self, "导出完成",
            f"方向线已保存: {angle_path}\n"
            f"{len(dirs)} 条方向线\n\n"
            f"可运行车道检测查看结果"
        )
        self.set_status(f"已导出 {len(dirs)} 条方向线")

    # ═══════════════════════════════════════════
    # 辅助
    # ═══════════════════════════════════════════

    def set_status(self, text):
        self._status_bar.showMessage(text)

    def _on_mouse_moved(self, x, y):
        ix, iy = int(x), int(y)
        if 0 <= ix < self.w and 0 <= iy < self.h:
            val = self.current_mask[iy, ix] if self.current_mask is not None else 0
            step = f"Step {self._current_step:02d}"
            tool = self.current_tool.name if self.current_tool else "无"
            # 显示当前步骤的操作数
            if self._current_step == 2:
                op_count = self.session.get_step2_count()
            else:
                op_count = self.session.get_step3_count()
            self._status_bar.showMessage(
                f"[{step}] 工具:{tool}  ({ix},{iy})  "
                f"{'■' if val > 0 else '□'}  "
                f"操作:{op_count}"
            )

    def _update_stats(self):
        # 显示各步骤独立的操作数
        n_step2 = self.session.get_step2_count()
        n_step3 = self.session.get_step3_count()
        n_dirs = len(self.session.get_direction_lines())

        parts = [
            f"Step 02 操作: {n_step2}",
            f"Step 03 操作: {n_step3}",
            f"方向线: {n_dirs}",
        ]

        if self.current_mask is not None:
            n_white = (self.current_mask > 0).sum()
            parts.append(f"白色像素: {n_white:,}")

        if self._current_step == 2:
            n_arrows = len(self.session.get_arrow_regions())
            n_bridges = len(self.session.get_bridges())
            parts.extend([
                f"箭头区域: {n_arrows}",
                f"填充区域: {n_bridges}",
            ])

        self._stats_label.setText("\n".join(parts))

    def closeEvent(self, event):
        self.session.save()
        n_step2 = self.session.get_step2_count()
        n_step3 = self.session.get_step3_count()
        print(f"[editor] 已保存: {self.session_path} (Step 02: {n_step2}, Step 03: {n_step3})")
        event.accept()


# ═══════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="标线编辑器")
    parser.add_argument("--index", required=True, help="指数图 PNG")
    parser.add_argument("--mask", required=True, help="Mask PNG")
    parser.add_argument("--session", default=None, help="会话文件")
    parser.add_argument("--step", type=int, default=2,
                        choices=[2, 3], help="初始步骤 (2或3)")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    editor = Step02Editor(
        index_path=args.index,
        mask_path=args.mask,
        session_path=args.session,
        initial_step=args.step,
    )
    editor.showMaximized()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
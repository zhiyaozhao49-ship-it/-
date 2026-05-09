# src/map/step02_canvas.py
"""
可缩放/平移的图像画布，支持多层叠加显示。

层结构 (从底到顶):
  1. 彩色指数图 (底图)
  2. Mask 叠加 (半透明红色/蓝色)
  3. 标注层 (桥接线绿色、箭头区域蓝色边框)
  4. 交互层 (当前正在画的临时图形)
"""

from PyQt5.QtWidgets import (
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem
)
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QBrush
from PyQt5.QtCore import Qt, QRectF, pyqtSignal, QPointF
import numpy as np
import cv2


def numpy_to_qimage(arr):
    """numpy BGR/BGRA/Gray → QImage"""
    if arr.ndim == 2:
        h, w = arr.shape
        return QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
    elif arr.shape[2] == 3:
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        bytes_per_line = 3 * w
        return QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
    elif arr.shape[2] == 4:
        rgba = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
        h, w, _ = rgba.shape
        bytes_per_line = 4 * w
        return QImage(rgba.data, w, h, bytes_per_line, QImage.Format_RGBA8888)


def make_mask_overlay(mask, arrow_mask=None, alpha=100):
    """
    将 mask 转为半透明 RGBA 图像用于叠加显示。
    普通标线 = 红色，箭头区域 = 蓝色。
    """
    h, w = mask.shape
    overlay = np.zeros((h, w, 4), dtype=np.uint8)

    # 普通标线: 红色
    line_pixels = mask > 0
    if arrow_mask is not None:
        arrow_pixels = arrow_mask > 0
        line_pixels = line_pixels & ~arrow_pixels
        # 箭头区域: 蓝色
        overlay[arrow_pixels & (mask > 0)] = [0, 0, 255, alpha]

    overlay[line_pixels] = [255, 0, 0, alpha]
    return overlay


class ImageCanvas(QGraphicsView):
    """
    可缩放/平移的大图画布。

    Signals
    -------
    mouse_moved(x, y)      图像坐标
    mouse_pressed(x, y)    图像坐标
    mouse_released(x, y)   图像坐标
    """
    mouse_moved = pyqtSignal(float, float)
    mouse_pressed = pyqtSignal(float, float, int)   # x, y, button
    mouse_released = pyqtSignal(float, float, int)
    mouse_double_clicked = pyqtSignal(float, float, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        # 渲染设置
        self.setRenderHints(
            QPainter.Antialiasing | QPainter.SmoothPixmapTransform
        )
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)

        # 图层
        self._bg_item = None        # 底图
        self._overlay_item = None   # Mask叠加
        self._annotation_item = None  # 标注层

        # 平移状态
        self._panning = False
        self._pan_start = None

        # 当前工具回调
        self._tool = None

        # 记录数据引用
        self._bgr = None
        self._qimg_bg = None

    def set_background(self, bgr):
        """设置彩色指数图作为底图。"""
        self._bgr = bgr.copy()
        qimg = numpy_to_qimage(bgr)
        # 必须保持引用，否则 QImage 数据被 GC
        self._qimg_bg = qimg.copy()
        pixmap = QPixmap.fromImage(self._qimg_bg)

        if self._bg_item:
            self._scene.removeItem(self._bg_item)
        self._bg_item = QGraphicsPixmapItem(pixmap)
        self._bg_item.setZValue(0)
        self._scene.addItem(self._bg_item)
        self._scene.setSceneRect(QRectF(pixmap.rect()))

    def update_overlay(self, mask, arrow_mask=None):
        """更新 Mask 叠加层。"""
        overlay_bgra = make_mask_overlay(mask, arrow_mask, alpha=100)
        rgba = cv2.cvtColor(overlay_bgra, cv2.COLOR_BGRA2RGBA)
        h, w = mask.shape
        qimg = QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
        pixmap = QPixmap.fromImage(qimg)

        if self._overlay_item:
            self._scene.removeItem(self._overlay_item)
        self._overlay_item = QGraphicsPixmapItem(pixmap)
        self._overlay_item.setZValue(1)
        self._scene.addItem(self._overlay_item)

    def update_annotations(self, annotation_image):
        """
        更新标注层 (桥接线、箭头边框等)。
        annotation_image: (H, W, 4) BGRA uint8
        """
        rgba = cv2.cvtColor(annotation_image, cv2.COLOR_BGRA2RGBA)
        h, w = rgba.shape[:2]
        qimg = QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
        pixmap = QPixmap.fromImage(qimg)

        if self._annotation_item:
            self._scene.removeItem(self._annotation_item)
        self._annotation_item = QGraphicsPixmapItem(pixmap)
        self._annotation_item.setZValue(2)
        self._scene.addItem(self._annotation_item)

    def set_tool(self, tool):
        """设置当前工具 (或 None)。"""
        self._tool = tool

    def fit_in_view(self):
        """缩放到适应窗口。"""
        if self._bg_item:
            self.fitInView(self._bg_item, Qt.KeepAspectRatio)

    # ── 事件处理 ──

    def _to_scene_pos(self, event):
        """将鼠标事件坐标转为场景(图像)坐标。"""
        pos = self.mapToScene(event.pos())
        return pos.x(), pos.y()

    def wheelEvent(self, event):
        """滚轮缩放。"""
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return

        x, y = self._to_scene_pos(event)
        self.mouse_pressed.emit(x, y, event.button())
        if self._tool:
            self._tool.on_press(x, y, event.button())

    def mouseMoveEvent(self, event):
        if self._panning and self._pan_start is not None:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            return

        x, y = self._to_scene_pos(event)
        self.mouse_moved.emit(x, y)
        if self._tool:
            self._tool.on_move(x, y)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            return

        x, y = self._to_scene_pos(event)
        self.mouse_released.emit(x, y, event.button())
        if self._tool:
            self._tool.on_release(x, y, event.button())

    def mouseDoubleClickEvent(self, event):
        x, y = self._to_scene_pos(event)
        self.mouse_double_clicked.emit(x, y, event.button())
        if self._tool:
            self._tool.on_double_click(x, y, event.button())

    def keyPressEvent(self, event):
        if self._tool:
            self._tool.on_key(event.key())
        super().keyPressEvent(event)
# src/map/step02_export.py
"""
Phase C: 导出最终 Mask + 分层 + 方向线信息。
"""

import cv2
import numpy as np
import json
from pathlib import Path


def export_final(edited_mask, arrow_mask, road_angle_deg=None,
                 output_dir="outputs/map/masks",
                 direction_lines=None):
    """
    导出最终 Mask 及分层结果。

    Parameters
    ----------
    edited_mask      : (H, W) uint8
    arrow_mask       : (H, W) uint8
    road_angle_deg   : float or None
    output_dir       : str
    direction_lines  : list of dict, 方向线数据
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. 保存编辑后 Mask
    cv2.imwrite(str(out / "binary_mask_edited.png"), edited_mask)
    print(f"[export] binary_mask_edited.png  "
          f"({(edited_mask > 0).sum():,} px)")

    # 2. 分离 Lines / Blobs
    mask_lines = edited_mask.copy()
    mask_blobs = np.zeros_like(edited_mask)

    if arrow_mask is not None and arrow_mask.any():
        arrow_region = arrow_mask > 0
        mask_blobs[arrow_region & (edited_mask > 0)] = 255
        mask_lines[arrow_region] = 0

    cv2.imwrite(str(out / "mask_lines.png"), mask_lines)
    cv2.imwrite(str(out / "mask_blobs.png"), mask_blobs)

    # 3. road_angle
    if road_angle_deg is None:
        road_angle_deg = _compute_road_angle(mask_lines)
    print(f"[export] road_angle = {road_angle_deg:.2f}°")

    # 4. scanline_mask（线条 + 块状物直接合并）
    scanline_mask = cv2.bitwise_or(mask_lines, mask_blobs)
    cv2.imwrite(str(out / "scanline_mask.png"), scanline_mask)
    print(f"[export] scanline_mask.png  "
          f"({(scanline_mask > 0).sum():,} px)")

    # 5. 保存 road_angle + direction_lines
    road_angle_rad = float(np.radians(road_angle_deg))
    export_data = {
        "road_angle_deg": road_angle_deg,
        "road_angle_rad": road_angle_rad,
        "tilt_from_vertical_deg": 90.0 - abs(road_angle_deg),
    }

    if direction_lines:
        export_data["direction_lines"] = direction_lines

    angle_path = str(out.parent / "road_angle.json")
    with open(angle_path, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)
    print(f"[export] road_angle.json  "
          f"({len(direction_lines or [])} 条方向线)")

    return {
        "edited_mask_path": str(out / "binary_mask_edited.png"),
        "scanline_mask_path": str(out / "scanline_mask.png"),
        "lines_path": str(out / "mask_lines.png"),
        "blobs_path": str(out / "mask_blobs.png"),
        "road_angle_deg": road_angle_deg,
        "road_angle_path": angle_path,
    }


def _compute_road_angle(mask):
    """从最大连通域计算道路方向角。"""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    if n_labels <= 1:
        return 90.0

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = np.argmax(areas) + 1

    pts = np.column_stack(np.where(labels == largest))
    if len(pts) < 10:
        return 90.0

    pts_xy = pts[:, ::-1].reshape(-1, 1, 2).astype(np.float32)
    line = cv2.fitLine(pts_xy, cv2.DIST_L2, 0, 0.01, 0.01)
    vx, vy = float(line[0]), float(line[1])
    return float(np.degrees(np.arctan2(vy, vx)))
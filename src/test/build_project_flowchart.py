# -*- coding: utf-8 -*-
"""
Build a project-specific scientific flowchart for the contest report.

The figure uses real outputs from this repository:
orthomosaic/mask results, Lanelet2 map overlays, registration/trajectory
outputs, and safety-analysis statistics. It does not run the processing
pipeline or change upstream data.

Usage:
    python src/test/build_project_flowchart.py --output out/project_actual_flowchart.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


NAVY = "#0B3A70"
BLUE = "#1F77B4"
LIGHT_BLUE = "#EAF3FF"
GREEN = "#1B9E77"
ORANGE = "#F0A202"
RED = "#D95F02"
PURPLE = "#6A51A3"
GRAY = "#EEF3F8"
INK = "#102033"
MUTED = "#53657A"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


F_TITLE = font(46, True)
F_PANEL_TITLE = font(26, True)
F_SUBTITLE = font(21, True)
F_BODY = font(18)
F_SMALL = font(15)
F_NUMBER = font(38, True)
F_METRIC = font(20, True)


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def draw_centered(draw: ImageDraw.ImageDraw, xywh, text: str, fnt, fill=INK):
    x, y, w, h = xywh
    tw, th = text_size(draw, text, fnt)
    draw.text((x + (w - tw) / 2, y + (h - th) / 2 - 2), text, font=fnt, fill=fill)


def draw_multiline_center(draw, xywh, lines, fnt, fill=INK, line_gap=5):
    x, y, w, h = xywh
    sizes = [text_size(draw, line, fnt) for line in lines]
    total_h = sum(s[1] for s in sizes) + line_gap * (len(lines) - 1)
    cy = y + (h - total_h) / 2
    for line, (tw, th) in zip(lines, sizes):
        draw.text((x + (w - tw) / 2, cy), line, font=fnt, fill=fill)
        cy += th + line_gap


def rounded(draw, box, radius=18, fill="white", outline=NAVY, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def load_crop(path: Path, size: tuple[int, int], *, border=0, darken=False) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img = ImageOps.fit(img, size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    if darken:
        overlay = Image.new("RGB", img.size, (10, 20, 35))
        img = Image.blend(img, overlay, 0.13)
    if border:
        img = ImageOps.expand(img, border=border, fill="white")
    return img


def require(root: Path, rel_paths: list[str]) -> list[Path]:
    paths = [root / p for p in rel_paths]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("缺少流程图输入素材:\n" + "\n".join(str(p) for p in missing))
    return paths


def paste_image(canvas: Image.Image, img: Image.Image, xy: tuple[int, int], outline="#D4DFEC"):
    x, y = xy
    canvas.paste(img, (x, y))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((x, y, x + img.width, y + img.height), radius=8, outline=outline, width=2)


def pill(draw, xy, text, fill, fnt=F_SMALL, pad_x=12, pad_y=7):
    x, y = xy
    tw, th = text_size(draw, text, fnt)
    box = (x, y, x + tw + pad_x * 2, y + th + pad_y * 2)
    draw.rounded_rectangle(box, radius=12, fill=fill)
    draw.text((x + pad_x, y + pad_y - 1), text, font=fnt, fill="white")
    return box


def arrow(draw, start, end, color=NAVY, width=7):
    draw.line((start, end), fill=color, width=width)
    ex, ey = end
    sx, sy = start
    if ex >= sx:
        pts = [(ex, ey), (ex - 22, ey - 12), (ex - 22, ey + 12)]
    else:
        pts = [(ex, ey), (ex + 22, ey - 12), (ex + 22, ey + 12)]
    draw.polygon(pts, fill=color)


def build(root: Path, output: Path) -> None:
    (
        mask_path,
        lane_path,
        traj_path,
        safety_path,
        stats_path,
        bridge_path,
        lane_struct_path,
        speed_path,
    ) = require(
        root,
        [
            "out/contest_assets/binary_mask_edited_small.png",
            "out/contest_assets/lanelet2_standardized_overlay_small.png",
            "out/contest_assets/fig3b_trajectories_competition.jpg",
            "out/contest_assets/fig4_anomaly_overlay_competition.jpg",
            "out/contest_assets/anomaly_event_stats.png",
            "outputs/paper_assets/fig2a_mask_lines_bridged_focus_rot.png",
            "outputs/paper_assets/fig2b_all_lanes_visualization_focus_rot.png",
            "out/contest_assets/phase4_speed_curves_focus.png",
        ],
    )

    W, H = 2400, 1220
    canvas = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)

    # Header.
    draw.rectangle((0, 0, W, 96), fill="#F3F8FE")
    draw_centered(draw, (0, 16, W, 54), "合流区车道级建模与微观轨迹安全分析技术流程", F_TITLE, NAVY)
    draw_centered(draw, (0, 66, W, 26), "正射影像建模  ·  无人机视频配准  ·  Frenet 轨迹投影  ·  TTC/PET 安全评价", F_BODY, MUTED)

    panel_y, panel_h = 118, 835
    margin, gap = 20, 18
    panel_w = (W - 2 * margin - 3 * gap) // 4
    panels = []
    colors = [BLUE, GREEN, ORANGE, RED]
    titles = [
        "航拍底图与车道线提取",
        "Lanelet2 车道级建模",
        "视频配准、检测与轨迹映射",
        "微观交通安全分析",
    ]
    for i in range(4):
        x = margin + i * (panel_w + gap)
        panels.append((x, panel_y, panel_w, panel_h))
        rounded(draw, (x, panel_y, x + panel_w, panel_y + panel_h), 18, "#FFFFFF", colors[i], 3)
        draw.ellipse((x + 16, panel_y + 14, x + 72, panel_y + 70), fill=NAVY)
        draw_centered(draw, (x + 16, panel_y + 15, 56, 50), str(i + 1), F_NUMBER, "white")
        draw_multiline_center(draw, (x + 78, panel_y + 16, panel_w - 92, 52), [titles[i]], F_PANEL_TITLE, NAVY)

    for i in range(3):
        x1 = panels[i][0] + panels[i][2] + 4
        y = panel_y + panel_h // 2
        x2 = panels[i + 1][0] - 4
        arrow(draw, (x1, y), (x2, y), NAVY, 8)

    # Panel 1: mask extraction and correction.
    x, y, w, h = panels[0]
    mask = load_crop(mask_path, (w - 42, 430), darken=True)
    paste_image(canvas, mask, (x + 21, y + 88))
    pill(draw, (x + 34, y + 103), "编辑后标线 mask", BLUE)
    bridge = load_crop(bridge_path, ((w - 54) // 2, 150), darken=True)
    lane_struct = load_crop(lane_struct_path, ((w - 54) // 2, 150), darken=True)
    paste_image(canvas, bridge, (x + 21, y + 545))
    paste_image(canvas, lane_struct, (x + 33 + bridge.width, y + 545))
    pill(draw, (x + 28, y + 704), "断裂桥接", ORANGE)
    pill(draw, (x + 43 + bridge.width, y + 704), "车道结构识别", GREEN)
    draw_multiline_center(draw, (x + 24, y + 744, w - 48, 64), ["HSV 阈值提取  +  交互式擦除/补线", "复杂导流区边界人工校正"], F_BODY, INK)

    # Panel 2: Lanelet2 model.
    x, y, w, h = panels[1]
    lane = load_crop(lane_path, (w - 42, 560), darken=False)
    paste_image(canvas, lane, (x + 21, y + 88))
    pill(draw, (x + 34, y + 103), "标准化 Lanelet2 叠加", GREEN)
    draw.rectangle((x + 38, y + 682, x + w - 38, y + 804), fill="#F7FBFF", outline="#D9E5F2", width=2)
    items = [
        ("7", "lanelet"),
        ("10", "关键路段单元"),
        ("490", "地图节点"),
        ("0.0269", "m GSD"),
    ]
    cell_w = (w - 92) // 2
    for idx, (num, lab) in enumerate(items):
        cx = x + 52 + (idx % 2) * (cell_w + 12)
        cy = y + 696 + (idx // 2) * 50
        draw.text((cx, cy), num, font=F_METRIC, fill=NAVY)
        draw.text((cx + 118, cy + 3), lab, font=F_BODY, fill=MUTED)
    pill(draw, (x + 48, y + 815), "车道边界 / 中心线 / 前后继拓扑", GREEN)

    # Panel 3: video registration and trajectories.
    x, y, w, h = panels[2]
    traj = load_crop(traj_path, (w - 42, 360), darken=False)
    paste_image(canvas, traj, (x + 21, y + 88))
    pill(draw, (x + 34, y + 103), "轨迹映射到统一坐标系", ORANGE)
    speed = load_crop(speed_path, (w - 42, 214), darken=False)
    paste_image(canvas, speed, (x + 21, y + 474))
    pill(draw, (x + 34, y + 489), "速度曲线与轨迹质量复核", BLUE)
    draw.rectangle((x + 38, y + 718, x + w - 38, y + 812), fill="#FFF8E6", outline="#F4D48B", width=2)
    draw_multiline_center(draw, (x + 48, y + 724, w - 96, 74), ["粗配准 → 特征匹配 → 逐帧稳定", "YOLOv8 + ByteTrack → Frenet 投影"], F_BODY, INK)
    pill(draw, (x + 48, y + 822), "36055 帧稳定配准    543 条轨迹复核", ORANGE)

    # Panel 4: safety analysis.
    x, y, w, h = panels[3]
    safety = load_crop(safety_path, (w - 42, 360), darken=False)
    stats = load_crop(stats_path, (w - 42, 250), darken=False)
    paste_image(canvas, safety, (x + 21, y + 88))
    pill(draw, (x + 34, y + 103), "异常事件空间分布", RED)
    paste_image(canvas, stats, (x + 21, y + 472))
    pill(draw, (x + 34, y + 487), "事件类别统计", BLUE)
    draw.rectangle((x + 42, y + 746, x + w - 42, y + 814), fill="#FFF4EF", outline="#F0C0AE", width=2)
    draw_multiline_center(draw, (x + 52, y + 752, w - 104, 48), ["N = 4602；合流相关事件 2761 次", "用于冲突识别、局部复核与仿真标定"], F_BODY, INK)
    pill(draw, (x + 48, y + 824), "TTC / PET / 间隙接受分析", RED)

    # Bottom consistency band.
    band_y = 974
    rounded(draw, (20, band_y, W - 20, band_y + 150), 18, "#F8FBFF", NAVY, 2)
    draw_centered(draw, (20, band_y + 12, W - 40, 28), "数据融合与一致性保障", F_PANEL_TITLE, NAVY)
    checks = [
        ("时空对齐", "视频帧、SRT 与正射图坐标统一"),
        ("模型一致性", "Lanelet2 拓扑关系与道路几何互证"),
        ("轨迹一致性", "检测 ID 保持、平滑与异常剔除"),
        ("质量控制", "配准质量、轨迹异常和事件复核"),
    ]
    box_w = 520
    start_x = 58
    for i, (head, body) in enumerate(checks):
        bx = start_x + i * (box_w + 54)
        by = band_y + 54
        draw.rounded_rectangle((bx, by, bx + box_w, by + 70), radius=14, fill="white", outline="#9CB8D6", width=2)
        draw.ellipse((bx + 18, by + 18, bx + 52, by + 52), outline=colors[i], width=4)
        draw.text((bx + 68, by + 13), head, font=F_METRIC, fill=NAVY)
        draw.text((bx + 68, by + 42), body, font=F_SMALL, fill=MUTED)
        if i < len(checks) - 1:
            arrow(draw, (bx + box_w + 12, by + 35), (bx + box_w + 42, by + 35), "#7FA2C8", 5)

    # Legend.
    legend_y = 1144
    legend = [
        (BLUE, "标线/地图提取"),
        (GREEN, "车道级拓扑"),
        (ORANGE, "轨迹与运行状态"),
        (RED, "安全风险事件"),
    ]
    lx = 730
    for color, lab in legend:
        draw.rounded_rectangle((lx, legend_y, lx + 34, legend_y + 18), radius=3, fill=color, outline=color)
        draw.text((lx + 44, legend_y - 3), lab, font=F_SMALL, fill=MUTED)
        lx += 245

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(f"[ok] {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build project-specific report flowchart.")
    parser.add_argument("--root", default=None, help="Project root, defaults to this file's repo root.")
    parser.add_argument("--output", default="out/project_actual_flowchart.png", help="Output PNG path.")
    args = parser.parse_args()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[2]
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    build(root, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# run_pipeline.py
"""
主流程: Step 1 → Step 2 → Step 3 自动衔接

关键: 中间文件用 PNG 传递, 避免 cv2 直接读 GeoTIFF

用法:
    python run_pipeline.py              # 执行 Step 1 + 2a，然后启动 GUI
    python run_pipeline.py --step 3     # 直接启动 Step 3 模式的 GUI
    python run_pipeline.py --no-gui     # 只执行 Step 1 + 2a，不启动 GUI
"""

import sys
import yaml
import cv2
import numpy as np
import argparse
from pathlib import Path

from src.map.step01_load import load_index_map, save_bgr_png, CoordinateSystem
from src.map.step02_extract import extract_markings


def run_step01_and_step02(config_path="configs/project.yaml"):
    """执行 Step 1 加载 + Step 2 提取。"""

    # ══════════════════════════════════════
    # 加载配置
    # ══════════════════════════════════════
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tif_path = cfg.get("input", {}).get("index_map", "data/index_map.tif")
    output_dir = Path(cfg.get("output", {}).get("dir", "outputs/map"))
    masks_dir = output_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    # ══════════════════════════════════════
    # Step 1: 用 rasterio 加载 GeoTIFF
    # ══════════════════════════════════════
    print("=" * 60)
    print("Step 1: 加载彩色指数图")
    print("=" * 60)

    bgr, alpha, meta = load_index_map(tif_path)

    # ── 关键: 保存为 PNG 中转文件 ──
    # 后续所有步骤（包括 GUI 编辑器）都从这个 PNG 读取
    # 保证分辨率一致
    png_path = str(output_dir / "color_index.png")
    save_bgr_png(bgr, alpha, png_path)

    # 同时保存纯 Alpha 通道
    alpha_path = str(masks_dir / "alpha.png")
    cv2.imwrite(alpha_path, alpha)

    # ── 验证尺寸一致性 ──
    expected_shape = (meta["height"], meta["width"])
    assert bgr.shape[:2] == expected_shape, (
        f"BGR 尺寸 {bgr.shape[:2]} != TIF 元数据 {expected_shape}"
    )
    assert alpha.shape == expected_shape, (
        f"Alpha 尺寸 {alpha.shape} != TIF 元数据 {expected_shape}"
    )
    print(f"[pipeline] ✓ 尺寸验证通过: {expected_shape[1]} x {expected_shape[0]}")

    # ══════════════════════════════════════
    # Step 2a: HSV 阈值提取
    # ══════════════════════════════════════
    print("\n" + "=" * 60)
    print("Step 2a: HSV 阈值提取")
    print("=" * 60)

    cfg_thresh = cfg.get("threshold", {}).get("marking", {})
    cfg_morph = cfg.get("morphology", {})

    mask = extract_markings(bgr, alpha, cfg_thresh, cfg_morph)

    # 保存原始 Mask
    raw_mask_path = str(masks_dir / "raw_mask.png")
    cv2.imwrite(raw_mask_path, mask)

    # ── 再次验证 ──
    assert mask.shape == expected_shape, (
        f"Mask 尺寸 {mask.shape} != 期望 {expected_shape}"
    )
    print(f"[pipeline] ✓ Mask 尺寸验证通过: {mask.shape}")
    print(f"[pipeline] raw_mask 已保存: {raw_mask_path}")

    # ══════════════════════════════════════
    # Step 2b: 启动交互式编辑器
    # ══════════════════════════════════════
    print("\n" + "=" * 60)
    print("Step 2b: 启动交互式编辑器")
    print("=" * 60)

    return {
        "bgr": bgr,
        "alpha": alpha,
        "meta": meta,
        "mask": mask,
        "png_path": png_path,
        "raw_mask_path": raw_mask_path,
    }


def launch_gui(index_path, mask_path, step=2, session_path=None):
    """
    启动 GUI 编辑器。

    Parameters
    ----------
    index_path   : str, 指数图 PNG 路径
    mask_path    : str, Mask PNG 路径
    step         : int, 初始步骤 (2 或 3)
    session_path : str or None, 会话文件路径
    """
    # 添加 src/map 目录到 Python 路径
    src_dir = Path(__file__).parent / "src" / "map"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from PyQt5.QtWidgets import QApplication
    from step02_editor import Step02Editor

    app = QApplication(sys.argv)
    editor = Step02Editor(
        index_path=index_path,
        mask_path=mask_path,
        session_path=session_path,
        initial_step=step
    )
    editor.show()

    print(f"[GUI] 启动编辑器: step={step}")
    print(f"  指数图: {index_path}")
    print(f"  Mask: {mask_path}")

    sys.exit(app.exec_())


def main():
    """主入口函数。"""
    parser = argparse.ArgumentParser(
        description="道路标线检测与车道识别系统"
    )
    parser.add_argument(
        "--step", type=int, default=2, choices=[2, 3],
        help="初始步骤 (2=编辑模式, 3=车道检测模式), 默认 2"
    )
    parser.add_argument(
        "--no-gui", action="store_true",
        help="只执行 Step 1 + 2a，不启动 GUI"
    )
    parser.add_argument(
        "--index", type=str, default=None,
        help="直接指定指数图路径 (跳过 Step 1 + 2a)"
    )
    parser.add_argument(
        "--mask", type=str, default=None,
        help="直接指定 Mask 路径 (跳过 Step 1 + 2a)"
    )
    parser.add_argument(
        "--session", type=str, default=None,
        help="会话文件路径"
    )
    parser.add_argument(
        "--config", type=str, default="configs/project.yaml",
        help="配置文件路径, 默认 configs/project.yaml"
    )

    args = parser.parse_args()

    # ══════════════════════════════════════
    # 模式 1: 直接启动 GUI (跳过 Step 1 + 2a)
    # ══════════════════════════════════════
    if args.index and args.mask:
        launch_gui(
            index_path=args.index,
            mask_path=args.mask,
            step=args.step,
            session_path=args.session
        )
        return

    # ══════════════════════════════════════
    # 模式 2: 执行 Step 1 + 2a
    # ══════════════════════════════════════
    result = run_step01_and_step02(args.config)

    # ══════════════════════════════════════
    # 是否启动 GUI
    # ══════════════════════════════════════
    if args.no_gui:
        print("\n[pipeline] 完成 (不启动 GUI)")
        print(f"  指数图: {result['png_path']}")
        print(f"  Mask: {result['raw_mask_path']}")
    else:
        launch_gui(
            index_path=result["png_path"],
            mask_path=result["raw_mask_path"],
            step=args.step,
            session_path=args.session
        )


if __name__ == "__main__":
    main()
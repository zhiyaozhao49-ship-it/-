# -*- coding: utf-8 -*-
"""
Phase 1 Level 1 批量处理: 自动匹配 MP4-SRT 对并逐个运行 GPS 粗对齐。

用法:
    python src/vedio/phase1_level1_batch.py \
        --srt-dir data/vedio \
        --ortho data/orthomosaic_utm.tif \
        --save-dir outputs/vedio \
        [--resolution 4K] [--altitude 198.0] [--config config.yaml]
"""

import argparse
import cv2
from pathlib import Path
from phase1_level1_gps import run_level1, load_config


def extract_ref_frame(mp4_path, frame_idx, save_path, save_dir=None):
    """优先从 undistorted 目录获取已掩码帧，不存在时回退到从 MP4 抽取。

    Parameters
    ----------
    mp4_path : str or Path
        MP4 视频文件路径。
    frame_idx : int
        目标帧号 (1-based, 与 SRT SrtCnt 对应)。
    save_path : str or Path
        输出图片保存路径。
    save_dir : str or Path, optional
        输出根目录 (如 outputs/vedio)，用于定位 undistorted 子目录。
    """
    import shutil

    stem = Path(mp4_path).stem  # e.g. "DJI_0980"
    frame_name = f"{frame_idx:06d}.jpg"

    # 优先尝试 undistorted 目录（已去畸变 + ROI 掩码）
    if save_dir is not None:
        undistorted_path = Path(save_dir) / stem / "undistorted" / frame_name
        if undistorted_path.exists():
            shutil.copy2(str(undistorted_path), str(save_path))
            print(f"[extract_ref_frame] 从 undistorted 拷贝参考帧 #{frame_idx} -> {save_path}")
            return cv2.imread(str(save_path))

    # 回退：从原始 MP4 抽取
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {mp4_path}")

    # cv2 使用 0-based 帧索引
    pos = frame_idx - 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise RuntimeError(f"无法读取视频帧 #{frame_idx} (pos={pos})")

    cv2.imwrite(str(save_path), frame)
    print(f"[extract_ref_frame] 从 MP4 抽取参考帧 #{frame_idx} -> {save_path}")
    return frame


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1 Level 1 批量处理: GPS 粗对齐"
    )
    parser.add_argument(
        "--srt-dir", type=str, default="data/vedio",
        help="包含 SRT 和 MP4 文件的目录"
    )
    parser.add_argument(
        "--ortho", type=str, default="data/orthomosaic_utm.tif",
        help="正射 GeoTIFF 文件路径"
    )
    parser.add_argument(
        "--save-dir", type=str, default="outputs/vedio",
        help="输出根目录, 每个视频创建子目录"
    )
    parser.add_argument(
        "--resolution", type=str, default=None,
        help="视频分辨率: 4K / 5.1K (默认从 YAML 配置读取, 回退 4K)"
    )
    parser.add_argument(
        "--altitude", type=float, default=None,
        help="飞行高度 (米), 不指定则从 SRT 读取"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="YAML 配置文件路径 (可选)"
    )
    args = parser.parse_args()

    # 加载配置
    if args.config:
        cfg = load_config(args.config)
    else:
        # 自动查找项目配置文件
        _default_yaml = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'
        cfg = load_config(str(_default_yaml)) if _default_yaml.exists() else {}
        if cfg:
            print(f"[batch] 自动加载配置: {_default_yaml}")

    # 从 YAML 配置读取分辨率（仅在 CLI 未显式指定时覆盖）
    if args.resolution is None:
        yaml_resolution = cfg.get('video', {}).get('resolution', None)
        if yaml_resolution is not None:
            args.resolution = yaml_resolution
            print(f"[batch] 从 YAML 配置读取分辨率: {args.resolution}")
        else:
            args.resolution = "4K"
            print(f"[batch] 使用默认分辨率: {args.resolution}")

    srt_dir = Path(args.srt_dir)
    save_dir = Path(args.save_dir)

    # 查找所有 MP4 文件, 匹配同名 SRT
    mp4_files = sorted(srt_dir.glob("*.MP4"))
    if not mp4_files:
        # 也尝试小写
        mp4_files = sorted(srt_dir.glob("*.mp4"))

    if not mp4_files:
        print(f"[batch] 未找到 MP4 文件: {srt_dir}")
        return

    print(f"[batch] 找到 {len(mp4_files)} 个视频文件")

    tasks = []
    for mp4 in mp4_files:
        srt_path = mp4.with_suffix(".SRT")
        if not srt_path.exists():
            srt_path = mp4.with_suffix(".srt")
        if srt_path.exists():
            tasks.append((mp4, srt_path))
        else:
            print(f"[batch] 跳过 {mp4.name}: 未找到对应 SRT 文件")

    print(f"[batch] 匹配到 {len(tasks)} 个 MP4-SRT 对:")
    for mp4, srt in tasks:
        print(f"  {mp4.name} <-> {srt.name}")

    # 逐个处理 (run_level1 内部会预加载正射图)
    success = 0
    failed = []
    for i, (mp4, srt) in enumerate(tasks):
        stem = mp4.stem  # e.g. "DJI_0980"
        out_dir = save_dir / stem
        print(f"\n{'='*60}")
        print(f"[batch] ({i+1}/{len(tasks)}) 处理: {stem}")
        print(f"{'='*60}")
        try:
            result = run_level1(
                srt_path=str(srt),
                ortho_path=args.ortho,
                video_resolution=args.resolution,
                altitude=args.altitude,
                config=cfg,
            )
            # 保存结果
            import numpy as np
            out_dir.mkdir(parents=True, exist_ok=True)

            np.save(str(out_dir / "H_coarse.npy"), result["H_coarse"])
            cv2.imwrite(str(out_dir / "ortho_crop.png"), result["ortho_crop"])
            np.savez(str(out_dir / "crop_params.npz"),
                     crop_offset=np.array(result["crop_offset"]),
                     crop_scale=result["crop_scale"],
                     gsd_video=result["gsd_video"])

            # 保存正射图仿射变换参数 (Level 3 需要)
            ortho_tf = result["ortho_metadata"]["transform"]
            np.save(str(out_dir / "ortho_transform.npy"),
                    np.array([ortho_tf.a, ortho_tf.b, ortho_tf.c,
                              ortho_tf.d, ortho_tf.e, ortho_tf.f]))

            # 抽取参考帧（优先从 undistorted 目录拷贝已掩码帧）
            ref_frame_idx = result["ref_frame"]["frame_idx"]
            extract_ref_frame(mp4, ref_frame_idx, out_dir / "ref_frame.png",
                              save_dir=save_dir)

            print(f"[batch] {stem} 完成, 结果保存到: {out_dir}")
            success += 1
        except Exception as e:
            print(f"[batch] {stem} 失败: {e}")
            failed.append((stem, str(e)))

    # 汇总
    print(f"\n{'='*60}")
    print(f"[batch] 全部完成: {success}/{len(tasks)} 成功")
    if failed:
        print(f"[batch] 失败列表:")
        for name, err in failed:
            print(f"  {name}: {err}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

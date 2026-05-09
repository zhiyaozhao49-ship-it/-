# -*- coding: utf-8 -*-
"""
Phase 2.5: 正射图覆盖区域掩膜

对去畸变后的帧应用正射图有效覆盖区域掩膜：
  - 正射图非黑色区域对应的帧像素 → 保留
  - 其他区域 → 置黑

利用 Phase 2 产出的 frame_transforms.npy (H_frame_to_ortho) 将正射图掩膜
反投影到每帧的像素坐标系，仅保留有正射图数据覆盖的区域。

输出:
  outputs/vedio/<video>/undistorted_mask/ — 掩膜后的帧序列

前置:
  phase2_stabilize.py → frame_transforms.npy (每帧→正射图的 H)
  正射图文件 (GeoTIFF / TIFF / PNG)
"""

import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import yaml

from preload_utils import preload_frames_raw, decode_frame


def build_ortho_valid_mask(ortho_path, black_thresh=5, expand_radius=3):
    """
    加载正射图，生成有效区域掩膜（非黑色像素 = 有效）.

    Parameters
    ----------
    ortho_path : str or Path
        正射图路径 (GeoTIFF / TIFF / PNG)
    black_thresh : int
        低于此灰度值视为黑色无效区域
    expand_radius : int
        有效区域外扩半径（像素），补偿 warp 插值边缘

    Returns
    -------
    mask : ndarray (H, W), uint8, 255=有效
    """
    ortho_path = Path(ortho_path)
    if not ortho_path.exists():
        raise FileNotFoundError(f"[mask] 正射图不存在: {ortho_path}")

    ortho_img = cv2.imread(str(ortho_path), cv2.IMREAD_GRAYSCALE)
    if ortho_img is None:
        try:
            import tifffile
            ortho_img = tifffile.imread(str(ortho_path))
            if ortho_img.ndim == 3:
                ortho_img = cv2.cvtColor(ortho_img[..., :3], cv2.COLOR_RGB2GRAY)
            ortho_img = ortho_img.astype(np.uint8)
        except ImportError:
            raise IOError(
                f"[mask] 无法读取正射图 (cv2 和 tifffile 均失败): {ortho_path}\n"
                f"  提示: pip install tifffile"
            )

    h, w = ortho_img.shape[:2]
    print(f"[mask] 正射图尺寸: {w}x{h}")

    # 非黑色 = 有效
    mask = (ortho_img > black_thresh).astype(np.uint8) * 255

    # 腐蚀去除正射图边缘伪影
    if expand_radius > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * expand_radius + 1, 2 * expand_radius + 1)
        )
        mask = cv2.dilate(mask, kernel, iterations=1)

    valid_pct = (mask > 0).sum() / mask.size * 100
    print(f"[mask] 正射图有效区域: {valid_pct:.1f}% "
          f"({(mask > 0).sum()}/{mask.size} 像素)")

    return mask


# ---- 多进程 Worker ----
_worker_ortho_mask = None
_worker_frame_cache = None


def _init_worker(ortho_mask, frame_cache=None):
    """子进程初始化: 加载正射图掩膜."""
    global _worker_ortho_mask, _worker_frame_cache
    _worker_ortho_mask = ortho_mask
    _worker_frame_cache = frame_cache


def _mask_one(args):
    """
    子进程: 单帧掩膜处理.

    流程: 读帧 → inv(H) → warp 掩膜 → 应用 → 保存

    args = (frame_path, output_dir, H_frame_to_ortho, frame_w, frame_h)
    """
    frame_path, output_dir, H_frame_to_ortho, frame_w, frame_h = args

    frame = decode_frame(_worker_frame_cache, frame_path, cv2.IMREAD_COLOR)
    if frame is None:
        return False

    # H_frame_to_ortho: 帧像素 → 正射图像素
    # H_ortho_to_frame: 正射图像素 → 帧像素
    try:
        H_ortho_to_frame = np.linalg.inv(H_frame_to_ortho)
    except np.linalg.LinAlgError:
        return False

    # 将正射图掩膜 warp 到帧坐标系
    mask_in_frame = cv2.warpPerspective(
        _worker_ortho_mask, H_ortho_to_frame,
        (frame_w, frame_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # 掩膜外区域置黑
    frame[mask_in_frame == 0] = 0

    # 保存 (保持原始格式)
    out_path = output_dir / frame_path.name
    ext = frame_path.suffix.lower()
    if ext in ('.jpg', '.jpeg'):
        cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        cv2.imwrite(str(out_path), frame)

    return True


def apply_ortho_mask(frames_dir, transforms_path, ortho_path, output_dir,
                     black_thresh=5, expand_radius=3, n_workers=None):
    """
    批量应用正射图覆盖区域掩膜.

    对每帧:
      1. 从 frame_transforms.npy 取 H_frame_to_ortho
      2. 计算 H_ortho_to_frame = inv(H_frame_to_ortho)
      3. 用 H_ortho_to_frame 将正射图掩膜 warp 到帧坐标系
      4. 掩膜外像素置黑
      5. 保存到 output_dir

    Parameters
    ----------
    frames_dir : str or Path       去畸变帧目录
    transforms_path : str or Path  frame_transforms.npy 路径 (Phase 2 产出)
    ortho_path : str or Path       正射图路径
    output_dir : str or Path       输出目录
    black_thresh : int             正射图黑色阈值
    expand_radius : int             掩膜腐蚀半径
    n_workers : int or None        并行进程数
    """
    frames_dir = Path(frames_dir)
    output_dir = Path(output_dir)

    # ---- 1. 加载正射图掩膜 ----
    ortho_mask = build_ortho_valid_mask(ortho_path, black_thresh, expand_radius)

    # ---- 2. 加载变换矩阵 ----
    transforms = np.load(str(transforms_path))
    n_transforms = transforms.shape[0]
    print(f"[mask] 变换矩阵: {transforms.shape}")

    # ---- 3. 帧列表 ----
    frame_files = sorted(frames_dir.glob('*.png'))
    if not frame_files:
        frame_files = sorted(frames_dir.glob('*.jpg'))
    if not frame_files:
        raise FileNotFoundError(f"[mask] 帧目录中无图像: {frames_dir}")

    n_frames = len(frame_files)
    if n_frames != n_transforms:
        print(f"[mask] 警告: 帧数 ({n_frames}) 与变换矩阵数 ({n_transforms}) 不匹配")

    # 帧尺寸
    sample = cv2.imread(str(frame_files[0]), cv2.IMREAD_COLOR)
    if sample is None:
        raise IOError(f"[mask] 无法读取帧: {frame_files[0]}")
    frame_h, frame_w = sample.shape[:2]
    print(f"[mask] 帧尺寸: {frame_w}x{frame_h}, 共 {n_frames} 帧")

    # ---- 预加载所有帧到内存 ----
    frame_cache = preload_frames_raw(frames_dir)

    # ---- 4. 保存掩膜可视化 (debug) ----
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_debug_path = output_dir / '_ortho_valid_mask.png'
    # 降采样保存 (正射图掩膜可能很大)
    max_debug_dim = 2000
    mh, mw = ortho_mask.shape[:2]
    if max(mh, mw) > max_debug_dim:
        scale = max_debug_dim / max(mh, mw)
        mask_debug = cv2.resize(ortho_mask, (int(mw * scale), int(mh * scale)),
                                interpolation=cv2.INTER_NEAREST)
    else:
        mask_debug = ortho_mask
    cv2.imwrite(str(mask_debug_path), mask_debug)
    print(f"[mask] 掩膜可视化: {mask_debug_path}")

    # ---- 5. 构建任务 ----
    tasks = []
    for i, fp in enumerate(frame_files):
        H = transforms[min(i, n_transforms - 1)]
        tasks.append((fp, output_dir, H, frame_w, frame_h))

    # ---- 6. 并行 / 串行处理 ----
    if n_workers is None:
        n_workers = min(os.cpu_count() or 4, n_frames)
    n_workers = max(1, min(n_workers, n_frames))

    if n_workers > 1:
        print(f"[mask] 并行: {n_workers} 进程, {n_frames} 帧")
        done = 0
        failed = 0
        chunk = max(1, n_frames // (n_workers * 4))
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(ortho_mask, frame_cache),
        ) as executor:
            for ok in executor.map(_mask_one, tasks, chunksize=chunk):
                done += 1
                if not ok:
                    failed += 1
                if done % 200 == 0 or done == n_frames:
                    print(f"[mask] 进度: {done}/{n_frames} "
                          f"({done * 100.0 / n_frames:.1f}%)")
        if failed > 0:
            print(f"[mask] 警告: {failed} 帧处理失败")
    else:
        print(f"[mask] 串行: {n_frames} 帧")
        global _worker_ortho_mask, _worker_frame_cache
        _worker_ortho_mask = ortho_mask
        _worker_frame_cache = frame_cache
        for i, task in enumerate(tasks):
            _mask_one(task)
            if (i + 1) % 100 == 0 or (i + 1) == n_frames:
                print(f"[mask] 进度: {i+1}/{n_frames} "
                      f"({(i+1) * 100.0 / n_frames:.1f}%)")

    out_count = len(list(output_dir.glob('*.png')) + list(output_dir.glob('*.jpg')))
    print(f"[mask] 完成: {out_count} 帧 → {output_dir}")


def _process_single_video(video_name, args, data_cfg):
    """处理单个视频的正射图掩膜。

    Returns
    -------
    bool : True 表示成功
    """
    base_dir = Path(data_cfg.get('output_dir', 'outputs/vedio'))

    frames_dir = (
        Path(args.frames_dir) if args.frames_dir
        else base_dir / video_name / 'undistorted'
    )
    transforms_path = (
        Path(args.transforms) if args.transforms
        else base_dir / video_name / 'frame_transforms.npy'
    )
    ortho_path = (
        Path(args.ortho_path) if args.ortho_path
        else Path(data_cfg.get('ortho_path', 'data/orthomosaic_utm.tif'))
    )
    output_dir = (
        Path(args.output_dir) if args.output_dir
        else base_dir / video_name / 'undistorted_mask'
    )

    # 检查前置条件
    for p, name in [(transforms_path, '变换矩阵'),
                    (ortho_path, '正射图'),
                    (frames_dir, '帧目录')]:
        if not p.exists():
            print(f"[batch] 跳过 {video_name}: {name}不存在 ({p})")
            return False

    print(f"[batch] 视频:     {video_name}")
    print(f"[batch] 帧目录:   {frames_dir}")
    print(f"[batch] 变换矩阵: {transforms_path}")
    print(f"[batch] 正射图:   {ortho_path}")
    print(f"[batch] 输出:     {output_dir}")

    apply_ortho_mask(
        frames_dir=frames_dir,
        transforms_path=transforms_path,
        ortho_path=ortho_path,
        output_dir=output_dir,
        black_thresh=args.black_thresh,
        expand_radius=args.expand_radius,
        n_workers=args.n_workers,
    )
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Phase 2.5: 正射图覆盖区域掩膜',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 批量处理所有已稳定的视频
  python phase2_mask.py

  # 处理单个视频
  python phase2_mask.py --video-name DJI_0026
  python phase2_mask.py --video-name DJI_0026 --expand-radius 5

前置条件:
  1. phase2_stabilize.py → frame_transforms.npy
  2. 正射图文件 (data/orthomosaic_utm.tif)

流水线:
  Phase2: AKAZE逐帧稳定 → frame_transforms.npy (每帧→正射图 H)
  Phase2.5: 正射图掩膜 → undistorted_mask/<video>/
        """,
    )
    parser.add_argument(
        '--video-name', type=str, default=None,
        help='视频名称; 省略则批量处理 outputs/vedio/ 下所有视频'
    )
    parser.add_argument(
        '--frames-dir', type=str, default=None,
        help='去畸变帧目录（默认从配置推导）'
    )
    parser.add_argument(
        '--transforms', type=str, default=None,
        help='frame_transforms.npy 路径（默认从配置推导）'
    )
    parser.add_argument(
        '--ortho-path', type=str, default=None,
        help='正射图路径（默认从配置读取）'
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help='输出目录（默认 outputs/vedio/<video>/undistorted_mask/）'
    )
    parser.add_argument(
        '--black-thresh', type=int, default=5,
        help='正射图黑色阈值（默认 5）'
    )
    parser.add_argument(
        '--expand-radius', type=int, default=15,
        help='有效区域外扩半径，补偿 warp 插值边缘（默认 3）'
    )
    parser.add_argument(
        '--n-workers', type=int, default=None,
        help='并行进程数（默认 CPU 核心数，设 1 则串行）'
    )
    args = parser.parse_args()

    # ---- 从 YAML 读取配置 ----
    yaml_path = (Path(__file__).resolve().parents[2]
                 / 'configs' / 'video_pipeline.yaml')
    data_cfg = {}
    if yaml_path.exists():
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data_cfg = yaml.safe_load(f).get('data', {})
        print(f"[main] 从 {yaml_path} 读取配置")
    else:
        print(f"[main] 未找到配置文件 {yaml_path}，使用默认参数")

    # ---- 确定要处理的视频列表 ----
    if args.video_name:
        video_names = [args.video_name]
    elif args.frames_dir and args.transforms:
        video_names = [None]
    else:
        base_dir = Path(data_cfg.get('output_dir', 'outputs/vedio'))
        if not base_dir.exists():
            print(f"[main] 错误: 输出目录不存在: {base_dir}")
            exit(1)
        video_names = sorted([
            d.name for d in base_dir.iterdir()
            if d.is_dir() and (d / 'frame_transforms.npy').exists()
        ])
        if not video_names:
            print(f"[main] 错误: 在 {base_dir} 下未找到含 frame_transforms.npy 的视频目录")
            exit(1)
        print(f"[main] 批量模式: 找到 {len(video_names)} 个视频: {video_names}")

    # ---- 逐个处理 ----
    results = {}
    for idx, vname in enumerate(video_names, 1):
        if vname is not None:
            print(f"\n{'=' * 60}")
            print(f"[batch] ({idx}/{len(video_names)}) 处理: {vname}")
            print(f"{'=' * 60}")
        ok = _process_single_video(vname, args, data_cfg)
        results[vname or 'manual'] = ok

    # ---- 汇总 ----
    n_ok = sum(1 for v in results.values() if v)
    n_fail = len(results) - n_ok
    print(f"\n{'=' * 60}")
    print(f"[batch] 全部完成: {n_ok}/{len(results)} 成功"
          + (f", {n_fail} 失败" if n_fail else ""))
    print(f"{'=' * 60}")

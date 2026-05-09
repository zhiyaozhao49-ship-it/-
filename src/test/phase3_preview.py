# -*- coding: utf-8 -*-
"""
Phase 3 预览: 将检测框叠加到帧上合成视频输出.

策略: 分段并行绘制 → FFmpeg 拼接, 充分利用多核 CPU.

使用示例:
  python phase3_preview.py --video-name DJI_0980
  python phase3_preview.py --video-name DJI_0980 --scale 0.5 --fps 15
  python phase3_preview.py --video-name DJI_0980 --segments 8 --workers 4
"""

import argparse
import os
import subprocess
import tempfile
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import yaml


def _collect_video_frames(frames_dir):
    """收集帧目录中的视频帧，排除非数字命名的辅助图像（如掩膜、背景等）。"""
    frames_dir = Path(frames_dir)
    result = []
    for ext in ('*.png', '*.jpg', '*.bmp'):
        for p in sorted(frames_dir.glob(ext)):
            if p.stem.isdigit():
                result.append(p)
    return sorted(result)


def _color_for_track(track_id):
    """为每个 track_id 分配固定颜色 (HSV → BGR)."""
    hue = (track_id * 37) % 180
    color_bgr = cv2.cvtColor(
        np.array([[[hue, 200, 240]]], dtype=np.uint8), cv2.COLOR_HSV2BGR
    )
    return tuple(int(c) for c in color_bgr[0, 0])


# 模块级绘制参数 (避免序列化 cv2 常量)
_FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
_LINE_AA = 16  # cv2.LINE_AA


def _draw_detections(frame, dets, n_frames, frame_idx, scale,
                     show_conf, show_source):
    """在单帧上绘制所有检测框和标签 (纯 CPU, 无 GIL 争抢)."""
    thickness = max(1, int(2 * scale))
    font_scale = max(0.4, 0.5 * scale)
    font_thick = max(1, int(1 * scale))

    for det in dets:
        x1, y1, x2, y2 = det['bbox']
        track_id = det['track_id']
        class_name = det.get('class_name', '?')
        conf = det.get('confidence', 0.0)
        source = det.get('source', '')

        color = _color_for_track(track_id)

        pt1 = (int(x1), int(y1))
        pt2 = (int(x2), int(y2))
        cv2.rectangle(frame, pt1, pt2, color, thickness)

        parts = [f"ID:{track_id}", class_name]
        if show_conf and conf > 0:
            parts.append(f"{conf:.2f}")
        if show_source and source:
            parts.append(f"[{source}]")
        label = " ".join(parts)

        (tw, th), baseline = cv2.getTextSize(
            label, _FONT, font_scale, font_thick
        )
        label_y = max(int(y1) - 4, th + 4)
        cv2.rectangle(
            frame,
            (int(x1), label_y - th - 4),
            (int(x1) + tw + 4, label_y + baseline),
            color, -1
        )
        cv2.putText(
            frame, label,
            (int(x1) + 2, label_y - 2),
            _FONT, font_scale, (255, 255, 255), font_thick, _LINE_AA
        )

    cv2.putText(
        frame, f"frame: {frame_idx}/{n_frames - 1}",
        (10, 30), _FONT, 0.6 * scale, (0, 255, 0),
        max(1, int(1 * scale)), _LINE_AA
    )


def _process_segment(seg_idx, frame_paths, traj_map_serializable,
                     n_frames, fps, scale, out_W, out_H, tmp_dir):
    """
    处理一个帧段: 读取 → 绘制 → 写入临时视频文件.
    由 ProcessPoolExecutor 在子进程中执行.

    Returns
    -------
    (seg_idx, segment_video_path, n_boxes_drawn)
    """
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    seg_path = str(Path(tmp_dir) / f"seg_{seg_idx:04d}.mp4")
    writer = cv2.VideoWriter(seg_path, fourcc, fps, (out_W, out_H))
    if not writer.isOpened():
        return (seg_idx, None, 0)

    # 重建 defaultdict
    traj_by_frame = defaultdict(list, traj_map_serializable)

    n_boxes = 0
    for global_i, fpath in frame_paths:
        frame = cv2.imread(fpath, cv2.IMREAD_COLOR)
        if frame is None:
            continue

        dets = traj_by_frame.get(global_i, [])
        n_boxes += len(dets)

        _draw_detections(frame, dets, n_frames, global_i, scale,
                         show_conf=True, show_source=True)

        if scale != 1.0:
            frame = cv2.resize(frame, (out_W, out_H),
                               interpolation=cv2.INTER_AREA)
        writer.write(frame)

    writer.release()
    return (seg_idx, seg_path, n_boxes)


def build_preview_video(frames_dir, trajectories, output_path,
                        fps=30, scale=1.0, n_segments=16, n_workers=4):
    """
    分段并行合成预览视频.

    Parameters
    ----------
    frames_dir    : str or Path
    trajectories  : list of dict
    output_path   : str or Path
    fps           : int
    scale         : float
    n_segments    : int     分段数量
    n_workers     : int     并行进程数
    """
    frames_dir = Path(frames_dir)
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"[preview] 帧目录不存在: {frames_dir}")

    # 收集帧 (仅保留数字命名文件, 排除掩膜等辅助图)
    frame_list = _collect_video_frames(frames_dir)
    if not frame_list:
        raise RuntimeError(f"[preview] 帧目录中无视频帧: {frames_dir}")

    n_frames = len(frame_list)

    # 按 frame_idx 索引轨迹 (转为普通 dict 以便 pickle)
    traj_by_frame = defaultdict(list)
    for rec in trajectories:
        traj_by_frame[rec['frame_idx']].append(rec)
    traj_map = dict(traj_by_frame)

    # 读取第一帧获取尺寸
    first = cv2.imread(str(frame_list[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"[preview] 无法读取帧: {frame_list[0]}")
    H, W = first.shape[:2]
    out_W, out_H = int(W * scale), int(H * scale)
    del first

    print(f"[preview] {n_frames} 帧, {out_W}x{out_H} @ {fps}fps")
    print(f"[preview] 分 {n_segments} 段, {n_workers} 进程并行")

    # ---- 分段 ----
    seg_size = (n_frames + n_segments - 1) // n_segments
    segments = []
    for s in range(n_segments):
        start = s * seg_size
        end = min(start + seg_size, n_frames)
        if start >= n_frames:
            break
        # [(global_idx, filepath), ...]
        seg_frames = [(i, str(frame_list[i])) for i in range(start, end)]
        segments.append((s, seg_frames))

    print(f"[preview] 每段 ~{seg_size} 帧, 共 {len(segments)} 段")

    # ---- 临时目录 ----
    tmp_dir = tempfile.mkdtemp(prefix="phase3_preview_")

    # ---- 并行处理 ----
    seg_results = [None] * len(segments)
    total_boxes = 0

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {}
        for seg_idx, seg_frames in segments:
            fut = pool.submit(
                _process_segment,
                seg_idx, seg_frames, traj_map,
                n_frames, fps, scale, out_W, out_H, tmp_dir,
            )
            futures[fut] = seg_idx

        for fut in as_completed(futures):
            seg_idx, seg_path, n_boxes = fut.result()
            seg_results[seg_idx] = seg_path
            total_boxes += n_boxes
            done = sum(1 for r in seg_results if r is not None)
            print(f"[preview] 段 {seg_idx} 完成 ({done}/{len(segments)}), "
                  f"本段 {n_boxes} 框")

    # ---- FFmpeg 拼接 ----
    concat_txt = Path(tmp_dir) / "concat.txt"
    with open(str(concat_txt), 'w', encoding='utf-8') as f:
        for seg_path in seg_results:
            if seg_path and Path(seg_path).exists():
                # FFmpeg concat 需要 / 或转义, 统一用正斜杠
                f.write(f"file '{seg_path.replace(os.sep, '/')}'\n")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 优先尝试 FFmpeg concat demuxer (无损拼接), 回退到 re-encode
    ffmpeg_cmd = [
        'ffmpeg', '-y', '-f', 'concat', '-safe', '0',
        '-i', str(concat_txt),
        '-c', 'copy',
        str(output_path),
    ]
    print(f"[preview] FFmpeg 拼接中...")
    ret = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)

    if ret.returncode != 0:
        print(f"[preview] copy 模式拼接失败, 尝试 re-encode...")
        ffmpeg_cmd = [
            'ffmpeg', '-y', '-f', 'concat', '-safe', '0',
            '-i', str(concat_txt),
            '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
            str(output_path),
        ]
        ret = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        if ret.returncode != 0:
            print(f"[preview] FFmpeg 错误:\n{ret.stderr}")
            raise RuntimeError("FFmpeg 拼接失败")

    # 清理临时文件
    shutil.rmtree(tmp_dir, ignore_errors=True)

    unique_ids = set(rec['track_id'] for rec in trajectories)
    print(f"[preview] 完成: {output_path}")
    print(f"  总帧数: {n_frames}")
    print(f"  绘制框数: {total_boxes}")
    print(f"  唯一目标: {len(unique_ids)}")


# =====================================================================
#  __main__
# =====================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 3 预览: 分段并行合成检测视频",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python phase3_preview.py --video-name DJI_0980
  python phase3_preview.py --video-name DJI_0980 --scale 0.5 --fps 15
  python phase3_preview.py --video-name DJI_0980 --segments 16 --workers 4
        """,
    )
    parser.add_argument('--video-name', type=str, default='DJI_0980')
    parser.add_argument('--frames-dir', type=str, default=None)
    parser.add_argument('--trajectories', type=str, default=None)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--scale', type=float, default=1.0)
    parser.add_argument(
        '--segments', type=int, default=16,
        help='分段数量 (默认 8)'
    )
    parser.add_argument(
        '--workers', type=int, default=16,
        help='并行进程数 (默认 4)'
    )
    args = parser.parse_args()

    # ---- 配置 ----
    yaml_path = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'
    data_cfg = {}
    if yaml_path.exists():
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data_cfg = yaml.safe_load(f).get('data', {})
        print(f"[main] 配置: {yaml_path}")

    video_name = args.video_name
    base_dir = Path(data_cfg.get('output_dir', 'outputs/vedio'))

    frames_dir = Path(args.frames_dir) if args.frames_dir else \
        Path(data_cfg.get('undistorted_mask_dir', 'outputs/vedio/undistorted_mask')) / video_name

    traj_path = Path(args.trajectories) if args.trajectories else \
        base_dir / video_name / 'phase3_trajectories.npy'

    output_path = Path(args.output) if args.output else \
        base_dir / video_name / 'phase3_preview.mp4'

    print(f"[main] 帧目录:   {frames_dir}")
    print(f"[main] 轨迹文件: {traj_path}")
    print(f"[main] 输出视频: {output_path}")

    if not traj_path.exists():
        print(f"[main] 错误: 轨迹文件不存在: {traj_path}")
        print(f"  请先运行 phase3_detect_track.py")
        exit(1)

    trajectories = np.load(str(traj_path), allow_pickle=True)
    print(f"[main] 加载轨迹: {len(trajectories)} 条记录")

    build_preview_video(
        frames_dir=frames_dir,
        trajectories=trajectories,
        output_path=output_path,
        fps=args.fps,
        scale=args.scale,
        n_segments=args.segments,
        n_workers=args.workers,
    )

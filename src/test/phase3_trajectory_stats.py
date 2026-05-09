# -*- coding: utf-8 -*-
"""
Phase 3 后续: 轨迹长度统计图

读取 phase3_detect_track.py 输出的轨迹文件 (phase3_trajectories.npy),
计算每条轨迹的帧数和空间长度, 输出统计图表。

使用示例:
  python phase3_trajectory_stats.py --video-name DJI_0980
  python phase3_trajectory_stats.py --input outputs/vedio/DJI_0980/phase3_trajectories.npy
"""

import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_trajectories(npy_path):
    """加载轨迹 .npy 文件，返回轨迹列表。"""
    npy_path = Path(npy_path)
    if not npy_path.exists():
        raise FileNotFoundError(f"轨迹文件不存在: {npy_path}")

    trajectories = np.load(str(npy_path), allow_pickle=True)
    print(f"[stats] 加载轨迹: {npy_path} ({len(trajectories)} 条记录)")
    return list(trajectories)


def compute_track_stats(trajectories):
    """按 track_id 分组，计算每条轨迹的帧数和空间长度。

    Returns
    -------
    track_lengths : dict  {track_id: int}   每条轨迹的帧数
    track_spatial : dict  {track_id: float}  每条轨迹的空间长度 (像素)
    """
    tracks = defaultdict(list)
    for rec in trajectories:
        tracks[rec['track_id']].append(rec)

    track_lengths = {}
    track_spatial = {}

    for tid, pts in tracks.items():
        pts_sorted = sorted(pts, key=lambda p: p['frame_idx'])
        track_lengths[tid] = len(pts_sorted)

        # 计算空间长度: 有正射图坐标用正射图，否则用帧像素坐标
        if 'cx_ortho' in pts_sorted[0] and pts_sorted[0]['cx_ortho'] is not None:
            coords = np.array([(p['cx_ortho'], p['cy_ortho']) for p in pts_sorted])
        else:
            coords = np.array([(p['cx_px'], p['cy_px']) for p in pts_sorted])

        if len(coords) > 1:
            diffs = np.diff(coords, axis=0)
            spatial_len = float(np.sum(np.sqrt(np.sum(diffs ** 2, axis=1))))
        else:
            spatial_len = 0.0
        track_spatial[tid] = spatial_len

    return track_lengths, track_spatial


def plot_stats(track_lengths, track_spatial, output_dir, video_name=''):
    """生成并保存轨迹长度统计图。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 筛除空间长度低于 6000 像素的轨迹
    min_spatial_len = 6000
    filtered = {tid: sl for tid, sl in track_spatial.items() if sl >= min_spatial_len}
    print(f"[stats] 筛除空间长度 < {min_spatial_len} 像素的轨迹: "
          f"{len(track_spatial)} → {len(filtered)} 条 (筛除 {len(track_spatial) - len(filtered)} 条)")

    lengths = np.array([track_lengths[tid] for tid in filtered])
    spatials = np.array(list(filtered.values()))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    if video_name:
        fig.suptitle(f'轨迹长度统计 — {video_name}', fontsize=14)

    # ---- 1. 轨迹帧数分布直方图 ----
    ax = axes[0, 0]
    max_len = int(lengths.max()) if len(lengths) > 0 else 1
    bins = min(50, max_len)
    ax.hist(lengths, bins=bins, color='steelblue', edgecolor='white', alpha=0.85)
    ax.set_xlabel('帧数')
    ax.set_ylabel('轨迹数量')
    ax.set_title(f'轨迹帧数分布 (共 {len(lengths)} 条)')
    ax.axvline(np.median(lengths), color='red', linestyle='--', linewidth=1.2,
               label=f'中位数={np.median(lengths):.0f}')
    ax.axvline(np.mean(lengths), color='orange', linestyle='--', linewidth=1.2,
               label=f'均值={np.mean(lengths):.1f}')
    ax.legend(fontsize=9)

    # ---- 2. 轨迹帧数分布 (对数 y 轴) ----
    ax = axes[0, 1]
    ax.hist(lengths, bins=bins, color='steelblue', edgecolor='white', alpha=0.85)
    ax.set_yscale('log')
    ax.set_xlabel('帧数')
    ax.set_ylabel('轨迹数量（对数）')
    ax.set_title('轨迹帧数分布（对数坐标）')

    # ---- 3. 轨迹空间长度分布直方图 ----
    ax = axes[1, 0]
    bins_s = min(50, max(1, int(len(set(spatials)) // 2)))
    ax.hist(spatials, bins=bins_s, color='seagreen', edgecolor='white', alpha=0.85)
    ax.set_xlabel('空间长度 (像素)')
    ax.set_ylabel('轨迹数量')
    ax.set_title(f'轨迹空间长度分布 (共 {len(spatials)} 条)')
    ax.axvline(np.median(spatials), color='red', linestyle='--', linewidth=1.2,
               label=f'中位数={np.median(spatials):.1f}')
    ax.axvline(np.mean(spatials), color='orange', linestyle='--', linewidth=1.2,
               label=f'均值={np.mean(spatials):.1f}')
    ax.legend(fontsize=9)

    # ---- 4. 帧数 vs 空间长度散点图 ----
    ax = axes[1, 1]
    ax.scatter(lengths, spatials, s=8, alpha=0.4, color='darkorange', edgecolors='none')
    ax.set_xlabel('帧数')
    ax.set_ylabel('空间长度 (像素)')
    ax.set_title('帧数 vs 空间长度')

    # 文本统计摘要
    stats_text = (
        f"总轨迹数: {len(lengths)}\n"
        f"帧数 — 最小: {lengths.min()}, 最大: {lengths.max()}, "
        f"中位数: {np.median(lengths):.0f}, 均值: {np.mean(lengths):.1f}\n"
        f"空间长度 — 最小: {spatials.min():.1f}, 最大: {spatials.max():.1f}, "
        f"中位数: {np.median(spatials):.1f}, 均值: {np.mean(spatials):.1f}"
    )
    print(f"\n[stats] {stats_text}")

    plt.tight_layout()
    save_path = output_dir / 'phase3_trajectory_stats.png'
    plt.savefig(str(save_path), dpi=150)
    plt.close()
    print(f"[stats] 统计图已保存: {save_path}")

    return save_path


def plot_long_tracks_on_ortho(trajectories, track_spatial, ortho_path,
                              output_dir, min_length=14000):
    """将空间长度 >= min_length 的轨迹逐条绘制为组合图:

    布局 (每条轨迹一幅):
      上方:   正射图轨迹 (按累计长度渐变色)
      左下:   相邻段夹角散点图 (同色映射)
      右下:   相邻夹角差值散点图 (同色映射)

    三幅子图共享同一 colormap (plasma), 颜色对应轨迹上的累计长度位置,
    从而直观关联"轨迹哪段弯曲 → 哪个角度突变"。
    """
    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError:
        print("[ortho] rasterio 未安装, 跳过正射图轨迹绘制")
        return

    ortho_path = Path(ortho_path)
    if not ortho_path.exists():
        print(f"[ortho] 正射图不存在: {ortho_path}, 跳过")
        return

    # 筛选长轨迹
    long_tids = [tid for tid, sl in track_spatial.items() if sl >= min_length]
    if not long_tids:
        print(f"[ortho] 无空间长度 >= {min_length} 像素的轨迹, 跳过")
        return
    print(f"[ortho] 空间长度 >= {min_length} 像素的轨迹: {len(long_tids)} 条")

    # 按 track_id 分组
    tracks = defaultdict(list)
    for rec in trajectories:
        if 'cx_ortho' in rec and rec.get('cx_ortho') is not None:
            tracks[rec['track_id']].append(rec)

    save_dir = Path(output_dir) / 'long_tracks_ortho'
    save_dir.mkdir(parents=True, exist_ok=True)
    cmap = plt.cm.plasma

    with rasterio.open(str(ortho_path)) as ds:
        for tid in long_tids:
            if tid not in tracks:
                continue
            pts = sorted(tracks[tid], key=lambda p: p['frame_idx'])
            us = np.array([p['cx_ortho'] for p in pts])
            vs = np.array([p['cy_ortho'] for p in pts])
            coords = np.column_stack([us, vs])

            # ---- 计算角度 ----
            segments = np.diff(coords, axis=0)
            seg_lengths = np.sqrt(np.sum(segments ** 2, axis=1))
            cum_len_total = np.concatenate([[0], np.cumsum(seg_lengths)])
            total_len = cum_len_total[-1]

            angles = []
            for i in range(len(segments) - 1):
                v1, v2 = segments[i], segments[i + 1]
                norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if norm1 < 1e-8 or norm2 < 1e-8:
                    angles.append(180.0)
                    continue
                # arctan2(cross, dot): 正值=图像坐标系顺时针, 负值=逆时针
                cross = v1[0] * v2[1] - v1[1] * v2[0]
                dot = v1[0] * v2[0] + v1[1] * v2[1]
                turn = np.degrees(np.arctan2(cross, dot))
                # 顶点夹角: 180°=直线, <180°=顺时针转弯, >180°=逆时针转弯
                angles.append((180.0 - turn) % 360.0)

            # 筛除夹角不在 100°~275° 范围内的点, 循环筛 3 次
            # 每次筛除后用剩余点重新构建段, 重新计算角度再筛
            filtered_coords = coords.copy()
            for _iter in range(3):  # 第1次 + 3次循环
                segs = np.diff(filtered_coords, axis=0)
                seg_lens = np.sqrt(np.sum(segs ** 2, axis=1))
                cum = np.cumsum(seg_lens)
                angs = []
                for i in range(len(segs) - 1):
                    v1, v2 = segs[i], segs[i + 1]
                    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    if n1 < 1e-8 or n2 < 1e-8:
                        angs.append(180.0)
                        continue
                    cross = v1[0] * v2[1] - v1[1] * v2[0]
                    dot = v1[0] * v2[0] + v1[1] * v2[1]
                    turn = np.degrees(np.arctan2(cross, dot))
                    angs.append((180.0 - turn) % 360.0)
                angs_arr = np.array(angs)
                mask = (angs_arr >= 100) & (angs_arr <= 275)
                # 保留 mask=True 的点: angs[i] 对应 filtered_coords[i+1] 顶点
                keep_indices = [0]  # 起点
                for i in range(len(mask)):
                    if mask[i]:
                        keep_indices.append(i + 1)
                keep_indices.append(len(filtered_coords) - 1)  # 终点
                keep_indices = sorted(set(keep_indices))
                filtered_coords = filtered_coords[keep_indices]
                if len(filtered_coords) < 3:
                    break

            # 用最终筛选后的坐标更新变量
            us = filtered_coords[:, 0]
            vs = filtered_coords[:, 1]
            coords = filtered_coords
            segments = np.diff(coords, axis=0)
            seg_lengths = np.sqrt(np.sum(segments ** 2, axis=1))
            cum_len_total = np.concatenate([[0], np.cumsum(seg_lengths)])
            total_len = cum_len_total[-1]

            # 从最终坐标重新计算角度 (用于散点图)
            angles = []
            for i in range(len(segments) - 1):
                v1, v2 = segments[i], segments[i + 1]
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 < 1e-8 or n2 < 1e-8:
                    angles.append(180.0)
                    continue
                cross = v1[0] * v2[1] - v1[1] * v2[0]
                dot = v1[0] * v2[0] + v1[1] * v2[1]
                turn = np.degrees(np.arctan2(cross, dot))
                angles.append((180.0 - turn) % 360.0)

            has_angles = len(angles) >= 2

            # ---- 读取正射图 ----
            margin = max(150, int(max(us.max() - us.min(),
                                      vs.max() - vs.min()) * 0.15))
            u_min = max(0, int(us.min()) - margin)
            u_max = min(ds.width, int(us.max()) + margin)
            v_min = max(0, int(vs.min()) - margin)
            v_max = min(ds.height, int(vs.max()) + margin)
            win_w, win_h = u_max - u_min, v_max - v_min
            if win_w <= 0 or win_h <= 0:
                continue

            window = Window(u_min, v_min, win_w, win_h)
            bands = list(range(1, min(ds.count, 3) + 1))
            crop = ds.read(bands, window=window)
            if crop.shape[0] == 1:
                crop = np.repeat(crop, 3, axis=0)
            elif crop.shape[0] == 4:
                crop = crop[:3]
            crop = np.transpose(crop, (1, 2, 0))
            valid_px = crop[crop > 0]
            if len(valid_px) > 0:
                max_val = np.percentile(valid_px, 98)
                crop = np.clip(crop.astype(np.float32) / max(max_val, 1), 0, 1)

            # ---- 绘制组合图 (1行3列) ----
            if has_angles:
                fig, axes = plt.subplots(1, 3, figsize=(22, 7))
                ax_ortho, ax_angle, ax_diff = axes
            else:
                fig, ax_ortho = plt.subplots(figsize=(10, 10))

            # -- 正射图轨迹 (已通过循环筛选, 直接全部绘制) --
            ax_ortho.imshow(crop)
            local_us = us - u_min
            local_vs = vs - v_min
            n_pts = len(local_us)
            for j in range(n_pts - 1):
                c = cmap(cum_len_total[j] / total_len)
                ax_ortho.plot([local_us[j], local_us[j + 1]],
                              [local_vs[j], local_vs[j + 1]],
                              color=c, linewidth=0.5, alpha=0.9)
            ax_ortho.plot(local_us[0], local_vs[0], 'go', markersize=10, label='起点')
            ax_ortho.plot(local_us[-1], local_vs[-1], 'rs', markersize=10, label='终点')
            spatial_len = track_spatial[tid]
            ax_ortho.set_title(f'轨迹 {tid} — 空间长度 {spatial_len:.0f} 像素, '
                               f'{len(pts)} 帧', fontsize=12)
            ax_ortho.legend(fontsize=10, loc='upper right')
            ax_ortho.axis('off')

            if not has_angles:
                save_path = save_dir / f'track_{tid}_len{spatial_len:.0f}.png'
                plt.savefig(str(save_path), dpi=600, bbox_inches='tight')
                plt.close()
                print(f"[ortho] 已保存: {save_path}")
                continue

            # -- 散点图数据 (来自循环后重新计算的角度) --
            angles_arr = np.array(angles)
            angle_diffs = np.abs(np.diff(angles_arr))

            cum_lens_angles = np.cumsum(seg_lengths[:-1])
            norm_angles = cum_lens_angles / total_len

            cum_lens_diffs = (cum_lens_angles[:-1] + cum_lens_angles[1:]) / 2.0
            norm_diffs = cum_lens_diffs / total_len

            # -- 图2: 相邻段夹角 (横=角度, 纵=累计长度) --
            ax_angle.scatter(angles_arr, cum_lens_angles,
                             c=norm_angles, cmap=cmap, s=8, alpha=0.8,
                             edgecolors='none')
            ax_angle.set_xlabel('相邻段夹角 (°)', fontsize=10)
            ax_angle.set_ylabel('轨迹累计长度 (像素)', fontsize=10)
            ax_angle.set_title('相邻段夹角', fontsize=11)
            ax_angle.set_ylim(0, total_len)

            # -- 图3: 相邻夹角差值 (横=差值, 纵=累计长度) --
            ax_diff.scatter(angle_diffs, cum_lens_diffs,
                            c=norm_diffs, cmap=cmap, s=8, alpha=0.8,
                            edgecolors='none')
            ax_diff.set_xlabel('相邻夹角差值 (°)', fontsize=10)
            ax_diff.set_ylabel('轨迹累计长度 (像素)', fontsize=10)
            ax_diff.set_title('相邻夹角差值', fontsize=11)
            ax_diff.set_ylim(0, total_len)

            # 颜色条 (共享)
            sm = plt.cm.ScalarMappable(cmap=cmap,
                                       norm=plt.Normalize(0, total_len))
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=list(axes), fraction=0.015, pad=0.02)
            cbar.set_label('轨迹累计长度 (像素)', fontsize=10)

            save_path = save_dir / f'track_{tid}_combined.png'
            plt.tight_layout()
            plt.savefig(str(save_path), dpi=600, bbox_inches='tight')
            plt.close()
            print(f"[ortho] 已保存组合图: {save_path}")

    print(f"[ortho] 长轨迹图绘制完成, 共 {len(long_tids)} 条")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 3 后续: 轨迹长度统计图",
    )
    parser.add_argument(
        '--video-name', type=str, default='DJI_0980',
        help='视频名称（用于推导路径）',
    )
    parser.add_argument(
        '--input', type=str, default=None,
        help='轨迹 .npy 文件路径 (优先于 --video-name 推导)',
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help='输出目录 (默认与轨迹文件同目录)',
    )
    parser.add_argument(
        '--ortho', type=str, default=None,
        help='正射图 GeoTIFF 路径 (用于绘制长轨迹)',
    )
    parser.add_argument(
        '--min-long-length', type=float, default=14000,
        help='长轨迹阈值 (像素, 默认 14000)',
    )
    args = parser.parse_args()

    # 推导路径
    cfg = {}
    if args.input:
        npy_path = Path(args.input)
    else:
        import yaml
        yaml_path = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'
        if yaml_path.exists():
            with open(yaml_path, 'r', encoding='utf-8') as f:
                cfg = yaml.safe_load(f)
            base_dir = Path(cfg.get('data', {}).get('output_dir', 'outputs/vedio'))
        else:
            base_dir = Path('outputs/vedio')
        npy_path = base_dir / args.video_name / 'phase3_trajectories.npy'

    output_dir = args.output_dir or str(npy_path.parent)

    trajectories = load_trajectories(npy_path)
    track_lengths, track_spatial = compute_track_stats(trajectories)
    plot_stats(track_lengths, track_spatial, output_dir, video_name=args.video_name)

    # 绘制长轨迹正射图
    ortho_path = args.ortho or cfg.get('data', {}).get(
        'ortho_path', 'data/orthomosaic_utm.tif')
    plot_long_tracks_on_ortho(
        trajectories, track_spatial, ortho_path, output_dir,
        min_length=args.min_long_length,
    )

# -*- coding: utf-8 -*-
"""
track_smoothing.py
轨迹平滑方法对比测试脚本

对比多种平滑方法在车辆轨迹上的效果，输出可视化图片和统计指标。

用法:
  python test_trajectory_smoothing.py --video-name DJI_0026
  python test_trajectory_smoothing.py --video-name DJI_0026 --n-sample 5
  python test_trajectory_smoothing.py --video-name DJI_0026 --track-ids 1,5,12
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml


# =====================================================================
#  平滑方法实现
# =====================================================================

def angle_filter_track(E, N, angle_min=100.0, angle_max=275.0, n_iter=3):
    """迭代角度筛选: 筛除相邻段夹角不在 [angle_min, angle_max] 范围内的点。

    每次筛除后用剩余点重新构建段, 重新计算角度再筛, 循环 n_iter 次。
    起点和终点始终保留。

    Parameters
    ----------
    E, N : array-like   轨迹坐标 (Easting, Northing)
    angle_min, angle_max : float   夹角保留范围 (度)
    n_iter : int   迭代次数

    Returns
    -------
    E_f, N_f : np.ndarray   筛选后的坐标
    removed : int   累计移除的点数
    """
    E = np.asarray(E, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    coords = np.column_stack([E, N])
    removed = 0

    for _ in range(n_iter):
        if len(coords) < 3:
            break
        segs = np.diff(coords, axis=0)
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
        mask = (angs_arr >= angle_min) & (angs_arr <= angle_max)

        # angs[i] 对应 coords[i+1] 顶点
        keep_indices = [0]  # 起点
        for i in range(len(mask)):
            if mask[i]:
                keep_indices.append(i + 1)
        keep_indices.append(len(coords) - 1)  # 终点
        keep_indices = sorted(set(keep_indices))

        removed += len(coords) - len(keep_indices)
        coords = coords[keep_indices]

    return coords[:, 0], coords[:, 1], removed


def smooth_raw(E, N, **kwargs):
    """无平滑基线"""
    return E.copy(), N.copy()


def smooth_median(E, N, window=5, **kwargs):
    """中值滤波"""
    from scipy.signal import medfilt
    w = max(3, window)
    if w % 2 == 0:
        w += 1
    if len(E) < w:
        return E.copy(), N.copy()
    return medfilt(E, kernel_size=w), medfilt(N, kernel_size=w)


def smooth_savgol(E, N, window=15, polyorder=3, **kwargs):
    """Savitzky-Golay 滤波"""
    from scipy.signal import savgol_filter
    n = len(E)
    w = min(window, n)
    if w % 2 == 0:
        w += 1
    w = max(w, polyorder + 1)
    if w % 2 == 0:
        w += 1
    return (savgol_filter(E, w, polyorder),
            savgol_filter(N, w, polyorder))


def smooth_rts(E, N, process_noise_pos=0.5, process_noise_vel=0.1,
               measurement_noise=2.0, **kwargs):
    """RTS 后向平滑 (Rauch-Tung-Striebel)"""
    n = len(E)
    if n < 3:
        return E.copy(), N.copy()

    ndim = 4
    F = np.eye(ndim)
    F[0, 2] = 1.0
    F[1, 3] = 1.0

    H = np.zeros((2, ndim))
    H[0, 0] = 1.0
    H[1, 1] = 1.0

    Q = np.diag([process_noise_pos ** 2, process_noise_pos ** 2,
                  process_noise_vel ** 2, process_noise_vel ** 2])
    R = np.diag([measurement_noise ** 2, measurement_noise ** 2])

    # 初始化
    vE0 = E[1] - E[0]
    vN0 = N[1] - N[0]
    mean = np.array([E[0], N[0], vE0, vN0])
    cov = np.diag([measurement_noise ** 2, measurement_noise ** 2,
                   (process_noise_vel * 10) ** 2, (process_noise_vel * 10) ** 2])

    # 前向滤波 (Kalman)
    means_fwd = [mean.copy()]
    covs_fwd = [cov.copy()]

    for k in range(1, n):
        mean_pred = F @ mean
        cov_pred = F @ cov @ F.T + Q

        z = np.array([E[k], N[k]])
        y = z - H @ mean_pred
        S = H @ cov_pred @ H.T + R
        K = cov_pred @ H.T @ np.linalg.inv(S)
        mean = mean_pred + K @ y
        cov = (np.eye(ndim) - K @ H) @ cov_pred

        means_fwd.append(mean.copy())
        covs_fwd.append(cov.copy())

    # 后向平滑 (RTS)
    mean_s = means_fwd[-1].copy()
    cov_s = covs_fwd[-1].copy()

    Es = np.empty(n)
    Ns = np.empty(n)
    Es[-1] = mean_s[0]
    Ns[-1] = mean_s[1]

    for k in range(n - 2, -1, -1):
        mean_pred = F @ means_fwd[k]
        cov_pred = F @ covs_fwd[k] @ F.T + Q
        G = covs_fwd[k] @ F.T @ np.linalg.inv(cov_pred)
        mean_s = means_fwd[k] + G @ (mean_s - mean_pred)
        cov_s = covs_fwd[k] + G @ (cov_s - cov_pred) @ G.T
        Es[k] = mean_s[0]
        Ns[k] = mean_s[1]

    return Es, Ns


def smooth_ema(E, N, alpha=0.2, **kwargs):
    """指数加权移动平均 (EMA)"""
    n = len(E)
    E_s = np.empty(n, dtype=np.float64)
    N_s = np.empty(n, dtype=np.float64)
    E_s[0] = E[0]
    N_s[0] = N[0]
    for i in range(1, n):
        E_s[i] = alpha * E[i] + (1 - alpha) * E_s[i - 1]
        N_s[i] = alpha * N[i] + (1 - alpha) * N_s[i - 1]
    return E_s, N_s


def smooth_moving_average(E, N, window=3, **kwargs):
    """简单滑动平均 (SMA), 边界保留原值"""
    n = len(E)
    if n < window:
        return E.copy(), N.copy()
    E = np.asarray(E, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    kernel = np.ones(window) / window
    E_valid = np.convolve(E, kernel, mode='valid')
    N_valid = np.convolve(N, kernel, mode='valid')
    half = window // 2
    E_s = E.copy()
    N_s = N.copy()
    E_s[half:half + len(E_valid)] = E_valid
    N_s[half:half + len(N_valid)] = N_valid
    return E_s, N_s


def remove_speed_outliers(E, N, n_sigma=3.0):
    """基于帧间位移的异常点剔除 (MAD 鲁棒检测).

    计算相邻帧位移, 使用 Median Absolute Deviation 识别速度异常点,
    剔除前后帧位移均超阈值的内部点。始终保留首尾点。

    Parameters
    ----------
    E, N : array-like   轨迹坐标
    n_sigma : float     鲁棒 Z-score 阈值 (默认 3.0)

    Returns
    -------
    mask : np.ndarray(bool)   保留掩码 (True = 保留)
    """
    E = np.asarray(E, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    n = len(E)
    mask = np.ones(n, dtype=bool)
    if n < 5:
        return mask

    # 帧间位移
    dists = np.sqrt(np.diff(E) ** 2 + np.diff(N) ** 2)

    # MAD 鲁棒估计 (1.4826 使 MAD 与正态分布 std 等价)
    med = np.median(dists)
    mad = np.median(np.abs(dists - med))
    if mad < 1e-10:
        return mask
    threshold = med + n_sigma * 1.4826 * mad

    seg_outlier = dists > threshold

    # 内部点: 两侧位移均异常 → 该点偏离轨迹
    for i in range(1, n - 1):
        if seg_outlier[i - 1] and seg_outlier[i]:
            mask[i] = False

    return mask


def smooth_kalman_fwd(E, N, process_noise_pos=0.5, process_noise_vel=0.1,
                       measurement_noise=2.0, **kwargs):
    """仅 Kalman 前向滤波 (不做后向平滑)"""
    n = len(E)
    if n < 3:
        return E.copy(), N.copy()

    ndim = 4
    F = np.eye(ndim)
    F[0, 2] = 1.0
    F[1, 3] = 1.0

    H = np.zeros((2, ndim))
    H[0, 0] = 1.0
    H[1, 1] = 1.0

    Q = np.diag([process_noise_pos ** 2, process_noise_pos ** 2,
                  process_noise_vel ** 2, process_noise_vel ** 2])
    R = np.diag([measurement_noise ** 2, measurement_noise ** 2])

    # 初始化
    vE0 = (E[1] - E[0])
    vN0 = (N[1] - N[0])
    mean = np.array([E[0], N[0], vE0, vN0])
    cov = np.diag([measurement_noise ** 2, measurement_noise ** 2,
                   (process_noise_vel * 10) ** 2, (process_noise_vel * 10) ** 2])

    Es = np.empty(n)
    Ns = np.empty(n)
    Es[0] = E[0]
    Ns[0] = N[0]

    for k in range(1, n):
        # Predict
        mean_pred = F @ mean
        cov_pred = F @ cov @ F.T + Q

        # Update
        z = np.array([E[k], N[k]])
        y = z - H @ mean_pred
        S = H @ cov_pred @ H.T + R
        K = cov_pred @ H.T @ np.linalg.inv(S)
        mean = mean_pred + K @ y
        cov = (np.eye(ndim) - K @ H) @ cov_pred

        Es[k] = mean[0]
        Ns[k] = mean[1]

    return Es, Ns


# =====================================================================
#  方法注册 + 默认参数
# =====================================================================

METHODS = {
    'raw': {
        'fn': smooth_raw,
        'params': {},
        'label': 'Raw (no smoothing)',
        'color': 'gray',
        'linestyle': ':',
    },
    'median': {
        'fn': smooth_median,
        'params': {'window': 5},
        'label': 'Median (w=5)',
        'color': '#e6550d',
        'linestyle': '-',
    },
    'savgol': {
        'fn': smooth_savgol,
        'params': {'window': 15, 'polyorder': 3},
        'label': 'SavGol (w=15, p=3)',
        'color': '#756bb1',
        'linestyle': '-',
    },
    'rts': {
        'fn': smooth_rts,
        'params': {'process_noise_pos': 0.5, 'process_noise_vel': 0.1,
                   'measurement_noise': 2.0},
        'label': 'RTS backward',
        'color': '#31a354',
        'linestyle': '-',
    },
    'ema': {
        'fn': smooth_ema,
        'params': {'alpha': 0.2},
        'label': 'EMA (a=0.2)',
        'color': '#e7298a',
        'linestyle': '--',
    },
    'ma3': {
        'fn': smooth_moving_average,
        'params': {'window': 3},
        'label': 'MA (w=3)',
        'color': '#d62728',
        'linestyle': '-.',
    },
    'ma5': {
        'fn': smooth_moving_average,
        'params': {'window': 5},
        'label': 'MA (w=5)',
        'color': '#17becf',
        'linestyle': '-.',
    },
    'kalman_fwd': {
        'fn': smooth_kalman_fwd,
        'params': {'process_noise_pos': 0.5, 'process_noise_vel': 0.1,
                   'measurement_noise': 2.0},
        'label': 'Kalman forward',
        'color': '#1f77b4',
        'linestyle': '--',
    },
}


# =====================================================================
#  评估指标
# =====================================================================

def compute_metrics(E_raw, N_raw, E_smooth, N_smooth, fps=30):
    """计算平滑质量指标"""
    n = len(E_raw)
    if n < 3:
        return {}

    # 1. 轨迹偏差: 平滑后与原始位置的距离
    offset = np.sqrt((E_smooth - E_raw) ** 2 + (N_smooth - N_raw) ** 2)
    offset_mean = float(offset.mean())
    offset_max = float(offset.max())

    # 2. 速度标准差
    dt = 1.0 / fps
    dE = np.diff(E_smooth) / dt
    dN = np.diff(N_smooth) / dt
    speeds = np.sqrt(dE ** 2 + dN ** 2) * 3.6  # km/h
    speed_std = float(speeds.std())
    speed_mean = float(speeds.mean())

    # 3. 加速度抖动: 相邻帧加速度差值的 RMS
    if len(speeds) >= 2:
        accel = np.diff(speeds) / dt
        accel_rms = float(np.sqrt(np.mean(accel ** 2)))
    else:
        accel_rms = 0.0

    # 4. 边缘效应: 首尾 5 帧的偏差 vs 中间的偏差
    edge_n = min(5, n // 4)
    if edge_n > 0:
        edge_offset = np.concatenate([offset[:edge_n], offset[-edge_n:]])
        mid_start = edge_n
        mid_end = n - edge_n
        if mid_end > mid_start:
            mid_offset = offset[mid_start:mid_end]
            edge_mean = float(edge_offset.mean())
            mid_mean = float(mid_offset.mean())
        else:
            edge_mean = float(edge_offset.mean())
            mid_mean = offset_mean
    else:
        edge_mean = offset_mean
        mid_mean = offset_mean

    return {
        'offset_mean_m': offset_mean,
        'offset_max_m': offset_max,
        'speed_std_kmh': speed_std,
        'speed_mean_kmh': speed_mean,
        'accel_rms': accel_rms,
        'edge_offset_m': edge_mean,
        'mid_offset_m': mid_mean,
    }


# =====================================================================
#  可视化
# =====================================================================

def plot_comparison(tracks_raw, tracks_smoothed_dict, method_names,
                    fps=30, output_dir=None, ortho_path=None,
                    geo_transform=None):
    """
    绘制多种平滑方法的对比图.

    Parameters
    ----------
    tracks_raw : dict  {track_id: [(E, N, frame_idx), ...]}
    tracks_smoothed_dict : dict  {method_name: {track_id: (E_s, N_s)}}
    method_names : list of str  要绘制的方法名
    fps : float
    output_dir : Path
    ortho_path : str
    geo_transform : rasterio.Affine
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for track_id, pts in tracks_raw.items():
        Es_raw = np.array([p[0] for p in pts])
        Ns_raw = np.array([p[1] for p in pts])
        frames = np.array([p[2] for p in pts])
        times = (frames - frames[0]) / fps

        # ---- 图1: 轨迹路径对比 ----
        fig1, ax1 = plt.subplots(1, 1, figsize=(12, 8))
        ax1.plot(Es_raw, Ns_raw, color='gray', linewidth=0.5, alpha=0.5,
                 label='Raw', zorder=1)
        for mname in method_names:
            cfg = METHODS[mname]
            E_s, N_s = tracks_smoothed_dict[mname][track_id]
            ax1.plot(E_s, N_s, color=cfg['color'], linewidth=0.5,
                     linestyle=cfg['linestyle'], label=cfg['label'],
                     alpha=0.85, zorder=2)

        ax1.set_xlabel('Easting (m)')
        ax1.set_ylabel('Northing (m)')
        ax1.set_title(f'Track {track_id} - Trajectory Path Comparison ({len(pts)} frames)')
        ax1.legend(fontsize=8, loc='best')
        ax1.set_aspect('equal', adjustable='datalim')
        ax1.grid(True, alpha=0.3)
        plt.tight_layout()

        if output_dir:
            fig1_path = output_dir / f'track_{track_id}_path.png'
            fig1.savefig(str(fig1_path), dpi=600)
            plt.close(fig1)
            print(f"  [plot] 轨迹路径图: {fig1_path}")
        else:
            plt.close(fig1)

        # ---- 图2: 速度曲线对比 ----
        n_methods = len(method_names)
        fig2, axes2 = plt.subplots(n_methods + 1, 1, figsize=(14, 3 * (n_methods + 1)),
                                    sharex=True)
        if n_methods == 0:
            axes2 = [axes2]

        # Raw 速度
        dt = 1.0 / fps
        dE_r = np.diff(Es_raw)
        dN_r = np.diff(Ns_raw)
        raw_speeds = np.sqrt(dE_r ** 2 + dN_r ** 2) / dt * 3.6
        raw_speeds = np.concatenate([[0], raw_speeds])
        axes2[0].plot(times, raw_speeds, color='gray', linewidth=0.5, alpha=0.8)
        axes2[0].set_ylabel('km/h')
        axes2[0].set_title(f'Track {track_id} - Raw Speed')
        axes2[0].grid(True, alpha=0.3)

        for idx, mname in enumerate(method_names):
            cfg = METHODS[mname]
            E_s, N_s = tracks_smoothed_dict[mname][track_id]
            dE_s = np.diff(E_s)
            dN_s = np.diff(N_s)
            s_speeds = np.sqrt(dE_s ** 2 + dN_s ** 2) / dt * 3.6
            s_speeds = np.concatenate([[0], s_speeds])
            axes2[idx + 1].plot(times, s_speeds, color=cfg['color'],
                                linewidth=0.8, alpha=0.9)
            axes2[idx + 1].set_ylabel('km/h')
            mean_s = np.mean(s_speeds[1:])
            std_s = np.std(s_speeds[1:])
            axes2[idx + 1].set_title(f'{cfg["label"]} - mean={mean_s:.1f}, std={std_s:.1f} km/h')
            axes2[idx + 1].grid(True, alpha=0.3)

        axes2[-1].set_xlabel('Time (s)')
        plt.tight_layout()

        if output_dir:
            fig2_path = output_dir / f'track_{track_id}_speed.png'
            fig2.savefig(str(fig2_path), dpi=600)
            plt.close(fig2)
            print(f"  [plot] 速度曲线图: {fig2_path}")
        else:
            plt.close(fig2)


# =====================================================================
#  主函数
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="轨迹平滑方法对比测试",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python test_trajectory_smoothing.py --video-name DJI_0026
  python test_trajectory_smoothing.py --video-name DJI_0026 --n-sample 5
  python test_trajectory_smoothing.py --video-name DJI_0026 --track-ids 1,5,12
  python test_trajectory_smoothing.py   # 自动扫描所有视频
        """,
    )
    parser.add_argument('--video-name', type=str, default=None,
                        help='视频名称（省略则自动扫描 outputs/vedio 下含 phase4_trajectories_utm.npy 的目录）')
    parser.add_argument('--n-sample', type=int, default=3,
                        help='抽样轨迹数量 (按长度排序取最长 N 条)')
    parser.add_argument('--track-ids', type=str, default=None,
                        help='指定轨迹 ID, 逗号分隔 (优先于 n-sample)')
    parser.add_argument('--fps', type=float, default=30,
                        help='视频帧率')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='图片输出目录 (默认 outputs/vedio/<video>/smoothing_test/)')
    args = parser.parse_args()

    # ---- 从 YAML 读取配置 ----
    yaml_path = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'
    data_cfg = {}
    if yaml_path.exists():
        with open(str(yaml_path), 'r', encoding='utf-8') as f:
            cfg_yaml = yaml.safe_load(f)
        data_cfg = cfg_yaml.get('data', {})
        print(f"[main] 从 {yaml_path} 读取配置")

    # ---- 路径推导 ----
    base_dir = Path(data_cfg.get('output_dir', 'outputs/vedio'))
    ortho_path_cfg = Path(data_cfg.get('ortho_path', 'data/orthomosaic_utm.tif'))

    video_name = args.video_name
    if video_name:
        video_names = [video_name]
    else:
        if not base_dir.exists():
            print(f"[错误] 输出目录不存在: {base_dir}")
            return
        video_names = sorted([
            d.name for d in base_dir.iterdir()
            if d.is_dir() and (d / 'phase4_trajectories_utm.npy').exists()
        ])
        if not video_names:
            print(f"[错误] 在 {base_dir} 下未找到含 phase4_trajectories_utm.npy 的视频目录")
            return
        print(f"[main] 批量模式: 找到 {len(video_names)} 个视频: {video_names}")

    # ---- 逐个处理视频 ----
    for vidx, vname in enumerate(video_names, 1):
        print(f"\n{'=' * 60}")
        print(f"[batch] ({vidx}/{len(video_names)}) 处理: {vname}")
        print(f"{'=' * 60}")

        video_base = base_dir / vname
        utm_path = video_base / 'phase4_trajectories_utm.npy'

        if args.output_dir:
            output_dir = Path(args.output_dir)
        else:
            output_dir = video_base / 'smoothing_test'

        if not utm_path.exists():
            print(f"[错误] UTM 轨迹文件不存在: {utm_path}")
            print("[提示] 请先运行 phase4_transform.py 生成 UTM 轨迹")
            continue

        # ---- 加载数据 ----
        trajectories = np.load(str(utm_path), allow_pickle=True).tolist()
        print(f"[main] 加载 UTM 轨迹: {len(trajectories)} 条记录")

        # 按 track_id 分组
        tracks_all = defaultdict(list)
        for pt in trajectories:
            tracks_all[pt.get('track_id', -1)].append(pt)

        for pts in tracks_all.values():
            pts.sort(key=lambda p: p['frame_idx'])

        print(f"[main] 共 {len(tracks_all)} 条轨迹")

        # ---- 选取测试轨迹 ----
        if args.track_ids:
            selected_ids = [int(x.strip()) for x in args.track_ids.split(',')]
            selected_ids = [tid for tid in selected_ids if tid in tracks_all]
        else:
            sorted_tracks = sorted(tracks_all.items(), key=lambda x: len(x[1]),
                                   reverse=True)
            selected_ids = [tid for tid, _ in sorted_tracks[:args.n_sample]]

        if not selected_ids:
            print("[错误] 没有找到可测试的轨迹")
            continue

        print(f"[main] 测试轨迹 ID: {selected_ids}")

        # ---- 准备 raw 数据 ----
        tracks_raw = {}
        for tid in selected_ids:
            pts = tracks_all[tid]
            tracks_raw[tid] = [(p['E'], p['N'], p['frame_idx']) for p in pts]

        # ---- 角度迭代筛除 ----
        print(f"\n[main] 角度迭代筛除 (100°~275°, 3 轮):")
        for tid in selected_ids:
            Es = np.array([p[0] for p in tracks_raw[tid]])
            Ns = np.array([p[1] for p in tracks_raw[tid]])
            E_f, N_f, removed = angle_filter_track(Es, Ns)
            if removed > 0:
                # angle_filter_track 返回的坐标是原坐标中保留下来的点,
                # 需要对齐: 重新对保留下来的点逐个匹配回原始索引
                frames_orig = [p[2] for p in tracks_raw[tid]]
                # 找出保留点的原始索引
                coords = np.column_stack([Es, Ns])
                filtered = np.column_stack([E_f, N_f])
                keep_indices = []
                used = set()
                for fi in range(len(filtered)):
                    for oi in range(len(coords)):
                        if oi in used:
                            continue
                        if (abs(coords[oi, 0] - filtered[fi, 0]) < 1e-6 and
                                abs(coords[oi, 1] - filtered[fi, 1]) < 1e-6):
                            keep_indices.append(oi)
                            used.add(oi)
                            break
                tracks_raw[tid] = [(E_f[i], N_f[i], frames_orig[keep_indices[i]])
                                    for i in range(len(E_f))]
                print(f"  Track {tid}: {len(Es)} → {len(E_f)} 点 (筛除 {removed})")
            else:
                print(f"  Track {tid}: {len(Es)} 点 (无需筛除)")

        # ---- 速度异常点剔除 ----
        print(f"\n[main] 速度异常点剔除 (n_sigma=3.0):")
        for tid in selected_ids:
            pts = tracks_raw[tid]
            Es = np.array([p[0] for p in pts])
            Ns = np.array([p[1] for p in pts])
            mask = remove_speed_outliers(Es, Ns, n_sigma=3.0)
            removed = int((~mask).sum())
            if removed > 0:
                tracks_raw[tid] = [pts[i] for i in range(len(pts)) if mask[i]]
                print(f"  Track {tid}: {len(pts)} → {int(mask.sum())} 点 (剔除 {removed})")
            else:
                print(f"  Track {tid}: {len(pts)} 点 (无需剔除)")

        # ---- 对每种方法做平滑 ----
        method_names = [k for k in METHODS.keys() if k != 'raw']
        tracks_smoothed = {}  # {method_name: {track_id: (E_s, N_s)}}

        for mname in method_names:
            cfg = METHODS[mname]
            fn = cfg['fn']
            params = cfg['params']
            tracks_smoothed[mname] = {}

            for tid in selected_ids:
                Es = np.array([p[0] for p in tracks_raw[tid]])
                Ns = np.array([p[1] for p in tracks_raw[tid]])
                E_s, N_s = fn(Es, Ns, **params)
                tracks_smoothed[mname][tid] = (E_s, N_s)

        # ---- 计算指标并打印 ----
        print(f"\n{'='*80}")
        print(f"{'Method':<25s} {'OffsetAvg/m':>12s} {'OffsetMax/m':>12s} "
              f"{'SpdStd/kmh':>12s} {'SpdMean/kmh':>12s} {'AccelRMS':>12s} "
              f"{'EdgeOff/m':>10s} {'MidOff/m':>10s}")
        print(f"{'='*80}")

        for tid in selected_ids:
            print(f"\n--- Track {tid} ({len(tracks_raw[tid])} frames) ---")
            Es_raw = np.array([p[0] for p in tracks_raw[tid]])
            Ns_raw = np.array([p[1] for p in tracks_raw[tid]])

            # Raw 指标
            m_raw = compute_metrics(Es_raw, Ns_raw, Es_raw, Ns_raw, fps=args.fps)
            print(f"  {'Raw (no smooth)':<23s} "
                  f"{'--':>12s} {'--':>12s} "
                  f"{m_raw['speed_std_kmh']:>12.2f} {m_raw['speed_mean_kmh']:>12.1f} "
                  f"{m_raw['accel_rms']:>12.1f} {'--':>10s} {'--':>10s}")

            for mname in method_names:
                cfg = METHODS[mname]
                E_s, N_s = tracks_smoothed[mname][tid]
                m = compute_metrics(Es_raw, Ns_raw, E_s, N_s, fps=args.fps)
                print(f"  {cfg['label']:<23s} "
                      f"{m['offset_mean_m']:>10.3f} {m['offset_max_m']:>10.3f} "
                      f"{m['speed_std_kmh']:>12.2f} {m['speed_mean_kmh']:>12.1f} "
                      f"{m['accel_rms']:>12.1f} "
                      f"{m['edge_offset_m']:>10.3f} {m['mid_offset_m']:>10.3f}")

        print(f"\n{'='*80}")

        # ---- 绘图 ----
        output_dir.mkdir(parents=True, exist_ok=True)

        # 尝试加载正射图
        ortho_path = ortho_path_cfg
        geo_transform = None
        if ortho_path.exists():
            try:
                import rasterio
                with rasterio.open(str(ortho_path)) as ds:
                    geo_transform = ds.transform
                    print(f"[main] 正射图: {ds.width}x{ds.height}, CRS={ds.crs}")
            except ImportError:
                print("[main] rasterio 未安装, 跳过正射图背景")

        plot_comparison(tracks_raw, tracks_smoothed, method_names,
                        fps=args.fps, output_dir=output_dir,
                        ortho_path=str(ortho_path) if ortho_path.exists() else None,
                        geo_transform=geo_transform)

        print(f"\n[main] 完成! 图片保存在: {output_dir}")
        print(f"[main] 每条轨迹生成两个文件: *_path.png (轨迹路径) 和 *_speed.png (速度曲线)")


if __name__ == '__main__':
    main()

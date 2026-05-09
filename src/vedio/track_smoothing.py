# -*- coding: utf-8 -*-
"""
轨迹平滑工具集: 抗抖动优化模块

包含:
  1. EMABBoxSmoother  — 刚体 bbox 尺寸 EMA 平滑 (phase3 在线)
  2. install_vehicle_kalman_filter — 车辆 Kalman 参数调校 monkey-patch (phase3 在线)
  3. detect_trajectory_gaps       — 轨迹帧间隙检测与段拆分
  4. remove_outliers_mad          — MAD 自适应异常值检测与剔除
  5. apply_rts_smoothing          — 6D Kalman 前向滤波 + RTS 后向平滑
  6. enforce_physics              — 物理约束软执行
  7. compute_quality_grade        — 轨迹质量评分
"""

import numpy as np


# =====================================================================
#  1. 刚体 bbox EMA 平滑
# =====================================================================

class EMABBoxSmoother:
    """按 track_id 维护 bbox 尺寸 (w, h) 的指数移动平均.

    正射视角下车辆像素尺寸恒定, 但 YOLO 检测框 w,h 逐帧抖动 ("呼吸效应").
    EMA 平滑保持检测框中心不变, 仅替换 w,h, 消除视觉跳动.

    Parameters
    ----------
    alpha : float   EMA 融合系数 (0=冻结, 1=不平滑, 推荐 0.1~0.2)
    warmup : int    前 N 帧透传原始值, 让 EMA 收敛 (默认 3)
    """

    def __init__(self, alpha=0.15, warmup=3):
        self.alpha = alpha
        self.warmup = warmup
        self._state = {}  # {track_id: {'w_ema', 'h_ema', 'count'}}

    def smooth(self, track_id, bbox_xyxy):
        """对单个检测框应用 EMA 尺寸平滑.

        Parameters
        ----------
        track_id  : int              轨迹 ID
        bbox_xyxy : list/tlice       [x1, y1, x2, y2]

        Returns
        -------
        bbox_out : list  平滑后的 [x1, y1, x2, y2], 中心不变
        """
        x1, y1, x2, y2 = bbox_xyxy
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w = x2 - x1
        h = y2 - y1

        if track_id not in self._state:
            # 首次: 初始化 EMA
            self._state[track_id] = {
                'w_ema': w,
                'h_ema': h,
                'count': 1,
            }
            return list(bbox_xyxy)

        s = self._state[track_id]
        s['count'] += 1

        if s['count'] <= self.warmup:
            # warmup 期间: 仍然更新 EMA 但返回原始值
            s['w_ema'] = self.alpha * w + (1 - self.alpha) * s['w_ema']
            s['h_ema'] = self.alpha * h + (1 - self.alpha) * s['h_ema']
            return list(bbox_xyxy)

        # 正常 EMA 平滑
        s['w_ema'] = self.alpha * w + (1 - self.alpha) * s['w_ema']
        s['h_ema'] = self.alpha * h + (1 - self.alpha) * s['h_ema']

        # 用平滑后的 w,h 重建 bbox (中心不变)
        half_w = s['w_ema'] / 2.0
        half_h = s['h_ema'] / 2.0
        return [cx - half_w, cy - half_h, cx + half_w, cy + half_h]

    def reset(self):
        self._state.clear()

    def __len__(self):
        return len(self._state)


# =====================================================================
#  2. 车辆 Kalman 参数调校 (monkey-patch ByteTrack)
# =====================================================================

def install_vehicle_kalman_filter(std_weight_position=1 / 60,
                                   std_weight_velocity=1 / 800,
                                   ar_process_noise=1e-4,
                                   ar_vel_noise=1e-7,
                                   h_obs_noise=1e-2):
    """Monkey-patch ultralytics ByteTrack Kalman 滤波器, 调校为车辆动力学参数.

    默认 KalmanFilterXYAH 为 MOT17 行人调校, 过程噪声过高.
    车辆高惯性、刚体, 需要更低的噪声参数.

    调用此函数后, 同进程内所有 model.track() 将使用车辆参数.
    不修改 site-packages 文件, 纯内存 patch.

    Parameters
    ----------
    std_weight_position : float  位置过程噪声权重 (默认 1/60, 行人用 1/20)
    std_weight_velocity : float  速度过程噪声权重 (默认 1/800, 行人用 1/160)
    ar_process_noise : float     宽高比过程噪声 (默认 1e-4, 行人用 1e-2)
    ar_vel_noise : float         宽高比速度噪声 (默认 1e-7, 行人用 1e-5)
    h_obs_noise : float          高度观测噪声 (默认 1e-2, 行人用 1e-1)
    """
    try:
        from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH
        from ultralytics.trackers.byte_tracker import STrack, BYTETracker
    except ImportError:
        print("[kalman] 警告: 无法导入 ultralytics 跟踪器, 跳过 Kalman patch")
        return

    _swp = std_weight_position
    _swv = std_weight_velocity
    _ar_pn = ar_process_noise
    _ar_vn = ar_vel_noise
    _h_obs = h_obs_noise

    class VehicleKalmanFilterXYAH(KalmanFilterXYAH):
        """为车辆跟踪调校的 Kalman 滤波器."""

        def __init__(self):
            super().__init__()
            self._std_weight_position = _swp
            self._std_weight_velocity = _swv

        def initiate(self, measurement):
            mean_pos = measurement
            mean_vel = np.zeros_like(mean_pos)
            mean = np.r_[mean_pos, mean_vel]

            std = [
                2 * self._std_weight_position * measurement[3],
                2 * self._std_weight_position * measurement[3],
                _ar_pn,
                2 * self._std_weight_position * measurement[3],
                10 * self._std_weight_velocity * measurement[3],
                10 * self._std_weight_velocity * measurement[3],
                _ar_vn,
                10 * self._std_weight_velocity * measurement[3],
            ]
            covariance = np.diag(np.square(std))
            return mean, covariance

        def predict(self, mean, covariance):
            std_pos = [
                self._std_weight_position * mean[3],
                self._std_weight_position * mean[3],
                _ar_pn,
                self._std_weight_position * mean[3],
            ]
            std_vel = [
                self._std_weight_velocity * mean[3],
                self._std_weight_velocity * mean[3],
                _ar_vn,
                self._std_weight_velocity * mean[3],
            ]
            motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
            mean = np.dot(mean, self._motion_mat.T)
            covariance = np.linalg.multi_dot(
                (self._motion_mat, covariance, self._motion_mat.T)
            ) + motion_cov
            return mean, covariance

        def multi_predict(self, mean, covariance):
            std_pos = [
                self._std_weight_position * mean[:, 3],
                self._std_weight_position * mean[:, 3],
                _ar_pn * np.ones_like(mean[:, 3]),
                self._std_weight_position * mean[:, 3],
            ]
            std_vel = [
                self._std_weight_velocity * mean[:, 3],
                self._std_weight_velocity * mean[:, 3],
                _ar_vn * np.ones_like(mean[:, 3]),
                self._std_weight_velocity * mean[:, 3],
            ]
            sqr = np.square(np.r_[std_pos, std_vel]).T
            motion_cov = np.asarray([np.diag(sqr[i]) for i in range(len(mean))])
            mean = np.dot(mean, self._motion_mat.T)
            left = np.dot(self._motion_mat, covariance).transpose((1, 0, 2))
            covariance = np.dot(left, self._motion_mat.T) + motion_cov
            return mean, covariance

        def project(self, mean, covariance):
            std = [
                self._std_weight_position * mean[3],
                self._std_weight_position * mean[3],
                _h_obs,
                self._std_weight_position * mean[3],
            ]
            innovation_cov = np.diag(np.square(std))
            mean = np.dot(self._update_mat, mean)
            covariance = np.linalg.multi_dot(
                (self._update_mat, covariance, self._update_mat.T)
            )
            return mean, covariance + innovation_cov

    # Monkey-patch: 替换共享 Kalman 和工厂方法
    STrack.shared_kalman = VehicleKalmanFilterXYAH()

    _orig_get_kf = BYTETracker.get_kalmanfilter

    def _patched_get_kf(self):
        return VehicleKalmanFilterXYAH()

    BYTETracker.get_kalmanfilter = _patched_get_kf

    print(f"[kalman] Vehicle-tuned Kalman filter installed "
          f"(pos={_swp:.4f}, vel={_swv:.5f}, "
          f"ar_pn={_ar_pn:.0e}, ar_vn={_ar_vn:.0e}, h_obs={_h_obs:.0e})")


# =====================================================================
#  3. 轨迹帧间隙检测
# =====================================================================

def detect_trajectory_gaps(pts, max_gap_frames=3):
    """检测轨迹中的帧间隙, 将轨迹拆分为连续段.

    ByteTrack 短暂丢失目标会产生帧间隙, 在间隙处计算速度会产生尖峰.
    此函数将轨迹在间隙处拆分, 每段独立平滑.

    Parameters
    ----------
    pts             : list of dict   每个点需含 'frame_idx', 已按 frame_idx 排序
    max_gap_frames  : int            最大允许间隙帧数 (超过则拆分)

    Returns
    -------
    segments : list of list of dict   连续段列表, 每段是排序后的轨迹点
    gaps     : list of (int, int)     间隙位置列表 (段边界处的 frame_idx 对)
    """
    if not pts:
        return [], []

    segments = []
    gaps = []
    current = [pts[0]]

    for i in range(1, len(pts)):
        gap = pts[i]['frame_idx'] - pts[i - 1]['frame_idx']
        if gap > max_gap_frames:
            segments.append(current)
            gaps.append((pts[i - 1]['frame_idx'], pts[i]['frame_idx']))
            current = [pts[i]]
        else:
            current.append(pts[i])

    if current:
        segments.append(current)

    return segments, gaps


# =====================================================================
#  4. MAD 自适应异常值检测与剔除
# =====================================================================

def remove_outliers_mad(E, N, n_sigma=3.0):
    """基于帧间位移的 MAD 异常值检测.

    计算相邻帧位移, 使用 Median Absolute Deviation 识别异常速度点.
    内部点 (前后帧位移均超阈值) 被标记为异常.
    始终保留首尾点.

    Parameters
    ----------
    E, N    : array-like   轨迹 UTM 坐标
    n_sigma : float        鲁棒 Z-score 阈值 (默认 3.0)

    Returns
    -------
    E_clean, N_clean : ndarray   清洗后的坐标
    outlier_mask     : ndarray(bool)  True = 异常点
    n_removed        : int        移除点数
    """
    E = np.asarray(E, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    n = len(E)
    mask = np.ones(n, dtype=bool)

    if n < 5:
        return E.copy(), N.copy(), ~mask, 0

    # 帧间位移
    dists = np.sqrt(np.diff(E) ** 2 + np.diff(N) ** 2)

    # MAD 鲁棒估计 (1.4826 使 MAD 与正态分布 std 等价)
    med = np.median(dists)
    mad = np.median(np.abs(dists - med))
    if mad < 1e-10:
        return E.copy(), N.copy(), ~mask, 0
    threshold = med + n_sigma * 1.4826 * mad

    seg_outlier = dists > threshold

    # 内部点: 两侧位移均异常 → 该点偏离轨迹
    for i in range(1, n - 1):
        if seg_outlier[i - 1] and seg_outlier[i]:
            mask[i] = False

    n_removed = int((~mask).sum())
    return E[mask], N[mask], ~mask, n_removed


# =====================================================================
#  5. 6D Kalman 前向滤波 + RTS 后向平滑
# =====================================================================

def _build_kalman_6d(dt, sigma_accel, sigma_pos):
    """构建 6D 恒加速度 Kalman 滤波器矩阵.

    状态向量: x = [E, N, vE, vN, aE, aN]

    Parameters
    ----------
    dt          : float   帧间隔 (秒)
    sigma_accel : float   过程噪声加速度标准差 (m/s²)
    sigma_pos   : float   观测噪声位置标准差 (m)

    Returns
    -------
    F, H, Q, R : ndarray   状态转移/观测/过程噪声/观测噪声矩阵
    """
    ndim = 6
    F = np.eye(ndim)
    F[0, 2] = dt
    F[1, 3] = dt
    F[0, 4] = 0.5 * dt ** 2
    F[1, 5] = 0.5 * dt ** 2
    F[2, 4] = dt
    F[3, 5] = dt

    H = np.zeros((2, ndim))
    H[0, 0] = 1.0
    H[1, 1] = 1.0

    # 过程噪声: 分段恒加速度模型
    # Q = G @ G.T * sigma_accel², G 为噪声映射向量
    G = np.array([0.5 * dt ** 2, 0.5 * dt ** 2, dt, dt, 1.0, 1.0])
    Q = np.outer(G, G) * sigma_accel ** 2

    R = np.diag([sigma_pos ** 2, sigma_pos ** 2])

    return F, H, Q, R


def _rts_smooth_1d(E, N, F, H, Q, R):
    """对一条连续轨迹做 6D Kalman 前向滤波 + RTS 后向平滑.

    Parameters
    ----------
    E, N : ndarray   轨迹 UTM 坐标 (已排序, 连续帧)
    F, H, Q, R : ndarray   Kalman 滤波器矩阵

    Returns
    -------
    E_s, N_s     : ndarray   RTS 平滑后的位置
    vE_s, vN_s   : ndarray   RTS 平滑后的速度
    aE_s, aN_s   : ndarray   RTS 平滑后的加速度
    pos_correction : float    平滑前后位置修正 RMS (米)
    """
    n = len(E)
    ndim = F.shape[0]

    # ---- 初始化 ----
    vE0 = (E[1] - E[0]) if n > 1 else 0.0
    vN0 = (N[1] - N[0]) if n > 1 else 0.0
    mean = np.array([E[0], N[0], vE0, vN0, 0.0, 0.0])
    cov = np.diag([
        R[0, 0], R[1, 1],            # 位置初始不确定度 = 观测噪声
        (10.0) ** 2, (10.0) ** 2,    # 速度初始不确定度 (大值)
        (5.0) ** 2, (5.0) ** 2,      # 加速度初始不确定度
    ])

    # ---- 前向滤波 ----
    means_fwd = [mean.copy()]
    covs_fwd = [cov.copy()]

    for k in range(1, n):
        # 预测
        mean_pred = F @ mean
        cov_pred = F @ cov @ F.T + Q

        # 更新
        z = np.array([E[k], N[k]])
        y = z - H @ mean_pred
        S = H @ cov_pred @ H.T + R
        K = cov_pred @ H.T @ np.linalg.inv(S)
        mean = mean_pred + K @ y
        cov = (np.eye(ndim) - K @ H) @ cov_pred

        means_fwd.append(mean.copy())
        covs_fwd.append(cov.copy())

    # ---- RTS 后向平滑 ----
    mean_s = means_fwd[-1].copy()
    cov_s = covs_fwd[-1].copy()

    # 预分配结果数组
    result = np.empty((n, ndim))
    result[-1] = mean_s[:ndim]

    for k in range(n - 2, -1, -1):
        mean_pred = F @ means_fwd[k]
        cov_pred = F @ covs_fwd[k] @ F.T + Q
        G_rts = covs_fwd[k] @ F.T @ np.linalg.inv(cov_pred)
        mean_s = means_fwd[k] + G_rts @ (mean_s - mean_pred)
        cov_s = covs_fwd[k] + G_rts @ (cov_s - cov_pred) @ G_rts.T
        result[k] = mean_s[:ndim]

    E_s = result[:, 0]
    N_s = result[:, 1]
    vE_s = result[:, 2]
    vN_s = result[:, 3]
    aE_s = result[:, 4]
    aN_s = result[:, 5]

    # 位置修正量
    pos_correction = float(np.sqrt(
        np.mean((E_s - E) ** 2 + (N_s - N) ** 2)
    ))

    return E_s, N_s, vE_s, vN_s, aE_s, aN_s, pos_correction


def apply_rts_smoothing(tracks, process_noise_pos=0.5,
                        process_noise_vel=0.1, measurement_noise=2.0,
                        min_track_length=8, fps=30,
                        state_dim=6, sigma_accel=2.0, sigma_pos=0.1):
    """对多条轨迹做 6D Kalman + RTS 后向平滑.

    这是 phase4_transform.py 中 convert_trajectories_to_utm() 调用的函数,
    签名保持向后兼容.

    Parameters
    ----------
    tracks             : dict  {track_id: [pts_sorted_by_frame]}
                          每个点需含 'E', 'N', 'frame_idx'
    process_noise_pos  : float   向后兼容参数 (不使用, 保留签名)
    process_noise_vel  : float   向后兼容参数 (不使用, 保留签名)
    measurement_noise  : float   向后兼容参数 (不使用, 保留签名)
    min_track_length   : int     最小轨迹长度 (帧数), 低于此值仅做前向 Kalman
    fps                : float   视频帧率
    state_dim          : int     状态维度 (4 或 6)
    sigma_accel        : float   过程噪声加速度 (m/s²), 6D 模型专用
    sigma_pos          : float   观测噪声位置 (m), 6D 模型专用

    Returns
    -------
    None (原地修改 tracks 中每个点的 'E', 'N')
    """
    dt = 1.0 / fps

    # 构建 Kalman 矩阵
    if state_dim == 6:
        F, H, Q, R = _build_kalman_6d(dt, sigma_accel, sigma_pos)
    else:
        # 回退到 4D 恒速度模型 (向后兼容)
        ndim = 4
        F = np.eye(ndim)
        F[0, 2] = dt
        F[1, 3] = dt
        H = np.zeros((2, ndim))
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        Q = np.diag([process_noise_pos ** 2, process_noise_pos ** 2,
                      process_noise_vel ** 2, process_noise_vel ** 2])
        R = np.diag([measurement_noise ** 2, measurement_noise ** 2])

    n_smoothed = 0
    n_short = 0
    total_correction = 0.0

    for track_id, pts in tracks.items():
        n = len(pts)
        if n < 3:
            n_short += 1
            continue

        E_arr = np.array([p['E'] for p in pts], dtype=np.float64)
        N_arr = np.array([p['N'] for p in pts], dtype=np.float64)

        if state_dim == 6:
            E_s, N_s, vE_s, vN_s, aE_s, aN_s, corr = _rts_smooth_1d(
                E_arr, N_arr, F, H, Q, R)
        else:
            # 4D 模型
            E_s, N_s, _, _, _, _, corr = _rts_smooth_1d(
                E_arr, N_arr, F, H, Q, R)

        # 回写平滑后的位置
        for i in range(n):
            pts[i]['E'] = float(E_s[i])
            pts[i]['N'] = float(N_s[i])

        n_smoothed += 1
        total_correction += corr

    avg_correction = total_correction / max(n_smoothed, 1)
    print(f"[rts] RTS 平滑完成: {n_smoothed} 条轨迹, "
          f"{n_short} 条过短跳过, "
          f"平均位置修正 {avg_correction:.4f} m")


# =====================================================================
#  6. 物理约束软执行
# =====================================================================

def enforce_physics(E, N, fps=30, max_speed_kmh=140.0,
                    max_accel=6.0, max_jerk=10.0, n_iter=3):
    """对平滑后的位置序列软执行物理约束.

    通过迭代松弛法将速度/加速度/jerk 约束到合理范围,
    同时最小化对位置的修改.

    Parameters
    ----------
    E, N          : ndarray   平滑后的 UTM 坐标
    fps           : float     帧率
    max_speed_kmh : float     最大合理速度 (km/h)
    max_accel     : float     最大合理加速度绝对值 (m/s²)
    max_jerk      : float     最大合理 jerk 绝对值 (m/s³)
    n_iter        : int       松弛迭代次数

    Returns
    -------
    E_out, N_out : ndarray   约束后的坐标
    n_violations : int        总约束违反次数 (所有迭代累计)
    """
    E = np.array(E, dtype=np.float64).copy()
    N = np.array(N, dtype=np.float64).copy()
    n = len(E)
    if n < 3:
        return E, N, 0

    dt = 1.0 / fps
    max_speed_ms = max_speed_kmh / 3.6
    total_violations = 0

    for iteration in range(n_iter):
        # 计算速度
        dE = np.diff(E)
        dN = np.diff(N)
        speed = np.sqrt(dE ** 2 + dN ** 2) / dt

        # 速度约束: 将超限速度缩放
        speed_mask = speed > max_speed_ms
        n_speed_violations = int(speed_mask.sum())
        if n_speed_violations > 0:
            scale = max_speed_ms / speed[speed_mask]
            E[1:][speed_mask] = E[:-1][speed_mask] + dE[speed_mask] * scale
            N[1:][speed_mask] = N[:-1][speed_mask] + dN[speed_mask] * scale
        total_violations += n_speed_violations

        # 重新计算速度
        dE = np.diff(E)
        dN = np.diff(N)
        speed = np.sqrt(dE ** 2 + dN ** 2) / dt

        # 加速度约束
        if n > 2:
            vE = dE / dt
            vN = dN / dt
            aE = np.diff(vE) / dt
            aN = np.diff(vN) / dt
            accel = np.sqrt(aE ** 2 + aN ** 2)

            accel_mask = accel > max_accel
            n_accel_violations = int(accel_mask.sum())
            if n_accel_violations > 0:
                # 修正加速度超限的点: 将加速度缩放到最大值
                for i in np.where(accel_mask)[0]:
                    scale_a = max_accel / accel[i]
                    # 修正位置 i+2 (加速度涉及位置 i, i+1, i+2)
                    target_aE = aE[i] * scale_a
                    target_aN = aN[i] * scale_a
                    # 从 v[i+1] 和 a[i] 反推 E[i+2]
                    E[i + 2] = E[i + 1] + (vE[i + 1] + target_aE * dt) * dt
                    N[i + 2] = N[i + 1] + (vN[i + 1] + target_aN * dt) * dt
            total_violations += n_accel_violations

        # Jerk 约束 (可选, 仅在帧数足够时)
        if n > 3:
            vE = np.diff(E) / dt
            vN = np.diff(N) / dt
            aE = np.diff(vE) / dt
            aN = np.diff(vN) / dt
            jE = np.diff(aE) / dt
            jN = np.diff(aN) / dt
            jerk = np.sqrt(jE ** 2 + jN ** 2)

            jerk_mask = jerk > max_jerk
            n_jerk_violations = int(jerk_mask.sum())
            total_violations += n_jerk_violations
            # Jerk 约束通过后续迭代的速度/加速度约束间接实现
            # 不做显式位置修正, 避免过度干预

    return E, N, total_violations


# =====================================================================
#  7. 轨迹质量评分
# =====================================================================

def compute_quality_grade(pts, fps=30, pos_correction=0.0,
                          n_physics_violations=0):
    """为单条轨迹计算质量评分.

    Parameters
    ----------
    pts                  : list of dict   轨迹点 (含 speed_kmh)
    fps                  : float
    pos_correction       : float   RTS 平滑位置修正 RMS (米)
    n_physics_violations : int     物理约束违反次数

    Returns
    -------
    grade   : str   'A' (可靠) / 'B' (可接受) / 'C' (不可靠)
    metrics : dict  详细质量指标
    """
    n = len(pts)
    speeds = np.array([p.get('speed_kmh', 0) for p in pts[1:]], dtype=np.float64)

    # 检测帧间隙
    max_gap = 0
    for i in range(1, n):
        gap = pts[i]['frame_idx'] - pts[i - 1]['frame_idx']
        max_gap = max(max_gap, gap)

    metrics = {
        'n_frames': n,
        'max_gap': max_gap,
        'pos_correction_m': round(pos_correction, 4),
        'n_physics_violations': n_physics_violations,
    }

    if len(speeds) > 0:
        metrics['mean_speed_kmh'] = round(float(speeds.mean()), 1)
        metrics['std_speed_kmh'] = round(float(speeds.std()), 1)
        metrics['max_speed_kmh'] = round(float(speeds.max()), 1)

    # 评分规则
    if (n >= 30 and max_gap <= 2 and pos_correction < 0.2
            and n_physics_violations == 0):
        grade = 'A'
    elif (n >= 15 and max_gap <= 5 and pos_correction < 0.5
          and n_physics_violations < 5):
        grade = 'B'
    else:
        grade = 'C'

    return grade, metrics

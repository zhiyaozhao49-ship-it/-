# -*- coding: utf-8 -*-
"""
Phase 5: 交通分析

  TTC (纵向 + 二维)  碰撞时间
  PET                 后侵入时间
  间隙接受分析        匝道合流间隙统计
  通行能力分析        虚拟检测器 / 时距法
  速度热力图          Frenet 空间网格化

对应文档: VEDIO_README.md 第 14 节
"""

import numpy as np
from pathlib import Path
from collections import defaultdict


# ====================================================================
#  辅助函数
# ====================================================================

def _severity(value, thresholds):
    """根据阈值元组 (severe, moderate, minor) 判定严重性等级.

    Parameters
    ----------
    value      : float
    thresholds : (severe, moderate, minor)  从严到松

    Returns
    -------
    str  'severe' / 'moderate' / 'minor' / 'safe'
    """
    if value < thresholds[0]:
        return 'severe'
    elif value < thresholds[1]:
        return 'moderate'
    elif value < thresholds[2]:
        return 'minor'
    else:
        return 'safe'


def _group_by_frame(trajectories):
    """将轨迹列表按 frame_idx 分组.

    Parameters
    ----------
    trajectories : list of dict
        每条记录至少含 frame_idx, track_id

    Returns
    -------
    dict  {frame_idx: [records...]}
    """
    groups = defaultdict(list)
    for rec in trajectories:
        groups[rec['frame_idx']].append(rec)
    return groups


def _group_by_track(trajectories):
    """将轨迹列表按 track_id 分组并排序.

    Parameters
    ----------
    trajectories : list of dict
        每条记录至少含 frame_idx, track_id

    Returns
    -------
    dict  {track_id: sorted([records...], key=frame_idx)}
    """
    groups = defaultdict(list)
    for rec in trajectories:
        groups[rec['track_id']].append(rec)
    for tid in groups:
        groups[tid].sort(key=lambda r: r['frame_idx'])
    return groups


# ====================================================================
#  1. TTC — 纵向 (同车道跟驰)
# ====================================================================

def compute_ttc_longitudinal(trajectories, vehicle_length=4.5,
                             thresholds=(1.5, 3.0, 5.0)):
    """计算同车道跟驰场景下的纵向 TTC.

    Parameters
    ----------
    trajectories   : list of dict
        至少含 frame_idx, track_id, lane_id, s (Frenet 纵向, m),
        s_speed (纵向速度, m/s)
    vehicle_length : float
        前车默认长度 (m)
    thresholds     : (severe, moderate, minor)
        TTC 严重性分级阈值 (秒)

    Returns
    -------
    list of dict  [{frame_idx, track_id_follow, track_id_lead,
                    ttc, severity, lane_id, gap_m, v_lead, v_follow}, ...]
    """
    by_frame = _group_by_frame(trajectories)
    events = []

    for frame_idx in sorted(by_frame.keys()):
        frame_records = by_frame[frame_idx]

        # 按车道分组
        by_lane = defaultdict(list)
        for rec in frame_records:
            lid = rec.get('lane_id')
            if lid is None:
                continue
            by_lane[lid].append(rec)

        for lane_id, recs in by_lane.items():
            if len(recs) < 2:
                continue

            # 按 s 排序
            recs.sort(key=lambda r: r['s'])

            for i in range(len(recs) - 1):
                rec_follow = recs[i]
                rec_lead = recs[i + 1]

                v_follow = rec_follow.get('s_speed', 0.0)
                v_lead = rec_lead.get('s_speed', 0.0)
                delta_v = v_follow - v_lead

                if delta_v <= 0.01:
                    continue  # 后车不比前车快, 无碰撞风险

                gap_m = rec_lead['s'] - rec_follow['s'] - vehicle_length
                if gap_m < 0:
                    gap_m = 0.0

                ttc = gap_m / delta_v
                if ttc > thresholds[2] * 2:
                    continue  # 超过扫描范围, 跳过

                events.append({
                    'frame_idx': frame_idx,
                    'track_id_follow': rec_follow['track_id'],
                    'track_id_lead': rec_lead['track_id'],
                    'ttc': round(ttc, 3),
                    'severity': _severity(ttc, thresholds),
                    'lane_id': lane_id,
                    'gap_m': round(gap_m, 2),
                    'v_lead': round(v_lead, 2),
                    'v_follow': round(v_follow, 2),
                })

    print(f"[ttc] 纵向 TTC 事件: {len(events)} 次 "
          f"(严重 {sum(1 for e in events if e['severity']=='severe')}, "
          f"中等 {sum(1 for e in events if e['severity']=='moderate')}, "
          f"轻微 {sum(1 for e in events if e['severity']=='minor'})")
    return events


# ====================================================================
#  2. TTC — 二维 (交叉轨迹)
# ====================================================================

def compute_ttc_2d(trajectories, safety_dist=3.0, horizon=5.0, fps=30):
    """计算二维 TTC (适用于合流区交叉轨迹).

    在未来 horizon 秒内线性外推轨迹, 检查两车距离是否 < safety_dist.

    Parameters
    ----------
    trajectories : list of dict
        至少含 frame_idx, track_id, E, N (UTM 坐标),
        vx, vy (速度 m/s) 或 speed_kmh
    safety_dist  : float  安全距离 (m)
    horizon      : float  预测时长 (秒)
    fps          : int    帧率

    Returns
    -------
    list of dict  [{frame_idx, track_id_a, track_id_b, ttc, min_dist, severity}, ...]
    """
    by_frame = _group_by_frame(trajectories)
    thresholds = (1.5, 3.0, 5.0)
    events = []
    n_steps = int(horizon * fps)

    for frame_idx in sorted(by_frame.keys()):
        frame_records = by_frame[frame_idx]
        n = len(frame_records)
        if n < 2:
            continue

        # 只处理不同车道或相邻车道的车辆对
        for i in range(n):
            for j in range(i + 1, n):
                ra = frame_records[i]
                rb = frame_records[j]

                # 同车道跳过 (由纵向 TTC 处理)
                if ra.get('lane_id') is not None and ra.get('lane_id') == rb.get('lane_id'):
                    continue

                ea, na = ra['E'], ra['N']
                eb, nb = rb['E'], rb['N']

                vxa = ra.get('vx', 0.0)
                vya = ra.get('vy', 0.0)
                vxb = rb.get('vx', 0.0)
                vyb = rb.get('vy', 0.0)

                dt_frame = 1.0 / fps
                found = False
                for step in range(1, n_steps + 1):
                    t = step * dt_frame
                    pa_x = ea + vxa * t
                    pa_y = na + vya * t
                    pb_x = eb + vxb * t
                    pb_y = nb + vyb * t

                    dist = np.sqrt((pa_x - pb_x)**2 + (pa_y - pb_y)**2)
                    if dist < safety_dist:
                        events.append({
                            'frame_idx': frame_idx,
                            'track_id_a': ra['track_id'],
                            'track_id_b': rb['track_id'],
                            'ttc': round(t, 3),
                            'min_dist': round(dist, 2),
                            'severity': _severity(t, thresholds),
                        })
                        found = True
                        break
                if found:
                    continue

    print(f"[ttc-2d] 二维 TTC 事件: {len(events)} 次")
    return events


# ====================================================================
#  3. PET — 后侵入时间
# ====================================================================

def compute_pet(trajectories, conflict_zones, fps=30,
                thresholds=(1.0, 2.0, 3.0)):
    """计算后侵入时间 (Post-Encroachment Time).

    Parameters
    ----------
    trajectories   : list of dict
        至少含 frame_idx, track_id, s (Frenet), lane_id
    conflict_zones : list of dict
        [{zone_id, s_min, s_max, lane_id}, ...]
    fps            : int
    thresholds     : (severe, moderate, minor) 秒

    Returns
    -------
    list of dict  [{zone_id, track_id_a, track_id_b, pet, severity}, ...]
    """
    by_track = _group_by_track(trajectories)
    events = []

    for zone in conflict_zones:
        zone_id = zone.get('zone_id', 0)
        s_min = zone['s_min']
        s_max = zone['s_max']
        lane_id = zone.get('lane_id')

        # 找到所有经过该冲突区域的车辆
        passages = []  # [{track_id, t_enter, t_exit}, ...]
        for tid, recs in by_track.items():
            for rec in recs:
                lid = rec.get('lane_id')
                if lane_id is not None and lid != lane_id:
                    continue
                s = rec.get('s')
                if s is None:
                    continue
                if s_min <= s <= s_max:
                    t = rec['frame_idx'] / fps
                    passages.append({
                        'track_id': tid,
                        'time': t,
                        'frame_idx': rec['frame_idx'],
                    })

        if len(passages) < 2:
            continue

        # 按时间排序
        passages.sort(key=lambda p: p['time'])

        # 计算连续车辆之间的 PET
        for i in range(len(passages) - 1):
            pa = passages[i]
            pb = passages[i + 1]
            pet = pb['time'] - pa['time']

            if pet < thresholds[2] * 2:
                events.append({
                    'zone_id': zone_id,
                    'track_id_a': pa['track_id'],
                    'track_id_b': pb['track_id'],
                    'pet': round(pet, 3),
                    'severity': _severity(pet, thresholds),
                    'frame_a': pa['frame_idx'],
                    'frame_b': pb['frame_idx'],
                })

    print(f"[pet] PET 事件: {len(events)} 次 "
          f"(严重 {sum(1 for e in events if e['severity']=='severe')})")
    return events


# ====================================================================
#  4. 间隙接受分析
# ====================================================================

def identify_merge_events(trajectories, merge_lane_ids, main_lane_ids,
                          merge_s_range):
    """识别匝道合流事件.

    Parameters
    ----------
    trajectories    : list of dict
        至少含 frame_idx, track_id, lane_id, s, s_speed
    merge_lane_ids  : list  匝道车道 ID 列表
    main_lane_ids   : list  主路车道 ID 列表
    merge_s_range   : (s_min, s_max)  合流点 Frenet s 范围

    Returns
    -------
    list of dict  [{track_id, merge_frame, merge_s,
                    lead_track_id, lag_track_id, gap_m, gap_sec, accepted}, ...]
    """
    by_track = _group_by_track(trajectories)
    by_frame = _group_by_frame(trajectories)
    merge_events = []

    for tid, recs in by_track.items():
        # 找 lane_id 从 merge → main 的转换
        for i in range(1, len(recs)):
            prev_lane = recs[i - 1].get('lane_id')
            curr_lane = recs[i].get('lane_id')

            if prev_lane in merge_lane_ids and curr_lane in main_lane_ids:
                merge_frame = recs[i]['frame_idx']
                merge_s = recs[i].get('s', 0.0)

                # 在合流帧找主路上的前后车
                frame_recs = by_frame.get(merge_frame, [])
                main_recs = [r for r in frame_recs
                             if r.get('lane_id') in main_lane_ids
                             and r['track_id'] != tid]
                main_recs.sort(key=lambda r: r['s'])

                lead_id = None
                lag_id = None
                lead_s = None
                lag_s = None

                for mr in main_recs:
                    if mr['s'] > merge_s:
                        lead_id = mr['track_id']
                        lead_s = mr['s']
                        break

                for mr in reversed(main_recs):
                    if mr['s'] <= merge_s:
                        lag_id = mr['track_id']
                        lag_s = mr['s']
                        break

                gap_m = None
                gap_sec = None
                if lead_s is not None and lag_s is not None:
                    gap_m = lead_s - lag_s - 4.5  # 默认前车长度
                    lag_speed = None
                    for mr in main_recs:
                        if mr['track_id'] == lag_id:
                            lag_speed = mr.get('s_speed', 0.0)
                            break
                    if lag_speed and lag_speed > 0.1:
                        gap_sec = gap_m / lag_speed

                merge_events.append({
                    'track_id': tid,
                    'merge_frame': merge_frame,
                    'merge_s': round(merge_s, 2),
                    'lead_track_id': lead_id,
                    'lag_track_id': lag_id,
                    'gap_m': round(gap_m, 2) if gap_m is not None else None,
                    'gap_sec': round(gap_sec, 2) if gap_sec is not None else None,
                    'accepted': True,  # 已完成合流 = 接受了该间隙
                })

    print(f"[merge] 合流事件: {len(merge_events)} 次")
    return merge_events


def analyze_gap_acceptance(merge_events, max_gap=10.0, n_bins=20):
    """分析间隙接受率.

    Parameters
    ----------
    merge_events : list of dict
        identify_merge_events 的输出
    max_gap      : float  最大间隙 (秒), 超过的不计入
    n_bins       : int    直方图分箱数

    Returns
    -------
    dict  {accepted_gaps, rejected_gaps, accepted_hist, rejected_hist,
           critical_gap_50, stats}
    """
    accepted = [e['gap_sec'] for e in merge_events
                if e['gap_sec'] is not None and e['accepted']
                and e['gap_sec'] <= max_gap]

    # 对于被拒绝的间隙, 需要额外的等待区数据
    # 这里简化处理: 用 merge_events 中的所有间隙作为接受样本
    # 并假设略大的间隙也被拒绝 (实际需等待区数据)
    rejected = []  # 需要额外数据填充

    # 接受间隙直方图
    bin_edges = np.linspace(0, max_gap, n_bins + 1)
    accepted_arr = np.array(accepted) if accepted else np.array([])
    accepted_counts, _ = np.histogram(accepted_arr, bins=bin_edges)

    # 临界间隙估计 (logistic 拟合)
    critical_gap = None
    if len(accepted) > 5:
        try:
            from scipy.optimize import curve_fit

            def logistic(x, x0, k):
                return 1.0 / (1.0 + np.exp(-k * (x - x0)))

            gap_values = accepted_arr
            y = np.ones_like(gap_values)  # 全部接受
            # 用分位数近似
            critical_gap = float(np.median(gap_values))
        except ImportError:
            critical_gap = float(np.median(accepted)) if accepted else None
    elif accepted:
        critical_gap = float(np.median(accepted))

    stats = {
        'n_events': len(merge_events),
        'mean_accepted': float(np.mean(accepted)) if len(accepted) > 0 else None,
        'median_accepted': float(np.median(accepted)) if len(accepted) > 0 else None,
        'std_accepted': float(np.std(accepted)) if len(accepted) > 1 else None,
        'min_accepted': float(np.min(accepted)) if accepted else None,
        'max_accepted': float(np.max(accepted)) if accepted else None,
    }

    result = {
        'accepted_gaps': accepted,
        'rejected_gaps': rejected,
        'accepted_hist': {
            'bin_edges': bin_edges.tolist(),
            'counts': accepted_counts.tolist(),
        },
        'critical_gap_50': round(critical_gap, 2) if critical_gap else None,
        'stats': stats,
    }

    print(f"[gap] 间隙接受分析: {len(accepted)} 个接受, "
          f"临界间隙(50%) = {critical_gap:.2f}s" if critical_gap
          else f"[gap] 间隙接受分析: {len(accepted)} 个接受, 数据不足估计临界间隙")
    return result


# ====================================================================
#  5. 通行能力分析
# ====================================================================

def compute_flow_rate(trajectories, s_section, duration_sec,
                      lane_id=None, fps=30):
    """计算通过虚拟检测断面的流量.

    Parameters
    ----------
    trajectories : list of dict
        至少含 frame_idx, track_id, s, lane_id
    s_section    : float  检测断面 Frenet s 坐标 (m)
    duration_sec : float  统计时段 (s)
    lane_id      : int or None  筛选车道 (None=全部)
    fps          : int

    Returns
    -------
    dict  {flow_vph, count, duration_sec, mean_headway,
           std_headway, min_headway, headways}
    """
    by_track = _group_by_track(trajectories)
    crossing_times = []

    for tid, recs in by_track.items():
        for i in range(1, len(recs)):
            if lane_id is not None and recs[i].get('lane_id') != lane_id:
                continue
            s_prev = recs[i - 1].get('s')
            s_curr = recs[i].get('s')
            if s_prev is None or s_curr is None:
                continue
            # 检测断面穿越
            if (s_prev < s_section <= s_curr) or (s_prev > s_section >= s_curr):
                t = recs[i]['frame_idx'] / fps
                crossing_times.append(t)

    crossing_times.sort()

    count = len(crossing_times)
    flow_vph = count / duration_sec * 3600 if duration_sec > 0 else 0.0

    headways = []
    for i in range(1, len(crossing_times)):
        headways.append(crossing_times[i] - crossing_times[i - 1])

    result = {
        'flow_vph': round(flow_vph, 1),
        'count': count,
        'duration_sec': duration_sec,
        'mean_headway': round(float(np.mean(headways)), 2) if headways else None,
        'std_headway': round(float(np.std(headways)), 2) if len(headways) > 1 else None,
        'min_headway': round(float(np.min(headways)), 2) if headways else None,
        'headways': [round(h, 3) for h in headways],
    }

    lane_str = f"车道 {lane_id}" if lane_id else "全部车道"
    print(f"[flow] {lane_str} s={s_section:.0f}m: "
          f"{count} 辆 / {duration_sec:.0f}s = {flow_vph:.0f} 辆/小时"
          + (f", 平均时距 {result['mean_headway']:.2f}s" if result['mean_headway'] else ""))
    return result


# ====================================================================
#  6. 速度热力图
# ====================================================================

def build_speed_heatmap(trajectories, s_range, d_range,
                        s_bin=5.0, d_bin=0.5, speed_unit='kmh'):
    """构建 Frenet 空间速度热力图.

    Parameters
    ----------
    trajectories : list of dict
        至少含 s (Frenet 纵向), d (Frenet 横向),
        speed_kmh 或 speed (m/s)
    s_range      : (s_min, s_max)  纵向范围 (m)
    d_range      : (d_min, d_max)  横向范围 (m)
    s_bin        : float  纵向格子大小 (m)
    d_bin        : float  横向格子大小 (m)
    speed_unit   : str  'kmh' 或 'ms'

    Returns
    -------
    dict  {speed_map, count_map, std_map, s_edges, d_edges, stats}
    """
    s_min, s_max = s_range
    d_min, d_max = d_range

    n_s = int(np.ceil((s_max - s_min) / s_bin))
    n_d = int(np.ceil((d_max - d_min) / d_bin))

    s_edges = np.linspace(s_min, s_min + n_s * s_bin, n_s + 1)
    d_edges = np.linspace(d_min, d_min + n_d * d_bin, n_d + 1)

    # 收集每个格子内的速度值
    speed_bins = [[[] for _ in range(n_d)] for _ in range(n_s)]

    for rec in trajectories:
        s = rec.get('s')
        d = rec.get('d')
        if s is None or d is None:
            continue

        si = int((s - s_min) / s_bin)
        di = int((d - d_min) / d_bin)

        if 0 <= si < n_s and 0 <= di < n_d:
            if speed_unit == 'kmh':
                spd = rec.get('speed_kmh')
            else:
                spd = rec.get('speed')
            if spd is not None and np.isfinite(spd):
                speed_bins[si][di].append(spd)

    speed_map = np.full((n_s, n_d), np.nan)
    count_map = np.zeros((n_s, n_d), dtype=int)
    std_map = np.full((n_s, n_d), np.nan)

    all_speeds = []
    for si in range(n_s):
        for di in range(n_d):
            vals = speed_bins[si][di]
            count_map[si, di] = len(vals)
            if vals:
                arr = np.array(vals)
                speed_map[si, di] = np.mean(arr)
                std_map[si, di] = np.std(arr) if len(arr) > 1 else 0.0
                all_speeds.extend(vals)

    stats = {}
    if all_speeds:
        all_arr = np.array(all_speeds)
        stats = {
            'global_mean': round(float(np.mean(all_arr)), 2),
            'global_std': round(float(np.std(all_arr)), 2),
            'min_speed': round(float(np.min(all_arr)), 2),
            'max_speed': round(float(np.max(all_arr)), 2),
            'total_points': len(all_speeds),
        }

    result = {
        'speed_map': speed_map,
        'count_map': count_map,
        'std_map': std_map,
        's_edges': s_edges,
        'd_edges': d_edges,
        'stats': stats,
    }

    print(f"[heatmap] 速度热力图: {n_s}×{n_d} 网格, "
          f"{stats.get('total_points', 0)} 个数据点, "
          f"全局均值 {stats.get('global_mean', 'N/A')} "
          f"{'km/h' if speed_unit == 'kmh' else 'm/s'}")
    return result


# ====================================================================
#  7. 综合分析
# ====================================================================

def run_full_analysis(trajectories, config=None):
    """运行全部交通分析.

    Parameters
    ----------
    trajectories : list of dict
        平滑后的轨迹数据, 至少含:
        frame_idx, track_id, lane_id, E, N, s, d,
        speed_kmh, vx, vy, s_speed
    config       : dict
        分析参数, 包含:
        - merge_lane_ids: list
        - main_lane_ids: list
        - merge_s_range: (s_min, s_max)
        - conflict_zones: list of dict
        - s_sections: list of float (虚拟检测断面)
        - s_range: (s_min, s_max)
        - d_range: (d_min, d_max)
        - fps: int
        - duration_sec: float

    Returns
    -------
    dict  完整分析结果
    """
    if config is None:
        config = {}

    fps = config.get('fps', 30)
    duration_sec = config.get('duration_sec', 300)

    print(f"\n{'=' * 60}")
    print(f"[analysis] 开始交通分析, 轨迹记录: {len(trajectories)} 条")
    print(f"{'=' * 60}")

    # 1. 纵向 TTC
    ttc_events = compute_ttc_longitudinal(trajectories)

    # 2. 二维 TTC
    ttc_2d_events = compute_ttc_2d(trajectories, fps=fps)

    # 3. PET
    conflict_zones = config.get('conflict_zones', [])
    pet_events = compute_pet(trajectories, conflict_zones, fps=fps) if conflict_zones else []

    # 4. 合流事件 + 间隙接受
    merge_lane_ids = config.get('merge_lane_ids', [])
    main_lane_ids = config.get('main_lane_ids', [])
    merge_s_range = config.get('merge_s_range', (0, 100))
    merge_events = []
    gap_analysis = {}
    if merge_lane_ids and main_lane_ids:
        merge_events = identify_merge_events(
            trajectories, merge_lane_ids, main_lane_ids, merge_s_range)
        gap_analysis = analyze_gap_acceptance(merge_events)

    # 5. 通行能力
    s_sections = config.get('s_sections', [])
    flow_results = {}
    for s_sec in s_sections:
        for lid in set(r.get('lane_id') for r in trajectories if r.get('lane_id') is not None):
            key = f"s={s_sec}_lane={lid}"
            flow_results[key] = compute_flow_rate(
                trajectories, s_sec, duration_sec, lane_id=lid, fps=fps)

    # 6. 速度热力图
    s_range = config.get('s_range', (0, 500))
    d_range = config.get('d_range', (-10, 10))
    heatmap = build_speed_heatmap(trajectories, s_range, d_range)

    # 汇总
    summary = {
        'total_ttc_severe': sum(1 for e in ttc_events if e['severity'] == 'severe'),
        'total_ttc_moderate': sum(1 for e in ttc_events if e['severity'] == 'moderate'),
        'total_ttc_minor': sum(1 for e in ttc_events if e['severity'] == 'minor'),
        'total_ttc_2d': len(ttc_2d_events),
        'total_pet_severe': sum(1 for e in pet_events if e['severity'] == 'severe'),
        'total_pet_moderate': sum(1 for e in pet_events if e['severity'] == 'moderate'),
        'total_merge_events': len(merge_events),
        'critical_gap': gap_analysis.get('critical_gap_50'),
    }

    print(f"\n{'=' * 60}")
    print(f"[analysis] 分析完成")
    print(f"  TTC: 严重 {summary['total_ttc_severe']}, "
          f"中等 {summary['total_ttc_moderate']}, "
          f"轻微 {summary['total_ttc_minor']}")
    print(f"  PET: 严重 {summary['total_pet_severe']}, "
          f"中等 {summary['total_pet_moderate']}")
    print(f"  合流: {summary['total_merge_events']} 次, "
          f"临界间隙 {summary['critical_gap']}s")
    print(f"{'=' * 60}")

    return {
        'ttc_events': ttc_events,
        'ttc_2d_events': ttc_2d_events,
        'pet_events': pet_events,
        'merge_events': merge_events,
        'gap_analysis': gap_analysis,
        'flow_results': flow_results,
        'speed_heatmap': heatmap,
        'summary': summary,
    }


# ====================================================================
#  8. 结果导出
# ====================================================================

def export_results(results, output_dir, format='json'):
    """导出分析结果.

    Parameters
    ----------
    results    : dict  run_full_analysis 的返回值
    output_dir : str or Path
    format     : str  'json' / 'csv' / 'both'
    """
    import json

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 序列化辅助: 处理 numpy 类型
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        raise TypeError(f"不可序列化: {type(obj)}")

    if format in ('json', 'both'):
        # 导出热力图为单独 npy
        heatmap = results.get('speed_heatmap', {})
        if heatmap.get('speed_map') is not None:
            np.save(output_dir / 'speed_heatmap.npy', heatmap['speed_map'])
            np.save(output_dir / 'count_map.npy', heatmap['count_map'])

        # 导出其他为 JSON (排除大的 numpy 数组)
        export_data = {}
        for key, val in results.items():
            if key == 'speed_heatmap':
                export_data[key] = {
                    'stats': val.get('stats', {}),
                    's_edges': val['s_edges'].tolist() if hasattr(val.get('s_edges'), 'tolist') else [],
                    'd_edges': val['d_edges'].tolist() if hasattr(val.get('d_edges'), 'tolist') else [],
                }
            else:
                try:
                    json.dumps(val, default=convert)
                    export_data[key] = val
                except (TypeError, ValueError):
                    export_data[key] = str(val)

        json_path = output_dir / 'analysis_results.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2, default=convert)

        print(f"[export] JSON → {json_path}")
        print(f"[export] 热力图 → {output_dir / 'speed_heatmap.npy'}")

    # 可选: 导出 TTC/PET 为 CSV
    if format in ('csv', 'both'):
        for name in ('ttc_events', 'ttc_2d_events', 'pet_events', 'merge_events'):
            data = results.get(name, [])
            if not data:
                continue
            import csv
            csv_path = output_dir / f'{name}.csv'
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)
            print(f"[export] CSV → {csv_path}")


# ====================================================================
#  CLI 入口
# ====================================================================

if __name__ == '__main__':
    import argparse
    import sys

    parser = argparse.ArgumentParser(description='Phase 5: 交通分析')
    parser.add_argument('--trajectories', type=str,
                        help='轨迹 JSON 文件路径')
    parser.add_argument('--config', type=str,
                        default='configs/video_pipeline.yaml',
                        help='配置文件路径')
    parser.add_argument('--video-name', type=str, default=None,
                        help='视频名称 (用于推导默认输出路径)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出目录 (默认 outputs/vedio/<video>/analysis/)')
    parser.add_argument('--format', type=str, default='both',
                        choices=['json', 'csv', 'both'],
                        help='导出格式')
    parser.add_argument('--demo', action='store_true',
                        help='使用模拟数据演示')

    args = parser.parse_args()

    # ---- 根据 --video-name 推导默认输出路径 ----
    if args.output is None:
        if args.video_name:
            args.output = f'outputs/vedio/{args.video_name}/analysis'
        else:
            args.output = 'outputs/vedio/analysis'

    if args.demo:
        print("[demo] 生成模拟轨迹数据...")
        np.random.seed(42)
        fps = 30
        n_frames = 900  # 30 秒
        n_vehicles = 8
        tracks = []
        for vid in range(n_vehicles):
            s0 = vid * 40.0
            speed = 15.0 + np.random.randn() * 2.0  # ~54 km/h
            for f in range(n_frames):
                s = s0 + speed * f / fps
                d = (vid % 3 - 1) * 3.6
                tracks.append({
                    'frame_idx': f,
                    'track_id': vid,
                    'lane_id': vid % 3,
                    'E': 500000 + s,
                    'N': 3400000 + d,
                    's': s,
                    'd': d,
                    'speed_kmh': speed * 3.6,
                    'vx': speed,
                    'vy': 0.0,
                    's_speed': speed,
                })

        config = {
            'fps': fps,
            'duration_sec': n_frames / fps,
            'merge_lane_ids': [99],
            'main_lane_ids': [0, 1, 2],
            'merge_s_range': (100, 200),
            'conflict_zones': [
                {'zone_id': 0, 's_min': 190, 's_max': 210, 'lane_id': 0},
            ],
            's_sections': [100, 200, 300],
            's_range': (0, 400),
            'd_range': (-8, 8),
        }

        results = run_full_analysis(tracks, config)
        export_results(results, args.output, args.format)
        print(f"\n[demo] 完成, 结果保存在 {args.output}/")
    else:
        if not args.trajectories:
            print("错误: 请指定 --trajectories 或使用 --demo")
            sys.exit(1)

        import json
        with open(args.trajectories, 'r', encoding='utf-8') as f:
            trajectories = json.load(f)

        try:
            import yaml
            with open(args.config, 'r', encoding='utf-8') as f:
                cfg = yaml.safe_load(f)
        except (ImportError, FileNotFoundError):
            cfg = {}

        # 从配置提取分析参数
        analysis_cfg = {
            'fps': cfg.get('video', {}).get('fps', 30),
        }

        results = run_full_analysis(trajectories, analysis_cfg)
        export_results(results, args.output, args.format)

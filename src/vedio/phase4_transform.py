# -*- coding: utf-8 -*-
"""
Phase 4: 坐标变换 + 物理量计算
    像素→UTM 坐标变换、Frenet 坐标投影、中心线加密、Savitzky-Golay 轨迹平滑

对应文档: src/vedio/VEDIO_README.md 第 8.4 节 (Frenet 投影) / 第 13 节 (Phase 4 规格)
"""

import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

from preload_utils import preload_geotiff

try:
    from .track_smoothing import (
        apply_rts_smoothing,
        detect_trajectory_gaps,
        remove_outliers_mad,
        enforce_physics,
        compute_quality_grade,
    )
except ImportError:
    try:
        from track_smoothing import (
            apply_rts_smoothing,
            detect_trajectory_gaps,
            remove_outliers_mad,
            enforce_physics,
            compute_quality_grade,
        )
    except ImportError:
        apply_rts_smoothing = None
        detect_trajectory_gaps = None
        remove_outliers_mad = None
        enforce_physics = None
        compute_quality_grade = None


# =====================================================================
#  1. 像素 → UTM 坐标变换
# =====================================================================

def pixel_to_utm(px, py, H_frame_to_ortho, geo_transform):
    """
    将单帧像素坐标转换为 UTM 坐标.

    变换链路:
      1. H @ [px, py, 1] → 齐次正射图像素坐标, 除以第三分量得 (u, v)
      2. GeoTIFF 仿射变换: E = c + u*a, N = f + v*e

    Parameters
    ----------
    px, py             : float            像素坐标 (去畸变帧)
    H_frame_to_ortho   : (3, 3) ndarray   帧→正射图 Homography 矩阵
    geo_transform      : rasterio.Affine  GeoTIFF 仿射变换参数

    Returns
    -------
    E, N : float   UTM 东向 / 北向坐标 (米)
    """
    # 齐次坐标
    p = H_frame_to_ortho @ np.array([px, py, 1.0])
    u = p[0] / p[2]
    v = p[1] / p[2]

    # GeoTIFF 仿射: 通常 b=d=0 (无旋转)
    E = geo_transform.c + u * geo_transform.a + v * geo_transform.b
    N = geo_transform.f + u * geo_transform.d + v * geo_transform.e

    return E, N


def batch_pixel_to_utm(px_coords, py_coords, H_frame_to_ortho, geo_transform):
    """
    批量像素→UTM 坐标变换 (向量化).

    Parameters
    ----------
    px_coords          : 1-D array-like   像素 x 坐标序列
    py_coords          : 1-D array-like   像素 y 坐标序列
    H_frame_to_ortho   : (3, 3) ndarray   帧→正射图 Homography 矩阵
    geo_transform      : rasterio.Affine  GeoTIFF 仿射变换参数

    Returns
    -------
    E_array, N_array : ndarray   UTM 东向 / 北向坐标数组 (米)
    """
    px_coords = np.asarray(px_coords, dtype=np.float64)
    py_coords = np.asarray(py_coords, dtype=np.float64)
    n = px_coords.shape[0]

    # 齐次坐标 (3, N)
    ones = np.ones(n, dtype=np.float64)
    pts_homo = np.vstack([px_coords, py_coords, ones])  # (3, N)

    # Homography 投影
    p = H_frame_to_ortho @ pts_homo  # (3, N)
    u = p[0] / p[2]
    v = p[1] / p[2]

    # GeoTIFF 仿射变换
    E = geo_transform.c + u * geo_transform.a + v * geo_transform.b
    N = geo_transform.f + u * geo_transform.d + v * geo_transform.e

    return E, N


# =====================================================================
#  2. 中心线加密
# =====================================================================

def densify_centerline(points, max_spacing=0.5):
    """
    沿中心线段插值加密, 确保节点间距不超过 max_spacing 米.

    弯道处原始 Lanelet2 节点可能稀疏, 导致 Frenet 投影精度下降.
    加密后每段均为短直线, 弯道投影更准确.

    Parameters
    ----------
    points      : list of (x, y)   中心线节点坐标 (UTM)
    max_spacing : float            最大允许间距 (米), 默认 0.5m

    Returns
    -------
    dense : list of (x, y)   加密后的中心线节点
    """
    if len(points) < 2:
        return list(points)

    dense = [points[0]]
    for i in range(len(points) - 1):
        A = np.array(points[i], dtype=np.float64)
        B = np.array(points[i + 1], dtype=np.float64)
        seg_vec = B - A
        seg_len = np.linalg.norm(seg_vec)

        if seg_len < 1e-10:
            continue

        n_segments = max(1, int(np.ceil(seg_len / max_spacing)))
        for j in range(1, n_segments + 1):
            t = j / n_segments
            pt = A + t * seg_vec
            dense.append((float(pt[0]), float(pt[1])))

    return dense


# =====================================================================
#  3. Frenet 坐标投影
# =====================================================================

def project_to_frenet(E, N, centerline_points):
    """
    将 UTM 坐标投影到中心线的 Frenet 坐标系.

    算法 (VEDIO_README 8.4.1):
      遍历中心线每条线段, 将目标点投影到线段上, 找距离最小的投影点.
      s = 累积弧长 + 投影在线段上的距离
      d = 叉积确定的横向偏移 (左正右负, 按行驶方向)

    Parameters
    ----------
    E, N               : float           目标点 UTM 坐标
    centerline_points   : list of (x, y)  中心线节点序列 (UTM, 已加密)

    Returns
    -------
    s : float   沿中心线的纵向距离 (米, 从中心线起点算起)
    d : float   到中心线的横向距离 (米, 左正右负)
    """
    pts = np.array(centerline_points, dtype=np.float64)  # (M, 2)
    point = np.array([E, N], dtype=np.float64)

    best_s = 0.0
    best_d = 0.0
    min_dist = float('inf')
    cumulative_s = 0.0

    for i in range(len(pts) - 1):
        A = pts[i]
        B = pts[i + 1]
        AB = B - A
        seg_len = np.linalg.norm(AB)

        if seg_len < 1e-10:
            continue

        AB_unit = AB / seg_len
        AP = point - A

        # 投影参数 t (0=A, 1=B)
        t = np.dot(AP, AB_unit) / seg_len
        t_clamped = float(np.clip(t, 0.0, 1.0))

        proj = A + t_clamped * AB
        dist = np.linalg.norm(point - proj)

        if dist < min_dist:
            min_dist = dist
            best_s = cumulative_s + t_clamped * seg_len

            # 横向距离: 叉积判断方向 (左正右负)
            # cross = AB_unit_x * AP_y - AB_unit_y * AP_x
            cross = AB_unit[0] * AP[1] - AB_unit[1] * AP[0]
            best_d = cross

        cumulative_s += seg_len

    return best_s, best_d


# =====================================================================
#  4. Lanelet2 地图加载与查询
# =====================================================================

def load_lanelet2_map(map_path, origin_lat=None, origin_lon=None):
    """
    加载 Lanelet2 地图 (.osm 文件).

    优先尝试 lanelet2 Python 包; 若不可用则回退到 OSM XML 解析,
    提取所有 linestring 及其节点坐标.

    Parameters
    ----------
    map_path   : str or Path   Lanelet2 .osm 地图文件路径
    origin_lat : float or None WGS84 参考原点纬度 (lanelet2.io.Origin 需要)
    origin_lon : float or None WGS84 参考原点经度

    Returns
    -------
    map_data : object   lanelet2 地图对象 (如果 lanelet2 可用)
              或 dict   回退解析结果:
                'lanelets'     : list of dict {id, centerline, left_bound, right_bound}
                'linestrings'  : list of dict {id, points}
    """
    map_path = Path(map_path)
    if not map_path.exists():
        raise FileNotFoundError(f"[lanelet] 地图文件不存在: {map_path}")

    # ---- 尝试 lanelet2 包 ----
    try:
        import lanelet2
        if origin_lat is not None and origin_lon is not None:
            origin = lanelet2.io.Origin(origin_lat, origin_lon)
            map_data = lanelet2.io.load(str(map_path), origin)
        else:
            map_data = lanelet2.io.load(str(map_path))

        n_lanelets = len(map_data.laneletLayer)
        n_ls = len(map_data.lineStringLayer)
        print(f"[lanelet] lanelet2 加载成功: {n_lanelets} lanelets, {n_ls} linestrings")
        return map_data

    except ImportError:
        print("[lanelet] lanelet2 包不可用, 回退到 OSM XML 解析")
    except Exception as e:
        print(f"[lanelet] lanelet2 加载失败 ({e}), 回退到 OSM XML 解析")

    # ---- 回退: 手动解析 OSM XML ----
    return _parse_osm_map(map_path)


def _parse_osm_map(map_path):
    """
    手动解析 Lanelet2 .osm XML 文件, 提取 linestring 和 lanelet.

    Parameters
    ----------
    map_path : Path   .osm 文件路径

    Returns
    -------
    result : dict
        'nodes'       : {node_id: (x, y)}
        'linestrings' : [{id, points: [(x,y),...], tags: dict}, ...]
        'lanelets'    : [{id, centerline_id, left_bound_id, right_bound_id, tags: dict}, ...]
    """
    tree = ET.parse(str(map_path))
    root = tree.getroot()

    # 解析节点
    nodes = {}
    for node in root.findall('node'):
        nid = int(node.get('id'))
        # Lanelet2 OSM 中节点坐标存在 <tag k="local_x"> / <tag k="local_y">
        # 或直接使用 lat/lon 属性
        local_x, local_y = None, None
        for tag in node.findall('tag'):
            if tag.get('k') == 'local_x':
                local_x = float(tag.get('v'))
            elif tag.get('k') == 'local_y':
                local_y = float(tag.get('v'))

        if local_x is not None and local_y is not None:
            nodes[nid] = (local_x, local_y)
        else:
            # 回退到 lat/lon (精度有限)
            lat = float(node.get('lat', 0))
            lon = float(node.get('lon', 0))
            nodes[nid] = (lon, lat)

    # 解析 way (linestring)
    linestrings = []
    ls_index = {}
    for way in root.findall('way'):
        wid = int(way.get('id'))
        nd_refs = [int(nd.get('ref')) for nd in way.findall('nd')]
        tags = {t.get('k'): t.get('v') for t in way.findall('tag')}

        pts = []
        for ref in nd_refs:
            if ref in nodes:
                pts.append(nodes[ref])

        ls_data = {'id': wid, 'points': pts, 'tags': tags}
        linestrings.append(ls_data)
        ls_index[wid] = ls_data

    # 解析 relation (lanelet)
    lanelets = []
    for rel in root.findall('relation'):
        rid = int(rel.get('id'))
        tags = {t.get('k'): t.get('v') for t in rel.findall('tag')}

        # 只处理 type=lanelet 的 relation
        if tags.get('type', '') != 'lanelet':
            continue

        centerline_id = None
        left_bound_id = None
        right_bound_id = None
        for member in rel.findall('member'):
            role = member.get('role', '')
            ref = int(member.get('ref'))
            if role == 'centerline':
                centerline_id = ref
            elif role == 'left':
                left_bound_id = ref
            elif role == 'right':
                right_bound_id = ref

        # 从 linestring 构建中心线
        centerline = []
        if centerline_id is not None and centerline_id in ls_index:
            centerline = ls_index[centerline_id]['points']

        lanelets.append({
            'id': rid,
            'centerline': centerline,
            'centerline_id': centerline_id,
            'left_bound_id': left_bound_id,
            'right_bound_id': right_bound_id,
            'tags': tags,
        })

    result = {
        'nodes': nodes,
        'linestrings': linestrings,
        'lanelets': lanelets,
    }

    print(f"[lanelet] OSM 解析完成: {len(nodes)} 节点, "
          f"{len(linestrings)} linestrings, {len(lanelets)} lanelets")

    return result


def find_nearest_lanelet(E, N, lanelet_map, centerlines_cache=None, max_dist=5.0):
    """
    查找距离 (E, N) 最近的车道, 并提取其加密中心线.

    优先使用 lanelet2.geometry.findNearest; 若不可用则回退到
    OSM 解析结果的逐 lanelet 遍历.

    Parameters
    ----------
    E, N              : float           UTM 坐标
    lanelet_map        : object         lanelet2 地图对象 或 OSM 解析 dict
    centerlines_cache  : dict or None   已加密中心线缓存 {lanelet_id: [(x,y),...]}
    max_dist           : float          最大匹配距离 (米), 超过返回 None

    Returns
    -------
    result : dict or None
        {'lane_id': int, 'centerline': list of (x,y), 'distance': float}
        如果最近车道距离超过 max_dist, 返回 None
    """
    if centerlines_cache is None:
        centerlines_cache = {}

    # ---- 尝试 lanelet2 API ----
    try:
        import lanelet2
        from lanelet2.geometry import findNearest
        from lanelet2.core import BasicPoint2d

        if hasattr(lanelet_map, 'laneletLayer'):
            p = BasicPoint2d(E, N)
            nearest = findNearest(lanelet_map.laneletLayer, p, 1)
            if not nearest:
                return None

            dist = nearest[0][0]
            if dist > max_dist:
                return None

            lanelet_obj = nearest[0][1]
            lane_id = lanelet_obj.id

            # 缓存加密中心线
            if lane_id not in centerlines_cache:
                cl_raw = [(pt.x, pt.y) for pt in lanelet_obj.centerline]
                centerlines_cache[lane_id] = densify_centerline(cl_raw)

            return {
                'lane_id': lane_id,
                'centerline': centerlines_cache[lane_id],
                'distance': dist,
            }

    except ImportError:
        pass
    except Exception as e:
        print(f"[frenet] lanelet2 查询异常 ({e}), 回退到 OSM 遍历")

    # ---- 回退: OSM 解析结果遍历 ----
    if isinstance(lanelet_map, dict) and 'lanelets' in lanelet_map:
        return _find_nearest_lanelet_osm(E, N, lanelet_map, centerlines_cache, max_dist)

    return None


def _find_nearest_lanelet_osm(E, N, lanelet_map, centerlines_cache, max_dist):
    """
    在 OSM 解析的 lanelet 列表中查找最近车道.

    Parameters
    ----------
    E, N              : float
    lanelet_map        : dict   _parse_osm_map 返回的结果
    centerlines_cache  : dict
    max_dist           : float

    Returns
    -------
    result : dict or None
    """
    point = np.array([E, N], dtype=np.float64)
    best_lanelet = None
    best_dist = float('inf')

    for ll in lanelet_map['lanelets']:
        cl = ll.get('centerline', [])
        if len(cl) < 2:
            continue

        # 计算到中心线的最短距离
        pts = np.array(cl, dtype=np.float64)
        # 向量化: 到每条线段的距离
        for i in range(len(pts) - 1):
            A = pts[i]
            B = pts[i + 1]
            AB = B - A
            seg_len_sq = np.dot(AB, AB)
            if seg_len_sq < 1e-20:
                continue
            AP = point - A
            t = np.clip(np.dot(AP, AB) / seg_len_sq, 0.0, 1.0)
            proj = A + t * AB
            dist = np.linalg.norm(point - proj)
            if dist < best_dist:
                best_dist = dist
                best_lanelet = ll

    if best_lanelet is None or best_dist > max_dist:
        return None

    lane_id = best_lanelet['id']

    # 缓存加密中心线
    if lane_id not in centerlines_cache:
        cl_raw = best_lanelet.get('centerline', [])
        centerlines_cache[lane_id] = densify_centerline(cl_raw)

    return {
        'lane_id': lane_id,
        'centerline': centerlines_cache[lane_id],
        'distance': best_dist,
    }


# =====================================================================
#  5. Savitzky-Golay 轨迹平滑
# =====================================================================

def smooth_trajectories(trajectories, window_pos=11, window_vel=11,
                        window_acc=15, polyorder=3, fps=30):
    """
    对多条轨迹做 Savitzky-Golay 平滑, 计算速度和加速度.

    注意: 如果上游已做 RTS 平滑, 位置已很干净, 窗口可缩短.
      - 速度窗口: 11 帧 (从 15 缩短, 因 RTS 已去除大部分位置噪声)
      - 加速度窗口: 15 帧 (从 21 缩短)

    算法 (VEDIO_README 13.1):
      a. savgol_filter 对 E,N 坐标平滑 (window_pos, polyorder) → 平滑位置
      b. savgol_filter deriv=1 (window_vel) → 速度 vx, vy (m/s)
      c. speed = sqrt(vx^2 + vy^2)
      d. savgol_filter deriv=2 (window_acc) → 加速度
      e. 同理对 s 坐标: 纵向速度和加速度

    轨迹首尾各 window//2 帧精度下降, 做裁剪标记.

    Parameters
    ----------
    trajectories : list of dict   [{frame_idx, track_id, E, N, s, d, lane_id}, ...]
    window_pos   : int            位置平滑窗口 (帧), 默认 11
    window_vel   : int            速度计算窗口 (帧), 默认 11
    window_acc   : int            加速度计算窗口 (帧), 默认 15
    polyorder    : int            多项式阶数, 默认 3
    fps          : float          视频帧率, 默认 30

    Returns
    -------
    smoothed : list of dict   原字段 + {x_smooth, y_smooth, vx, vy, speed_kmh,
                                     ax, ay, s_speed, s_accel, edge_clip,
                                     quality_grade, quality_metrics}
    """
    from scipy.signal import savgol_filter

    if not trajectories:
        print("[smooth] 警告: 轨迹列表为空")
        return []

    # 按 track_id 分组
    tracks = defaultdict(list)
    for pt in trajectories:
        tracks[pt['track_id']].append(pt)

    smoothed_all = []
    n_tracks = len(tracks)

    for track_id, pts in tracks.items():
        # 按帧号排序
        pts.sort(key=lambda p: p['frame_idx'])
        n = len(pts)

        # 窗口长度不能超过轨迹长度, 且必须为奇数
        w_pos = min(window_pos, n)
        w_vel = min(window_vel, n)
        w_acc = min(window_acc, n)
        # 确保 >= polyorder+1 且为奇数
        for w_name, w_val in [('pos', w_pos), ('vel', w_vel), ('acc', w_acc)]:
            min_w = polyorder + 1
            if w_val % 2 == 0:
                w_val += 1
            if w_val < min_w:
                w_val = min_w
                if w_val % 2 == 0:
                    w_val += 1
            if w_name == 'pos':
                w_pos = w_val
            elif w_name == 'vel':
                w_vel = w_val
            else:
                w_acc = w_val

        # 提取坐标序列
        E_arr = np.array([p['E'] for p in pts], dtype=np.float64)
        N_arr = np.array([p['N'] for p in pts], dtype=np.float64)
        s_arr = np.array([p['s'] if p.get('s') is not None else 0.0
                          for p in pts], dtype=np.float64)

        # ---- a. 平滑位置 ----
        x_smooth = savgol_filter(E_arr, w_pos, polyorder)
        y_smooth = savgol_filter(N_arr, w_pos, polyorder)

        # ---- b. 速度 (deriv=1, 输出单位 m/frame, 乘 fps 得 m/s) ----
        vx = savgol_filter(E_arr, w_vel, polyorder, deriv=1) * fps
        vy = savgol_filter(N_arr, w_vel, polyorder, deriv=1) * fps

        # ---- c. 速率 ----
        speed = np.sqrt(vx ** 2 + vy ** 2)
        speed_kmh = speed * 3.6

        # ---- d. 加速度 (deriv=2, 乘 fps^2 得 m/s^2) ----
        ax = savgol_filter(E_arr, w_acc, polyorder, deriv=2) * fps ** 2
        ay = savgol_filter(N_arr, w_acc, polyorder, deriv=2) * fps ** 2

        # ---- e. 纵向 (Frenet s) 速度和加速度 ----
        s_speed = savgol_filter(s_arr, w_vel, polyorder, deriv=1) * fps  # m/s
        s_accel = savgol_filter(s_arr, w_acc, polyorder, deriv=2) * fps ** 2  # m/s^2

        # ---- 边缘裁剪标记 ----
        clip_edge = max(w_pos, w_vel, w_acc) // 2

        # 组装结果
        for i, pt in enumerate(pts):
            entry = dict(pt)
            entry['x_smooth'] = float(x_smooth[i])
            entry['y_smooth'] = float(y_smooth[i])
            entry['vx'] = float(vx[i])
            entry['vy'] = float(vy[i])
            entry['speed_kmh'] = float(speed_kmh[i])
            entry['ax'] = float(ax[i])
            entry['ay'] = float(ay[i])
            entry['s_speed'] = float(s_speed[i])
            entry['s_accel'] = float(s_accel[i])

            # 标记首尾边缘帧 (平滑精度下降)
            if i < clip_edge or i >= n - clip_edge:
                entry['edge_clip'] = True
            else:
                entry['edge_clip'] = False

            smoothed_all.append(entry)

        # ---- 统计 ----
        valid_mask = np.array([not (i < clip_edge or i >= n - clip_edge)
                               for i in range(n)])
        if valid_mask.sum() > 0:
            mean_speed = speed_kmh[valid_mask].mean()
            max_speed = speed_kmh[valid_mask].max()
            std_speed = speed_kmh[valid_mask].std()
        else:
            mean_speed = float(speed_kmh.mean())
            max_speed = float(speed_kmh.max())
            std_speed = float(speed_kmh.std())

        # ---- Stage 5: 质量评分 ----
        grade = 'B'
        q_metrics = {}
        if compute_quality_grade is not None:
            # 用 S-G 结果构造带 speed_kmh 的 pts 供评分
            pts_with_speed = [
                {'frame_idx': pts[i]['frame_idx'],
                 'speed_kmh': float(speed_kmh[i])}
                for i in range(n)
            ]
            grade, q_metrics = compute_quality_grade(
                pts_with_speed, fps=fps,
                pos_correction=float(np.sqrt(np.mean(
                    (x_smooth - E_arr) ** 2 + (y_smooth - N_arr) ** 2
                ))),
            )
        # 写入每个轨迹点
        for i, pt in enumerate(pts):
            smoothed_all[-(n - i)]['quality_grade'] = grade

        print(f"[smooth] track_id={track_id}: {n} 帧, "
              f"均值速度={mean_speed:.1f} km/h, "
              f"最大速度={max_speed:.1f} km/h, "
              f"速度标准差={std_speed:.1f} km/h, "
              f"裁剪边缘={clip_edge} 帧, "
              f"质量={grade}")

    print(f"[smooth] 完成: {n_tracks} 条轨迹, {len(smoothed_all)} 个轨迹点")

    return smoothed_all


# =====================================================================
#  6. 轨迹噪声滤波
# =====================================================================

def filter_trajectory_noise(tracks, median_window=5, max_speed_kmh=120.0,
                            fps=30):
    """
    对每条轨迹的 UTM 坐标做中值滤波, 去除检测质心抖动引起的速度尖峰.

    算法:
      1. 对 E, N 坐标序列做滑动中值滤波 (window=median_window)
         → 消除单帧/短时位置跳变
      2. 用滤波后的坐标计算速度
      3. 对超过 max_speed_kmh 的速度帧做线性插值替换
         → 消除残余异常值

    Parameters
    ----------
    tracks        : dict  {track_id: [pts_sorted_by_frame]}
                      每个点需含 'E', 'N', 'frame_idx'
    median_window : int   中值滤波窗口大小 (奇数, 默认 5)
    max_speed_kmh : float 最大合理速度 (km/h, 默认 120)
    fps           : float 视频帧率

    Returns
    -------
    tracks : dict  原地修改并返回 (E, N, speed_kmh 已更新)
    """
    from scipy.signal import medfilt

    if median_window < 3:
        median_window = 3
    if median_window % 2 == 0:
        median_window += 1

    n_filtered_total = 0
    n_clamped_total = 0

    for track_id, pts in tracks.items():
        n = len(pts)
        if n < median_window:
            continue

        # 提取坐标序列
        E_arr = np.array([p['E'] for p in pts], dtype=np.float64)
        N_arr = np.array([p['N'] for p in pts], dtype=np.float64)

        # ---- Step 1: 中值滤波平滑位置 ----
        E_filt = medfilt(E_arr, kernel_size=median_window)
        N_filt = medfilt(N_arr, kernel_size=median_window)

        # 统计滤波修正量
        pos_diff = np.sqrt((E_filt - E_arr)**2 + (N_filt - N_arr)**2)
        n_filtered = int((pos_diff > 0.01).sum())  # > 1cm 视为被修正
        n_filtered_total += n_filtered

        # 更新坐标
        for i in range(n):
            pts[i]['E'] = float(E_filt[i])
            pts[i]['N'] = float(N_filt[i])

        # ---- Step 2: 重新计算速度 ----
        for i in range(n):
            if i == 0:
                pts[i]['speed_kmh'] = 0.0
            else:
                dE = pts[i]['E'] - pts[i - 1]['E']
                dN = pts[i]['N'] - pts[i - 1]['N']
                dist = np.sqrt(dE**2 + dN**2)
                dt = (pts[i]['frame_idx'] - pts[i - 1]['frame_idx']) / fps
                pts[i]['speed_kmh'] = dist / dt * 3.6 if dt > 0 else 0.0

        # ---- Step 3: 速度异常值插值替换 ----
        speeds = np.array([p['speed_kmh'] for p in pts], dtype=np.float64)
        outlier_mask = speeds > max_speed_kmh
        n_clamped = int(outlier_mask.sum())

        if n_clamped > 0:
            valid_indices = np.where(~outlier_mask)[0]
            outlier_indices = np.where(outlier_mask)[0]

            if len(valid_indices) >= 2:
                # 用有效速度值做线性插值填充异常帧
                speeds[outlier_indices] = np.interp(
                    outlier_indices, valid_indices, speeds[valid_indices]
                )
            else:
                # 几乎全是异常值, 强制设为 0
                speeds[outlier_indices] = 0.0

            # 回写
            for i in range(n):
                pts[i]['speed_kmh'] = float(speeds[i])

        n_clamped_total += n_clamped

        # ---- Step 4: 零位移帧插值修正 ----
        # 中值滤波可能将相邻振荡值坍缩为相同值, 导致位移为 0.
        # 对位移 < min_disp 的帧, 用前后正常帧线性插值.
        # 仅对正射图总路径长度 >= min_total_ortho_px 的轨迹生效, 短轨迹跳过.
        min_total_ortho_px = 5000  # 正射图像素路径长度阈值 (px)
        total_ortho_len = 0.0
        for i in range(1, n):
            dx = pts[i].get('cx_ortho', 0) - pts[i - 1].get('cx_ortho', 0)
            dy = pts[i].get('cy_ortho', 0) - pts[i - 1].get('cy_ortho', 0)
            total_ortho_len += np.sqrt(dx**2 + dy**2)

        n_zero = 0
        if total_ortho_len >= min_total_ortho_px:
            min_disp = 0.01  # 米
            E_arr2 = np.array([p['E'] for p in pts], dtype=np.float64)
            N_arr2 = np.array([p['N'] for p in pts], dtype=np.float64)
            zero_mask = np.zeros(n, dtype=bool)
            for i in range(1, n):
                dE = E_arr2[i] - E_arr2[i - 1]
                dN = N_arr2[i] - N_arr2[i - 1]
                if np.sqrt(dE**2 + dN**2) < min_disp:
                    zero_mask[i] = True
            n_zero = int(zero_mask.sum())

            if n_zero > 0:
                # 找到所有正常帧索引, 用于插值锚点
                good_idx = np.where(~zero_mask)[0]
                zero_idx = np.where(zero_mask)[0]

                if len(good_idx) >= 2:
                    # 按帧序号插值 (确保匀速运动假设)
                    frame_indices = np.array(
                        [pts[i]['frame_idx'] for i in range(n)],
                        dtype=np.float64)
                    good_frames = frame_indices[good_idx]
                    E_interp = np.interp(frame_indices, good_frames,
                                         E_arr2[good_idx])
                    N_interp = np.interp(frame_indices, good_frames,
                                         N_arr2[good_idx])

                    for i in zero_idx:
                        pts[i]['E'] = float(E_interp[i])
                        pts[i]['N'] = float(N_interp[i])

                # 重新计算修正帧的速度
                for i in range(1, n):
                    dE = pts[i]['E'] - pts[i - 1]['E']
                    dN = pts[i]['N'] - pts[i - 1]['N']
                    dist = np.sqrt(dE**2 + dN**2)
                    dt = (pts[i]['frame_idx']
                          - pts[i - 1]['frame_idx']) / fps
                    pts[i]['speed_kmh'] = dist / dt * 3.6 if dt > 0 else 0.0

        if n_filtered > 0 or n_clamped > 0 or n_zero > 0:
            valid_speeds = [p['speed_kmh'] for p in pts[1:]]
            mean_spd = np.mean(valid_speeds) if valid_speeds else 0
            max_spd = np.max(valid_speeds) if valid_speeds else 0
            print(f"[filter] track_id={track_id}: {n} 帧, "
                  f"位置修正={n_filtered}, 速度钳位={n_clamped}, "
                  f"零位移插值={n_zero} (ortho_len={total_ortho_len:.0f}px), "
                  f"滤波后: mean={mean_spd:.1f}, max={max_spd:.1f} km/h")

    print(f"[filter] 完成: 位置修正={n_filtered_total} 点, "
          f"速度钳位={n_clamped_total} 点")
    return tracks


# =====================================================================
#  7. 简化管线: 仅 UTM 变换 + 原始速度计算
# =====================================================================

def convert_trajectories_to_utm(pixel_trajectories, frame_transforms,
                                geo_transform, fps=30,
                                median_window=5, max_speed_kmh=120.0,
                                rts_config=None):
    """
    像素轨迹 → UTM 坐标 + 原始速度 (无平滑, 无 Frenet).

    Parameters
    ----------
    pixel_trajectories : list of dict
        [{frame_idx, track_id, cx_px, cy_px, ...}, ...]
    frame_transforms   : ndarray (N, 3, 3)
        Phase2 产出的 H_frame_to_ortho 数组
    geo_transform      : rasterio.Affine
        GeoTIFF 仿射变换参数
    fps                : float
        视频帧率 (默认 30)
    median_window      : int
        中值滤波窗口大小 (默认 5, 0=禁用)
    max_speed_kmh      : float
        最大合理速度 (默认 120 km/h, 超过将被插值替换)

    Returns
    -------
    result : dict
        'trajectories' : list of dict  [{..., E, N, speed_kmh}, ...]
        'tracks'       : dict  {track_id: [pts_sorted_by_frame]}
        'stats'        : dict
    """
    tracks = defaultdict(list)
    n_total = len(pixel_trajectories)
    n_skipped = 0

    print(f"[transform] 开始 UTM 变换: {n_total} 个轨迹点")

    for idx, pt in enumerate(pixel_trajectories):
        frame_idx = pt['frame_idx']
        track_id = pt.get('track_id', -1)
        px = pt.get('cx_px', pt.get('cx', 0))
        py = pt.get('cy_px', pt.get('cy', 0))

        if frame_idx >= frame_transforms.shape[0]:
            n_skipped += 1
            continue

        H_frame_to_ortho = frame_transforms[frame_idx]
        E, N = pixel_to_utm(px, py, H_frame_to_ortho, geo_transform)

        entry = dict(pt)
        entry['E'] = E
        entry['N'] = N
        tracks[track_id].append(entry)

        if (idx + 1) % 5000 == 0 or (idx + 1) == n_total:
            print(f"[transform] 进度: {idx + 1}/{n_total} "
                  f"({(idx + 1) / n_total * 100:.1f}%)")

    # 按 track_id 排序 + 计算原始速度
    all_records = []
    for track_id, pts in tracks.items():
        pts.sort(key=lambda p: p['frame_idx'])
        for i in range(len(pts)):
            if i == 0:
                pts[i]['speed_kmh'] = 0.0
            else:
                dE = pts[i]['E'] - pts[i - 1]['E']
                dN = pts[i]['N'] - pts[i - 1]['N']
                dist = np.sqrt(dE ** 2 + dN ** 2)
                dt = (pts[i]['frame_idx'] - pts[i - 1]['frame_idx']) / fps
                pts[i]['speed_kmh'] = dist / dt * 3.6 if dt > 0 else 0.0
        all_records.extend(pts)

    print(f"[transform] UTM 变换完成: {len(all_records)} 点, "
          f"{len(tracks)} 条轨迹, 跳过 {n_skipped} 点")

    # ---- 轨迹噪声滤波 (中值滤波 + 速度异常值替换) ----
    if median_window > 0:
        print(f"[transform] 应用中值滤波: window={median_window}, "
              f"max_speed={max_speed_kmh} km/h")
        filter_trajectory_noise(tracks, median_window=median_window,
                                max_speed_kmh=max_speed_kmh, fps=fps)

    # ---- 解析全部平滑配置 ----
    rts_cfg = rts_config or {}

    # ---- Stage 0: 间隙检测 ----
    n_gaps_total = 0
    if detect_trajectory_gaps is not None:
        for track_id, pts in tracks.items():
            segments, gaps = detect_trajectory_gaps(
                pts, max_gap_frames=rts_cfg.get('max_gap_frames', 3)
            )
            n_gaps_total += len(gaps)
            if gaps:
                pts[0]['_has_gaps'] = True
        if n_gaps_total > 0:
            print(f"[transform] 检测到 {n_gaps_total} 处帧间隙")

    # ---- Stage 1: MAD 异常值剔除 ----
    n_outliers_total = 0
    outlier_cfg = rts_cfg.get('outlier', {})
    if outlier_cfg.get('enabled', False) and remove_outliers_mad is not None:
        n_sigma = outlier_cfg.get('n_sigma', 3.0)
        for track_id, pts in tracks.items():
            if len(pts) < 5:
                continue
            E_arr = np.array([p['E'] for p in pts], dtype=np.float64)
            N_arr = np.array([p['N'] for p in pts], dtype=np.float64)
            E_clean, N_clean, outlier_mask, n_removed = remove_outliers_mad(
                E_arr, N_arr, n_sigma=n_sigma
            )
            if n_removed > 0:
                n_outliers_total += n_removed
                # 将异常点坐标替换为线性插值
                clean_idx = np.where(~outlier_mask)[0]
                outlier_idx = np.where(outlier_mask)[0]
                if len(clean_idx) >= 2:
                    frames_all = np.array(
                        [p['frame_idx'] for p in pts], dtype=np.float64)
                    E_interp = np.interp(frames_all, frames_all[clean_idx],
                                         E_arr[clean_idx])
                    N_interp = np.interp(frames_all, frames_all[clean_idx],
                                         N_arr[clean_idx])
                    for i in outlier_idx:
                        pts[i]['E'] = float(E_interp[i])
                        pts[i]['N'] = float(N_interp[i])
        if n_outliers_total > 0:
            print(f"[transform] MAD 异常值剔除: 共修正 {n_outliers_total} 点")

    # ---- Stage 2: RTS 后向平滑 (6D Kalman) ----
    if rts_cfg.get('enabled', False) and apply_rts_smoothing is not None:
        apply_rts_smoothing(
            tracks,
            process_noise_pos=rts_cfg.get('process_noise_pos', 0.5),
            process_noise_vel=rts_cfg.get('process_noise_vel', 0.1),
            measurement_noise=rts_cfg.get('measurement_noise', 2.0),
            min_track_length=rts_cfg.get('min_track_length', 6),
            fps=fps,
            state_dim=rts_cfg.get('state_dim', 6),
            sigma_accel=rts_cfg.get('sigma_accel', 2.0),
            sigma_pos=rts_cfg.get('sigma_pos', 0.1),
        )

    # ---- Stage 3: 物理约束校验 ----
    physics_cfg = rts_cfg.get('physics', {})
    n_physics_violations_total = 0
    if physics_cfg.get('enabled', False) and enforce_physics is not None:
        for track_id, pts in tracks.items():
            if len(pts) < 3:
                continue
            E_arr = np.array([p['E'] for p in pts], dtype=np.float64)
            N_arr = np.array([p['N'] for p in pts], dtype=np.float64)
            E_out, N_out, n_viol = enforce_physics(
                E_arr, N_arr, fps=fps,
                max_speed_kmh=physics_cfg.get('max_speed_kmh', 140.0),
                max_accel=physics_cfg.get('max_accel', 6.0),
                max_jerk=physics_cfg.get('max_jerk', 10.0),
            )
            if n_viol > 0:
                n_physics_violations_total += n_viol
                for i in range(len(pts)):
                    pts[i]['E'] = float(E_out[i])
                    pts[i]['N'] = float(N_out[i])
        if n_physics_violations_total > 0:
            print(f"[transform] 物理约束校验: 共修正 {n_physics_violations_total} 处")

    # 更新 all_records
    all_records = []
    for pts in tracks.values():
        all_records.extend(pts)

    stats = {
        'total_points': len(all_records),
        'tracks': len(tracks),
        'skipped': n_skipped,
    }

    return {
        'trajectories': all_records,
        'tracks': tracks,
        'stats': stats,
    }


# =====================================================================
#  7. 速度曲线绘制
# =====================================================================

def plot_speed_curves(tracks, n_sample=4, output_path=None, fps=30,
                      ortho_path=None, geo_transform=None, ortho_preloaded=None):
    """
    抽取 n_sample 条最长轨迹, 左列绘制正射图轨迹, 右列绘制速度-时间曲线.

    Parameters
    ----------
    tracks        : dict  {track_id: [pts]}
    n_sample      : int   抽样轨迹数 (默认 4)
    output_path   : str or Path or None  图片保存路径
    fps           : float
    ortho_path    : str or Path or None  正射图 GeoTIFF 路径
    geo_transform : rasterio.Affine or None  正射图仿射变换
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from rasterio.windows import Window

    # 按轨迹长度排序, 取最长的 n_sample 条
    sorted_tracks = sorted(tracks.items(), key=lambda x: len(x[1]),
                           reverse=True)
    sampled = sorted_tracks[:n_sample]

    fig, axes = plt.subplots(n_sample, 2, figsize=(20, 5 * n_sample),
                             gridspec_kw={'width_ratios': [1, 1.2]})
    if n_sample == 1:
        axes = axes.reshape(1, 2)
    fig.suptitle('Trajectory on Orthomosaic + Speed vs Time', fontsize=14)

    for i, (track_id, pts) in enumerate(sampled):
        ax_traj = axes[i, 0]
        ax_speed = axes[i, 1]

        Es = np.array([p['E'] for p in pts])
        Ns = np.array([p['N'] for p in pts])

        # ---- 左列: 正射图上的轨迹 ----
        if ortho_path is not None and geo_transform is not None:
            a, b, c_ = geo_transform.a, geo_transform.b, geo_transform.c
            d_, e, f = geo_transform.d, geo_transform.e, geo_transform.f

            # UTM → ortho pixel coords
            us = (Es - c_) / a
            vs = (Ns - f) / e

            margin_px = 150
            u_min = max(0, int(us.min()) - margin_px)
            u_max = int(us.max()) + margin_px
            v_min = max(0, int(vs.min()) - margin_px)
            v_max = int(vs.max()) + margin_px

            # 使用预加载数据或回退到 rasterio 窗口读取
            if ortho_preloaded is not None:
                img_h = ortho_preloaded['height']
                img_w = ortho_preloaded['width']
                u_max = min(img_w, u_max)
                v_max = min(img_h, v_max)
                win_w = u_max - u_min
                win_h = v_max - v_min

                if win_w > 0 and win_h > 0:
                    full_img = ortho_preloaded['img']
                    crop = full_img[v_min:v_max, u_min:u_max].copy()
                    if crop.shape[2] == 1:
                        crop = np.repeat(crop, 3, axis=2)
                    elif crop.shape[2] > 3:
                        crop = crop[:, :, :3]
                    # 归一化显示
                    valid = crop[crop > 0]
                    if len(valid) > 0:
                        max_val = np.percentile(valid, 98)
                        crop = np.clip(
                            crop.astype(np.float32) / max(max_val, 1), 0, 1
                        )
                    ax_traj.imshow(crop)
                else:
                    ax_traj.text(0.5, 0.5, 'Window out of bounds',
                                ha='center', transform=ax_traj.transAxes)
            else:
                from rasterio.windows import Window
                with rasterio.open(str(ortho_path)) as ds:
                    img_h, img_w = ds.height, ds.width
                    u_max = min(img_w, u_max)
                    v_max = min(img_h, v_max)
                    win_w = u_max - u_min
                    win_h = v_max - v_min

                    if win_w > 0 and win_h > 0:
                        window = Window(u_min, v_min, win_w, win_h)
                        n_bands = ds.count
                        bands = list(range(1, min(n_bands, 3) + 1))
                        crop = ds.read(bands, window=window)
                        if crop.shape[0] == 1:
                            crop = np.repeat(crop, 3, axis=0)
                        elif crop.shape[0] == 4:
                            crop = crop[:3]
                        crop = np.transpose(crop, (1, 2, 0))  # (H, W, C)

                        # 归一化显示
                        valid = crop[crop > 0]
                        if len(valid) > 0:
                            max_val = np.percentile(valid, 98)
                            crop = np.clip(
                                crop.astype(np.float32) / max(max_val, 1), 0, 1
                            )

                        ax_traj.imshow(crop)
                    else:
                        ax_traj.text(0.5, 0.5, 'Window out of bounds',
                                    ha='center', transform=ax_traj.transAxes)

            # 绘制轨迹 (转换到 crop 局部坐标)
            local_us = us - u_min
            local_vs = vs - v_min
            # 按时间渐变色
            n_pts = len(local_us)
            colors = plt.cm.plasma(np.linspace(0.1, 0.9, n_pts))
            for j in range(n_pts - 1):
                ax_traj.plot(
                    [local_us[j], local_us[j + 1]],
                    [local_vs[j], local_vs[j + 1]],
                    color=colors[j], linewidth=1.5, alpha=0.9,
                )
            # 起点/终点
            ax_traj.plot(local_us[0], local_vs[0], 'go',
                        markersize=8, label='start', zorder=5)
            ax_traj.plot(local_us[-1], local_vs[-1], 'rs',
                        markersize=8, label='end', zorder=5)
            ax_traj.legend(fontsize=7, loc='upper right')
        else:
            ax_traj.text(0.5, 0.5, 'No orthomosaic',
                         ha='center', transform=ax_traj.transAxes)

        ax_traj.set_title(f'Track {track_id} ({len(pts)} frames)', fontsize=10)
        ax_traj.set_xlabel('Easting (px)')
        ax_traj.set_ylabel('Northing (px)')

        # ---- 右列: 速度-时间曲线 ----
        t0 = pts[0]['frame_idx']
        times = [(p['frame_idx'] - t0) / fps for p in pts]
        speeds = [p['speed_kmh'] for p in pts]

        ax_speed.plot(times, speeds, linewidth=0.5, alpha=0.8)
        ax_speed.set_xlabel('Time (s)')
        ax_speed.set_ylabel('Speed (km/h)')
        ax_speed.grid(True, alpha=0.3)

        valid_speeds = speeds[1:]
        if valid_speeds:
            mean_spd = np.mean(valid_speeds)
            max_spd = np.max(valid_speeds)
            ax_speed.axhline(mean_spd, color='r', linestyle='--', alpha=0.5,
                             linewidth=0.8, label=f'mean={mean_spd:.1f} km/h')
            ax_speed.legend(fontsize=8)
            ax_speed.set_title(
                f'Speed: mean={mean_spd:.1f}, max={max_spd:.1f} km/h',
                fontsize=10,
            )
            print(f"[plot] Track {track_id}: {len(pts)} frames, "
                  f"mean={mean_spd:.1f} km/h, max={max_spd:.1f} km/h")

    plt.tight_layout()

    if output_path is None:
        output_path = 'phase4_speed_curves.png'
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=150)
    plt.close()
    print(f"[plot] 速度曲线已保存: {output_path}")


# =====================================================================
#  __main__: 命令行入口
# =====================================================================

if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(
        description="Phase 4: 像素→UTM 坐标变换 + 速度曲线绘制",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python phase4_transform.py --video-name DJI_0980
  python phase4_transform.py --video-name DJI_0980 --n-sample 8

前置条件:
  1. phase3_detect_track.py 产出: phase3_trajectories.npy
  2. phase2_stabilize.py 产出: frame_transforms.npy (H_frame_to_ortho)
  3. 正射图 GeoTIFF: orthomosaic_utm.tif
        """,
    )
    parser.add_argument(
        '--video-name', type=str, default=None,
        help='视频名称（用于推导路径），省略则自动扫描 outputs/vedio 下含 phase3_trajectories.npy 的目录'
    )
    parser.add_argument(
        '--trajectories', type=str, default=None,
        help='phase3 轨迹文件路径 (.npy)'
    )
    parser.add_argument(
        '--transforms', type=str, default=None,
        help='frame_transforms.npy 路径 (自动检测 _corrected)'
    )
    parser.add_argument(
        '--ortho', type=str, default=None,
        help='正射图 GeoTIFF 路径'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='UTM 轨迹输出路径 (.npy)'
    )
    parser.add_argument(
        '--plot', type=str, default=None,
        help='速度曲线图片输出路径 (.png)'
    )
    parser.add_argument(
        '--n-sample', type=int, default=4,
        help='抽样轨迹数量 (默认 4)'
    )
    parser.add_argument(
        '--fps', type=float, default=30,
        help='视频帧率 (默认 30)'
    )
    parser.add_argument(
        '--median-window', type=int, default=5,
        help='中值滤波窗口大小 (奇数, 默认 5, 0=禁用)'
    )
    parser.add_argument(
        '--max-speed-kmh', type=float, default=120.0,
        help='最大合理速度 km/h (超过将被插值替换, 默认 120)'
    )
    args = parser.parse_args()

    # ---- 从 YAML 读取配置 ----
    yaml_path = Path(__file__).resolve().parents[2] / 'configs' / 'video_pipeline.yaml'
    data_cfg = {}
    phase4_cfg = {}
    if yaml_path.exists():
        with open(str(yaml_path), 'r', encoding='utf-8') as f:
            cfg_yaml = yaml.safe_load(f)
        data_cfg = cfg_yaml.get('data', {})
        phase4_cfg = cfg_yaml.get('phase4', {})
        print(f"[main] 从 {yaml_path} 读取配置")

    # ---- 确定要处理的视频列表 ----
    video_name = args.video_name
    base_dir = Path(data_cfg.get('output_dir', 'outputs/vedio'))

    if video_name:
        video_names = [video_name]
    elif args.trajectories and args.transforms:
        video_names = [None]
    else:
        if not base_dir.exists():
            print(f"[main] 错误: 输出目录不存在: {base_dir}")
            exit(1)
        video_names = sorted([
            d.name for d in base_dir.iterdir()
            if d.is_dir() and (d / 'phase3_trajectories.npy').exists()
        ])
        if not video_names:
            print(f"[main] 错误: 在 {base_dir} 下未找到含 phase3_trajectories.npy 的视频目录")
            exit(1)
        print(f"[main] 批量模式: 找到 {len(video_names)} 个视频: {video_names}")

    # ---- 加载正射图 GeoTIFF → geo_transform (全局, 所有视频复用) ----
    if args.ortho is not None:
        ortho_path = Path(args.ortho)
    else:
        ortho_path = Path(data_cfg.get('ortho_path', 'data/orthomosaic_utm.tif'))

    if not ortho_path.exists():
        print(f"[main] 错误: 正射图不存在: {ortho_path}")
        exit(1)

    try:
        import rasterio
    except ImportError:
        print("[main] 错误: rasterio 未安装, 无法读取 GeoTIFF")
        print("[main] 安装: pip install rasterio")
        exit(1)

    # 预加载正射图 GeoTIFF 到内存
    ortho_preloaded = preload_geotiff(ortho_path)
    geo_transform = ortho_preloaded['transform']
    crs = ortho_preloaded['crs']
    print(f"[main] 正射图: {ortho_preloaded['width']}x{ortho_preloaded['height']}, CRS={crs}")
    print(f"[main] geo_transform: {geo_transform}")

    # ---- 逐个处理视频 ----
    results = {}
    for idx, vname in enumerate(video_names, 1):
        if vname is not None:
            print(f"\n{'=' * 60}")
            print(f"[batch] ({idx}/{len(video_names)}) 处理: {vname}")
            print(f"{'=' * 60}")

        # trajectories
        if args.trajectories is not None:
            traj_path = Path(args.trajectories)
        else:
            traj_path = base_dir / vname / 'phase3_trajectories.npy'

        # transforms: 自动检测 corrected 版本
        if args.transforms is not None:
            transforms_path = Path(args.transforms)
        else:
            transforms_path = base_dir / vname / 'frame_transforms.npy'

        transforms_corrected = transforms_path.with_name(
            transforms_path.stem + '_corrected.npy'
        )
        if transforms_corrected.exists():
            print(f"[main] 使用 NCC 修正后的 transforms: {transforms_corrected}")
            transforms_path = transforms_corrected

        # output
        if args.output is not None:
            output_path = Path(args.output)
        else:
            output_path = base_dir / vname / 'phase4_trajectories_utm.npy'

        # plot
        plot_path = args.plot or str(base_dir / vname / 'phase4_speed_curves.png')

        print(f"[main] 视频名称:    {vname}")
        print(f"[main] 轨迹文件:    {traj_path}")
        print(f"[main] transforms:  {transforms_path}")
        print(f"[main] 正射图:      {ortho_path}")
        print(f"[main] UTM 输出:    {output_path}")
        print(f"[main] 速度曲线:    {plot_path}")
        print(f"[main] 中值滤波:    window={args.median_window}, "
              f"max_speed={args.max_speed_kmh} km/h")

        # ---- 加载轨迹 ----
        if not traj_path.exists():
            print(f"[main] 错误: 轨迹文件不存在: {traj_path}")
            results[vname or 'manual'] = False
            continue
        trajectories = np.load(str(traj_path), allow_pickle=True).tolist()
        print(f"[main] 轨迹加载完成: {len(trajectories)} 条记录")

        # ---- 加载 frame_transforms ----
        if not transforms_path.exists():
            print(f"[main] 错误: transforms 不存在: {transforms_path}")
            results[vname or 'manual'] = False
            continue
        transforms = np.load(str(transforms_path))
        print(f"[main] transforms: shape={transforms.shape}")

        # ---- UTM 变换 ----
        rts_config = phase4_cfg.get('rts', {}) if phase4_cfg else {}
        # 合并 outlier / physics 子配置 (convert_trajectories_to_utm 内部读取)
        outlier_cfg = phase4_cfg.get('outlier', {}) if phase4_cfg else {}
        physics_cfg = phase4_cfg.get('physics', {}) if phase4_cfg else {}
        sg_cfg = phase4_cfg.get('sg', {}) if phase4_cfg else {}

        # 构建完整 rts_config (作为所有平滑阶段的配置传递)
        full_config = dict(rts_config)
        full_config['outlier'] = outlier_cfg
        full_config['physics'] = physics_cfg
        full_config['sg'] = sg_cfg

        result = convert_trajectories_to_utm(
            trajectories, transforms, geo_transform, fps=args.fps,
            median_window=args.median_window, max_speed_kmh=args.max_speed_kmh,
            rts_config=full_config,
        )

        # ---- 保存 UTM 轨迹 ----
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(output_path), result['trajectories'])
        print(f"[main] UTM 轨迹已保存: {output_path} ({len(result['trajectories'])} 条)")

        # ---- 绘制速度曲线 ----
        plot_speed_curves(
            result['tracks'],
            n_sample=args.n_sample,
            output_path=plot_path,
            fps=args.fps,
            ortho_path=ortho_path,
            geo_transform=geo_transform,
            ortho_preloaded=ortho_preloaded,
        )

        # ---- 打印汇总 ----
        print(f"\n[main] ===== Phase 4 完成 ({vname}) =====")
        print(f"  总轨迹点: {result['stats']['total_points']}")
        print(f"  轨迹条数: {result['stats']['tracks']}")

        # 各轨迹统计
        track_summaries = []
        for track_id, pts in result['tracks'].items():
            speeds = [p['speed_kmh'] for p in pts[1:]]  # 跳过首帧
            if speeds:
                track_summaries.append({
                    'id': track_id,
                    'n_frames': len(pts),
                    'mean_kmh': np.mean(speeds),
                    'max_kmh': np.max(speeds),
                })
        track_summaries.sort(key=lambda x: x['n_frames'], reverse=True)

        print(f"\n  Top 10 最长轨迹:")
        print(f"  {'ID':>6s}  {'帧数':>6s}  {'均值km/h':>9s}  {'最大km/h':>9s}")
        for ts in track_summaries[:10]:
            print(f"  {ts['id']:>6d}  {ts['n_frames']:>6d}  "
                  f"{ts['mean_kmh']:>9.1f}  {ts['max_kmh']:>9.1f}")

        results[vname or 'manual'] = True

    # ---- 批量汇总 ----
    n_ok = sum(1 for v in results.values() if v)
    n_fail = len(results) - n_ok
    print(f"\n{'=' * 60}")
    print(f"[batch] 全部完成: {n_ok}/{len(results)} 成功"
          + (f", {n_fail} 失败" if n_fail else ""))
    print(f"{'=' * 60}")

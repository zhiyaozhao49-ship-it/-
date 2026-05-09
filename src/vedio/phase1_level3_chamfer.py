# -*- coding: utf-8 -*-
"""
Phase 1 Level 3: 标线几何 + Lanelet2 精细化 (Chamfer Distance 优化)

本模块实现第三级配准:
  1. 从视频参考帧中检测车道标线 (阈值法 + 形态学)
  2. 对标线骨架计算距离变换图
  3. 从 Lanelet2 地图提取线段几何
  4. 用 Chamfer Distance 最小化优化 Homography, 使投影地图线段
     与检测到的标线几何对齐

核心思想: 不需要点对点对应, 而是让所有投影地图线段与所有检测标线
之间的距离最小化——这就是 Chamfer Distance 的物理含义。

H_init 应使用 H_ref_to_ortho_full (Level 2 Step 6 映射回原始正射图
坐标系后的变换), 而非 H_medium (裁剪+降采样区块坐标系)。
"""

import argparse
import numpy as np
import cv2
from pathlib import Path

from preload_utils import preload_frames_raw, decode_frame


# ---------------------------------------------------------------------------
# 1. 标线检测
# ---------------------------------------------------------------------------

def detect_lane_markings(frame_gray, method='threshold', config=None):
    """
    从灰度视频帧中检测车道标线

    Parameters
    ----------
    frame_gray : ndarray
        灰度图像 (uint8, 单通道)
    method : str
        检测方法, 目前仅支持 ``'threshold'``
    config : dict or None
        可选参数覆盖, 支持以下键:

        - ``blur_ksize``: 高斯模糊核大小, 默认 5
        - ``tophat_ksize``: Top-hat 核大小, 默认 (15, 15)
        - ``adaptive_block``: 自适应阈值 blockSize, 默认 51
        - ``adaptive_c``: 自适应阈值 C, 默认 -10
        - ``open_ksize``: 开运算核大小, 默认 (3, 3)
        - ``close_ksize``: 闭运算核大小, 默认 (5, 5)
        - ``area_min``: 最小连通域面积, 默认 50
        - ``area_max``: 最大连通域面积, 默认 50000
        - ``hough_threshold``: HoughLinesP 累加器阈值, 默认 30
        - ``hough_min_len``: 最短线段长度, 默认 20
        - ``hough_max_gap``: 最大断裂间隙, 默认 10

    Returns
    -------
    dict
        ``mask``: 二值掩膜 (uint8, 0/255)
        ``skeleton``: 骨架二值图 (uint8, 0/255)
        ``lines``: 线段列表 ``[(x1, y1, x2, y2), ...]``
    """

    if config is None:
        config = {}

    blur_ksize = config.get('blur_ksize', 5)
    tophat_ksize = config.get('tophat_ksize', (15, 15))
    adaptive_block = config.get('adaptive_block', 51)
    adaptive_c = config.get('adaptive_c', -10)
    open_ksize = config.get('open_ksize', (3, 3))
    close_ksize = config.get('close_ksize', (5, 5))
    area_min = config.get('area_min', 50)
    area_max = config.get('area_max', 50000)
    hough_threshold = config.get('hough_threshold', 30)
    hough_min_len = config.get('hough_min_len', 20)
    hough_max_gap = config.get('hough_max_gap', 10)

    print("[level3] 标线检测开始, 方法=%s, 图像尺寸=%s" % (method, frame_gray.shape[:2]))

    if method != 'threshold':
        print("[level3] 警告: 目前仅支持 threshold 方法, 忽略 method=%s" % method)

    # ---- 高斯模糊 ----
    blurred = cv2.GaussianBlur(frame_gray, (blur_ksize, blur_ksize), 0)

    # ---- Top-hat 白帽变换: 提取亮于背景的小区域 (标线) ----
    tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, tophat_ksize)
    tophat = cv2.morphologyEx(blurred, cv2.MORPH_TOPHAT, tophat_kernel)

    # ---- 自适应阈值二值化 ----
    binary = cv2.adaptiveThreshold(
        tophat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, adaptive_block, adaptive_c
    )

    # ---- 形态学开运算: 去除孤立噪点 ----
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, open_ksize)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)

    # ---- 形态学闭运算: 连接断裂标线 ----
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, close_ksize)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)

    # ---- 面积滤波 ----
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    mask = np.zeros_like(binary)
    kept = 0
    for i in range(1, num_labels):  # 跳过背景 (label=0)
        area = stats[i, cv2.CC_STAT_AREA]
        if area_min <= area <= area_max:
            mask[labels == i] = 255
            kept += 1
    print("[level3] 面积滤波: %d → %d 个连通域 (area_min=%d, area_max=%d)"
          % (num_labels - 1, kept, area_min, area_max))

    # ---- 骨架化 ----
    skeleton = _skeletonize(mask)

    # ---- HoughLinesP 拟合线段 ----
    raw_lines = cv2.HoughLinesP(
        skeleton,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_threshold,
        minLineLength=hough_min_len,
        maxLineGap=hough_max_gap
    )
    lines = []
    if raw_lines is not None:
        for l in raw_lines:
            x1, y1, x2, y2 = l[0]
            lines.append((x1, y1, x2, y2))

    print("[level3] 标线检测完成: mask非零像素=%d, 骨架非零像素=%d, 线段数=%d"
          % (cv2.countNonZero(mask), cv2.countNonZero(skeleton), len(lines)))

    return {
        'mask': mask,
        'skeleton': skeleton,
        'lines': lines,
    }


def _skeletonize(binary_mask):
    """
    对二值掩膜做骨架化 (1 像素宽中心线)

    优先使用 cv2.ximgproc.thinning; 如不可用则回退到手工
    morphological thinning 迭代实现。

    Parameters
    ----------
    binary_mask : ndarray
        二值图像 (0/255, uint8)

    Returns
    -------
    ndarray
        骨架二值图 (0/255, uint8)
    """

    try:
        import cv2.ximgproc as ximgproc
        skeleton = ximgproc.thinning(binary_mask, thinningType=ximgproc.THINNING_ZHANGSUEN)
        return skeleton
    except (ImportError, AttributeError):
        print("[level3] cv2.ximgproc 不可用, 使用手工 morphological thinning")

    # ---- 手工 Zhang-Suen 形态学细化 ----
    skel = np.zeros(binary_mask.shape, dtype=np.uint8)
    img = binary_mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    while True:
        eroded = cv2.erode(img, kernel)
        opened = cv2.dilate(eroded, kernel)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded.copy()
        if cv2.countNonZero(img) == 0:
            break

    return skel


# ---------------------------------------------------------------------------
# 2. 距离变换
# ---------------------------------------------------------------------------

def compute_distance_map(skeleton):
    """
    对骨架二值图计算距离变换

    背景 (非骨架) 像素的值 = 该像素到最近骨架像素的欧氏距离;
    骨架像素本身值为 0。

    Parameters
    ----------
    skeleton : ndarray
        骨架二值图 (0/255, uint8)

    Returns
    -------
    ndarray
        float32 距离图, 与输入同尺寸
    """

    inverted = cv2.bitwise_not(skeleton)
    dist_map = cv2.distanceTransform(inverted, cv2.DIST_L2, 5)
    print("[level3] 距离变换完成: max=%.2f, mean=%.2f" % (dist_map.max(), dist_map.mean()))
    return dist_map


# ---------------------------------------------------------------------------
# 3. Lanelet2 地图加载
# ---------------------------------------------------------------------------

def extract_lanelet2_lines(map_path, origin_lat=None, origin_lon=None):
    """
    从 Lanelet2 地图文件提取所有 linestring 线段

    优先尝试 lanelet2 Python API; 若不可用则回退到 xml.etree
    手工解析 OSM XML 格式。

    Parameters
    ----------
    map_path : str or Path
        Lanelet2 地图文件路径 (.osm)
    origin_lat : float or None
        参考原点纬度 (WGS84), 当使用 lanelet2 API 时需要
    origin_lon : float or None
        参考原点经度 (WGS84), 当使用 lanelet2 API 时需要

    Returns
    -------
    list of tuple
        线段列表 ``[(x1, y1, x2, y2), ...]``, UTM 坐标系 (米)
    """

    map_path = Path(map_path)
    if not map_path.exists():
        raise FileNotFoundError("[level3] Lanelet2 地图文件不存在: %s" % map_path)

    print("[level3] 加载 Lanelet2 地图: %s" % map_path)

    # ---- 尝试 lanelet2 API ----
    try:
        import lanelet2
        from lanelet2.io import Origin, load

        if origin_lat is None or origin_lon is None:
            print("[level3] 警告: 使用 lanelet2 API 需要提供 origin_lat/lon, "
                  "尝试 (0, 0)")
            origin = Origin(0.0, 0.0)
        else:
            origin = Origin(origin_lat, origin_lon)

        map_data = load(str(map_path), origin)
        lines = []
        for ls in map_data.lineStringLayer:
            points = [(p.x, p.y) for p in ls]
            for i in range(len(points) - 1):
                lines.append((
                    points[i][0], points[i][1],
                    points[i + 1][0], points[i + 1][1]
                ))

        print("[level3] lanelet2 API 加载完成: %d 条线段" % len(lines))
        return lines

    except ImportError:
        print("[level3] lanelet2 库不可用, 回退到 OSM XML 手工解析")

    # ---- 回退: xml.etree 手工解析 ----
    return _parse_osm_xml(map_path)


def _parse_osm_xml(map_path):
    """
    手工解析 OSM XML 格式的 Lanelet2 地图, 提取所有 linestring 线段

    Parameters
    ----------
    map_path : Path
        .osm 文件路径

    Returns
    -------
    list of tuple
        线段列表 ``[(x1, y1, x2, y2), ...]``
    """

    import xml.etree.ElementTree as ET

    tree = ET.parse(str(map_path))
    root = tree.getroot()

    # 收集所有 <node> 的 id → (x, y)
    nodes = {}
    for node_elem in root.findall('node'):
        nid = int(node_elem.get('id'))
        # Lanelet2 OSM 中节点坐标存在多种可能字段名
        lat = node_elem.get('lat')
        lon = node_elem.get('lon')
        x = node_elem.get('x')
        y = node_elem.get('y')

        # 尝试从 <nd> 标签的 local_x / local_y (Lanelet2 自定义)
        for tag in node_elem.findall('tag'):
            k = tag.get('k', '')
            if k == 'local_x':
                x = float(tag.get('v'))
            elif k == 'local_y':
                y = float(tag.get('v'))

        if x is not None and y is not None:
            nodes[nid] = (float(x), float(y))
        elif lat is not None and lon is not None:
            # 经纬度坐标——直接存储, 后续需要做投影转换
            # 但此处无法自动确定 EPSG, 暂存经纬度
            nodes[nid] = (float(lon), float(lat))
        else:
            # 无法获取坐标, 跳过
            pass

    # 收集所有 <way> → linestring
    lines = []
    for way_elem in root.findall('way'):
        nd_refs = [int(nd.get('ref')) for nd in way_elem.findall('nd')]
        for i in range(len(nd_refs) - 1):
            id_a = nd_refs[i]
            id_b = nd_refs[i + 1]
            if id_a in nodes and id_b in nodes:
                xa, ya = nodes[id_a]
                xb, yb = nodes[id_b]
                lines.append((xa, ya, xb, yb))

    print("[level3] OSM XML 解析完成: %d 个节点, %d 条线段" % (len(nodes), len(lines)))
    return lines


# ---------------------------------------------------------------------------
# 4. 坐标转换工具
# ---------------------------------------------------------------------------

def utm_to_ortho_pixel(utm_x, utm_y, ortho_transform):
    """
    将 UTM 坐标转换为正射图像素坐标

    使用仿射变换参数 (通常来自 rasterio 或 GDAL):

    .. code-block:: python

        utm_x = transform.c + px * transform.a + py * transform.b
        utm_y = transform.f + px * transform.d + py * transform.e

    对无旋转的正射图 (transform.b == transform.d == 0) 简化为:

    .. code-block:: python

        px = (utm_x - transform.c) / transform.a
        py = (utm_y - transform.f) / transform.e

    Parameters
    ----------
    utm_x : float
        UTM 东坐标 (米)
    utm_y : float
        UTM 北坐标 (米)
    ortho_transform : Affine or tuple
        仿射变换参数, 支持 rasterio.Affine 对象或 6 元素元组
        ``(a, b, c, d, e, f)``

    Returns
    -------
    tuple
        ``(px, py)`` 正射图像素坐标 (浮点)
    """

    # 统一为 6 参数
    try:
        # rasterio Affine 对象
        a = ortho_transform.a
        b = ortho_transform.b
        c = ortho_transform.c
        d = ortho_transform.d
        e = ortho_transform.e
        f = ortho_transform.f
    except AttributeError:
        # (a, b, c, d, e, f) 元组
        a, b, c, d, e, f = ortho_transform[:6]

    # 解二元一次方程:
    #   utm_x = c + px * a + py * b
    #   utm_y = f + px * d + py * e
    det = a * e - b * d
    if abs(det) < 1e-12:
        raise ValueError("[level3] ortho_transform 仿射参数奇异 (a*e - b*d ≈ 0)")

    dx = utm_x - c
    dy = utm_y - f
    px = (dx * e - dy * b) / det
    py = (dx * (-d) + dy * a) / det

    return (px, py)


def sample_points_on_segment(p1, p2, spacing=2.0):
    """
    沿线段均匀采样点

    Parameters
    ----------
    p1 : tuple or ndarray
        端点 1 ``(x, y)``
    p2 : tuple or ndarray
        端点 2 ``(x, y)``
    spacing : float
        采样间距 (像素), 默认 2.0

    Returns
    -------
    ndarray
        采样点数组, shape ``(N, 2)``; 若线段长度 < spacing 则返回 1 个点
    """

    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    vec = p2 - p1
    seg_len = np.linalg.norm(vec)

    if seg_len < 1e-8:
        return p1.reshape(1, 2)

    n_pts = max(2, int(np.ceil(seg_len / spacing)) + 1)
    ts = np.linspace(0.0, 1.0, n_pts)
    points = p1[np.newaxis, :] + ts[:, np.newaxis] * vec[np.newaxis, :]

    return points


# ---------------------------------------------------------------------------
# 5. Chamfer Distance 残差与优化
# ---------------------------------------------------------------------------

def _params_to_matrix(h_params):
    """
    将 8 个优化参数组装为 3x3 Homography 矩阵

    Parameters
    ----------
    h_params : ndarray
        shape ``(8,)`` — [h11, h12, h13, h21, h22, h23, h31, h32]

    Returns
    -------
    ndarray
        3x3 Homography 矩阵, 最后一行为 [h31, h32, 1]
    """

    H = np.array([
        [h_params[0], h_params[1], h_params[2]],
        [h_params[3], h_params[4], h_params[5]],
        [h_params[6], h_params[7], 1.0]
    ], dtype=np.float64)
    return H


def _matrix_to_params(H):
    """
    从 3x3 Homography 矩阵提取 8 个自由参数

    Parameters
    ----------
    H : ndarray
        3x3 Homography 矩阵 (H[2,2] 假设为 1)

    Returns
    -------
    ndarray
        shape ``(8,)`` — [h11, h12, h13, h21, h22, h23, h31, h32]
    """

    # 归一化使 H[2,2] = 1
    H_norm = H / H[2, 2]
    return np.array([
        H_norm[0, 0], H_norm[0, 1], H_norm[0, 2],
        H_norm[1, 0], H_norm[1, 1], H_norm[1, 2],
        H_norm[2, 0], H_norm[2, 1]
    ], dtype=np.float64)


def _huber(r, delta=5.0):
    """
    Huber 损失函数 (向量化的标量形式)

    对于 |r| <= delta: loss = 0.5 * r^2
    对于 |r| >  delta: loss = delta * (|r| - 0.5 * delta)

    Parameters
    ----------
    r : ndarray
        残差数组
    delta : float
        Huber 阈值, 默认 5.0 像素

    Returns
    -------
    ndarray
        Huber 损失值数组 (与 r 同 shape)
    """

    abs_r = np.abs(r)
    quadratic = np.minimum(abs_r, delta)
    linear = abs_r - quadratic
    return 0.5 * quadratic ** 2 + delta * linear


def chamfer_residuals(h_params, map_lines_ortho, dist_map, image_size):
    """
    计算 Chamfer Distance 优化所需的残差数组

    优化目标: 将 Lanelet2 线段 (正射图像素坐标) 通过 H_inv 映射到视频帧,
    在距离变换图上查询每个采样点的距离值, 应用 Huber 损失后返回残差。

    Parameters
    ----------
    h_params : ndarray
        8 个 Homography 自由参数
    map_lines_ortho : list of tuple
        正射图像素坐标系下的线段 ``[(x1,y1,x2,y2), ...]``
    dist_map : ndarray
        视频帧标线骨架的距离变换图 (float)
    image_size : tuple
        ``(width, height)`` 视频帧尺寸, 用于边界检查

    Returns
    -------
    ndarray
        残差数组, shape ``(N_points,)``, 可直接用于
        ``scipy.optimize.least_squares``
    """

    H = _params_to_matrix(h_params)

    # 检查矩阵是否可逆
    det = np.linalg.det(H)
    if abs(det) < 1e-12:
        return np.full(1, 1e6)

    try:
        H_inv = np.linalg.inv(H)  # 正射图像素 → 视频帧像素
    except np.linalg.LinAlgError:
        return np.full(1, 1e6)

    img_w, img_h = image_size
    residuals = []

    for seg in map_lines_ortho:
        ox1, oy1, ox2, oy2 = seg

        # 正射图像素 → 齐次坐标
        p_ortho_1 = np.array([ox1, oy1, 1.0])
        p_ortho_2 = np.array([ox2, oy2, 1.0])

        # 正射图 → 视频帧
        v1 = H_inv @ p_ortho_1
        v2 = H_inv @ p_ortho_2
        v1 = v1[:2] / v1[2]
        v2 = v2[:2] / v2[2]

        # 在线段上均匀采样
        sampled = sample_points_on_segment(v1, v2, spacing=2.0)

        # 在距离变换图上查值
        for pt in sampled:
            ix = int(round(pt[0]))
            iy = int(round(pt[1]))

            # 边界检查
            if 0 <= ix < img_w and 0 <= iy < img_h:
                d = dist_map[iy, ix]
                residuals.append(d)
            else:
                # 超出图像范围的点给予惩罚
                residuals.append(20.0)

    if len(residuals) == 0:
        return np.full(1, 1e6)

    r = np.array(residuals, dtype=np.float64)

    # 应用 Huber 损失 (delta=5.0): 对车辆遮挡造成的远距离点做鲁棒处理
    huber_vals = _huber(r, delta=5.0)
    # 将 Huber 损失转换为等效残差 (因为 least_squares 最小化 sum(r^2))
    # huber(v) ≈ 0.5 * r_eff^2  =>  r_eff = sqrt(2 * huber(v))
    r_eff = np.sqrt(2.0 * huber_vals)

    return r_eff


def optimize_homography_chamfer(H_init, map_lines_ortho, dist_map, image_size, config=None):
    """
    通过 Chamfer Distance 最小化优化 Homography

    使用 scipy.optimize.least_squares (Levenberg-Marquardt) 迭代求解
    8 个 Homography 自由参数, 使投影地图线段与检测标线对齐。

    Parameters
    ----------
    H_init : ndarray
        初始 3x3 Homography 矩阵 (H_ref_to_ortho_full)
    map_lines_ortho : list of tuple
        正射图像素坐标系下的 Lanelet2 线段
    dist_map : ndarray
        视频帧标线骨架的距离变换图
    image_size : tuple
        ``(width, height)`` 视频帧尺寸
    config : dict or None
        优化参数覆盖, 支持以下键:

        - ``method``: 优化方法, 默认 ``'lm'``
        - ``max_nfev``: 最大函数评估次数, 默认 200
        - ``ftol``: 代价函数容差, 默认 1e-8
        - ``xtol``: 参数容差, 默认 1e-8
        - ``huber_delta``: Huber 阈值, 默认 5.0

    Returns
    -------
    dict
        ``H_fine``: 优化后的 3x3 Homography
        ``initial_cost``: 初始代价 (残差平方和)
        ``final_cost``: 最终代价
        ``nfev``: 函数评估次数
        ``success``: 是否成功
    """

    from scipy.optimize import least_squares

    if config is None:
        config = {}

    method = config.get('method', 'lm')
    max_nfev = config.get('max_nfev', 200)
    ftol = config.get('ftol', 1e-8)
    xtol = config.get('xtol', 1e-8)

    h0 = _matrix_to_params(H_init)

    # 计算初始代价
    r0 = chamfer_residuals(h0, map_lines_ortho, dist_map, image_size)
    initial_cost = float(np.sum(r0 ** 2))
    print("[level3] Chamfer 优化开始: 初始代价=%.4f, 地图线段=%d, 方法=%s"
          % (initial_cost, len(map_lines_ortho), method))

    # 运行优化
    result = least_squares(
        chamfer_residuals,
        h0,
        args=(map_lines_ortho, dist_map, image_size),
        method=method,
        max_nfev=max_nfev,
        ftol=ftol,
        xtol=xtol,
    )

    H_fine = _params_to_matrix(result.x)
    final_cost = float(result.cost)  # least_squares .cost = 0.5 * sum(r^2)
    # 为了与 initial_cost 对齐 (我们用的是 sum(r^2)), 乘以 2
    final_cost_sum_sq = 2.0 * final_cost

    success = result.success
    nfev = result.nfev

    print("[level3] Chamfer 优化完成: 成功=%s, 最终代价=%.4f, nfev=%d"
          % (success, final_cost_sum_sq, nfev))

    return {
        'H_fine': H_fine,
        'initial_cost': initial_cost,
        'final_cost': final_cost_sum_sq,
        'nfev': nfev,
        'success': success,
    }


# ---------------------------------------------------------------------------
# 6. 完整 Level 3 管线
# ---------------------------------------------------------------------------

def run_level3(H_ref_to_ortho_full, ref_frame_path, lanelet2_path, ortho_transform,
               config=None, ref_frame_preloaded=None):
    """
    Level 3 完整管线

    流程:
      1. 加载参考帧 → 检测车道标线 → 骨架化 → 距离变换
      2. 加载 Lanelet2 线段 → UTM 转正射图像素坐标
      3. 以 H_ref_to_ortho_full 为初始值, Chamfer Distance 优化 Homography
      4. 输出精化后的 H_fine 与优化统计

    Parameters
    ----------
    H_ref_to_ortho_full : ndarray
        Level 2 输出的 3x3 Homography (映射到原始正射图坐标系)
    ref_frame_path : str or Path
        去畸变后的参考帧图像路径
    lanelet2_path : str or Path
        Lanelet2 地图文件路径 (.osm)
    ortho_transform : Affine or tuple
        正射图仿射变换参数 (rasterio.Affine 或 6 元素元组)
    config : dict or None
        合并的检测和优化参数, 支持以下附加键:
    ref_frame_preloaded : ndarray or None
        预加载的参考帧 BGR 图像。如果提供，直接使用，不再读取文件。

    Returns
    -------
    dict
        ``H_fine``: 优化后的 3x3 Homography
        ``stats``: dict
    """

    ref_frame_path = Path(ref_frame_path)
    lanelet2_path = Path(lanelet2_path)

    if config is None:
        config = {}

    origin_lat = config.get('origin_lat', None)
    origin_lon = config.get('origin_lon', None)

    print("[level3] ===== Level 3 管线开始 =====")
    print("[level3] 参考帧: %s" % ref_frame_path)
    print("[level3] Lanelet2 地图: %s" % lanelet2_path)

    # ---- Step 1: 加载参考帧, 检测标线 ----
    if ref_frame_preloaded is not None:
        frame_bgr = ref_frame_preloaded
    else:
        frame_bgr = cv2.imread(str(ref_frame_path))
        if frame_bgr is None:
            raise FileNotFoundError("[level3] 无法加载参考帧: %s" % ref_frame_path)

    frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    img_h, img_w = frame_gray.shape[:2]
    image_size = (img_w, img_h)

    detection = detect_lane_markings(frame_gray, method='threshold', config=config)
    skeleton = detection['skeleton']

    # ---- Step 2: 距离变换 ----
    dist_map = compute_distance_map(skeleton)

    # ---- Step 3: 加载 Lanelet2 线段 → 正射图像素坐标 ----
    map_lines_utm = extract_lanelet2_lines(
        lanelet2_path,
        origin_lat=origin_lat,
        origin_lon=origin_lon,
    )

    if len(map_lines_utm) == 0:
        print("[level3] 警告: Lanelet2 地图中没有线段, 跳过优化")
        return {
            'H_fine': H_ref_to_ortho_full.copy(),
            'stats': {
                'initial_cost': 0.0,
                'final_cost': 0.0,
                'nfev': 0,
                'improvement_pct': 0.0,
            }
        }

    # 将 UTM 线段转换为正射图像素坐标
    map_lines_ortho = []
    for seg in map_lines_utm:
        utm_x1, utm_y1, utm_x2, utm_y2 = seg
        px1, py1 = utm_to_ortho_pixel(utm_x1, utm_y1, ortho_transform)
        px2, py2 = utm_to_ortho_pixel(utm_x2, utm_y2, ortho_transform)
        map_lines_ortho.append((px1, py1, px2, py2))

    print("[level3] 地图线段转换到正射图像素坐标: %d 条" % len(map_lines_ortho))

    # ---- Step 4: Chamfer Distance 优化 ----
    result = optimize_homography_chamfer(
        H_ref_to_ortho_full,
        map_lines_ortho,
        dist_map,
        image_size,
        config=config,
    )

    H_fine = result['H_fine']
    initial_cost = result['initial_cost']
    final_cost = result['final_cost']
    nfev = result['nfev']
    success = result['success']

    # ---- Step 5: 计算改善百分比 ----
    if initial_cost > 1e-12:
        improvement_pct = (initial_cost - final_cost) / initial_cost * 100.0
    else:
        improvement_pct = 0.0

    print("[level3] ===== Level 3 管线完成 =====")
    print("[level3] 代价: %.4f → %.4f (改善 %.2f%%)" %
          (initial_cost, final_cost, improvement_pct))
    print("[level3] 迭代次数: %d, 成功: %s" % (nfev, success))

    return {
        'H_fine': H_fine,
        'stats': {
            'initial_cost': initial_cost,
            'final_cost': final_cost,
            'nfev': nfev,
            'improvement_pct': improvement_pct,
        }
    }


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Phase 1 Level 3: 标线几何 + Lanelet2 Chamfer Distance 精细化'
    )
    parser.add_argument(
        '--video-name', type=str, default=None,
        help='视频名称 (如 DJI_0980), 用于推导默认输入/输出路径'
    )
    parser.add_argument(
        '--ref-frame', type=str, default=None,
        help='去畸变后的参考帧图像路径'
    )
    parser.add_argument(
        '--lanelet2-map', type=str, default='outputs/map/lanelet2/lanelet2_map_standardized.osm',
        help='Lanelet2 地图文件路径 (.osm)'
    )
    parser.add_argument(
        '--H-init', type=str, default=None,
        help='初始 Homography 矩阵文件 (.npy, 3x3)'
    )
    parser.add_argument(
        '--ortho-transform', type=str, default=None,
        help='正射图仿射变换参数文件 (.npy 或 .txt, 6 元素)'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='输出 H_fine 保存路径 (.npy)'
    )
    parser.add_argument(
        '--origin-lat', type=float, default=None,
        help='Lanelet2 参考原点纬度'
    )
    parser.add_argument(
        '--origin-lon', type=float, default=None,
        help='Lanelet2 参考原点经度'
    )

    args = parser.parse_args()

    # ---- 根据 --video-name 推导默认路径 ----
    if args.video_name:
        _base = Path(f'outputs/vedio/{args.video_name}')
    else:
        _base = Path('outputs/vedio/DJI_0980')
    if args.ref_frame is None:
        args.ref_frame = str(_base / 'ref_frame.png')
    if args.H_init is None:
        args.H_init = str(_base / 'H_ref_to_ortho.npy')
    if args.ortho_transform is None:
        args.ortho_transform = str(_base / 'ortho_transform.npy')

    # 加载初始 Homography
    H_init = np.load(args.H_init)
    print("[level3] 加载初始 Homography: shape=%s" % (H_init.shape,))

    # 加载正射图仿射变换参数
    ortho_transform = np.load(args.ortho_transform)
    print("[level3] 加载正射图仿射变换参数: shape=%s" % (ortho_transform.shape,))

    # 预加载参考帧到内存
    print("[level3] 预加载参考帧: %s" % args.ref_frame)
    ref_frame_bgr = cv2.imread(args.ref_frame)
    if ref_frame_bgr is None:
        print("[level3] 警告: 无法预加载参考帧")

    # 配置
    run_config = {}
    if args.origin_lat is not None:
        run_config['origin_lat'] = args.origin_lat
    if args.origin_lon is not None:
        run_config['origin_lon'] = args.origin_lon

    # 运行 Level 3 (传入预加载的参考帧)
    result = run_level3(
        H_ref_to_ortho_full=H_init,
        ref_frame_path=args.ref_frame,
        lanelet2_path=args.lanelet2_map,
        ortho_transform=ortho_transform,
        config=run_config,
        ref_frame_preloaded=ref_frame_bgr,
    )

    # 保存结果
    output_path = args.output
    if output_path is None:
        output_path = str(Path(args.H_init).with_name('H_fine.npy'))
    np.save(output_path, result['H_fine'])
    print("[level3] H_fine 已保存: %s" % output_path)

    stats = result['stats']
    print("[level3] 统计:")
    for k, v in stats.items():
        print("  %s = %s" % (k, v))

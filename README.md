================================================================================
道路标线检测与车道识别系统 + 无人机视频交通分析 — 完整代码结构文档
================================================================================

================================================================================
一、文件夹结构
================================================================================

src/
├── map/
│   ├── __init__.py              # 常量定义 (LINE_TYPES, LINE_COLORS)
│   ├── step01_load.py           # Step1: 加载GeoTIFF + 坐标系
│   ├── step02_canvas.py         # 画布UI (Qt图层显示)
│   ├── step02_extract.py        # Step2: HSV颜色阈值提取标线
│   ├── step02_editor.py         # 编辑器主窗口 (Step02+Step03双模式)
│   ├── step02_export.py         # Phase C: 导出最终Mask
│   ├── step02_session.py        # 编辑会话管理 (v2: 分离Step2/Step3操作历史)
│   ├── step02_tools.py          # 5个编辑工具 (含合流节点标记)
│   ├── step02b_layer_morph.py   # 分层形态学处理
│   ├── step03_lane_mask.py      # Step3: Mask预处理 (桥接虚线)
│   ├── step03_lane_detect.py    # Step3: 车道检测 (发泡沫填充法)
│   ├── step04_lanelet2_gen.py   # Step4: 生成Lanelet2格式地图 (.osm)
│   └── step05_point_density_standardize.py  # Step5: 点密度标准化 + 中心线生成
└── vedio/
    ├── __init__.py                 # 模块描述 (无人机视频管线概述)
    ├── phase_minus1_road_roi.py    # Phase -1: 道路ROI掩膜 (LSD线段检测)
    ├── phase0_preprocess.py        # Phase 0: FFmpeg解码 + 畸变校正
    ├── phase1_level1_gps.py        # Phase 1: GPS粗对齐 + 正射图裁剪
    ├── phase1_level1_batch.py      # Phase 1: 批量GPS粗对齐 (MP4-SRT自动匹配)
    ├── phase1_level2_match.py      # Phase 1: LoFTR+MAGSAC++精对齐
    ├── phase1_level3_chamfer.py    # Phase 1: 标线几何精细化 (Chamfer Distance)
    ├── phase2_stabilize.py         # Phase 2: AKAZE逐帧稳定 + 锚帧链
    ├── phase2_mask.py              # Phase 2.5: 正射图覆盖区域掩膜
    ├── phase2_eval_ncc.py          # Phase 2: NCC匹配精度评价 + 系统偏差补偿
    ├── phase3_detect_track.py      # Phase 3: YOLOv8+ByteTrack车辆跟踪
    ├── phase4_transform.py         # Phase 4: 坐标变换+Frenet投影+S-G平滑
    ├── phase5_analysis.py          # Phase 5: TTC/PET/间隙接受/通行能力/热力图
    ├── track_smoothing.py          # 轨迹平滑工具集 (EMA/Kalman/MAD/物理约束)
    ├── async_inference.py          # 异步推理Pipeline (I/O并行+GPU批量推理)
    ├── preload_utils.py            # 预加载工具 (帧/GTIF一次性读入RAM)
    ├── cuda_processing.py          # [已弃用] CUDA加速预处理 → 改用CPU OpenCV
    └── test_trajectory_smoothing.py # 轨迹平滑方法对比测试脚本
src/test/
    ├── phase3_preview.py           # Phase 3 预览: 检测框叠加合成视频
    └── phase3_trajectory_stats.py  # 轨迹长度统计图表生成
docs/
    └── async_pipeline_optimization_analysis.md  # 异步Pipeline优化分析文档

run_pipeline.py              # 主流程入口 (Step1→Step2a→GUI)

configs/
├── project.yaml              # 地图处理管线配置 (HSV阈值/形态学/分层参数)
└── video_pipeline.yaml       # 视频处理管线配置 (相机内参/配准/检测/分析参数)

outputs/map/
├── color_index.png             # 指数图PNG中转文件
├── index_map.tif               # 复制的GeoTIFF
├── masks/
│   ├── binary_mask_edited.png
│   ├── binary_mask_refined.png
│   ├── mask_lines_raw.png
│   ├── mask_lines.png
│   ├── mask_blobs.png
│   ├── scanline_mask.png
│   └── edit_session.json
├── figures/
│   └── layer_morph/
├── lane_detect/
│   ├── all_lanes.json
│   ├── all_lanes_shared.json
│   ├── all_lanes_visualization.png
│   ├── mask_lines_bridged.png
│   ├── mask_lines_preprocessed.png
│   └── {idx}_{label}/
│       ├── fill_{label}.png
│       └── lane_structure.json
├── lanelet2/
│   ├── lanelet2_map.osm               # Lanelet2格式地图
│   ├── lanelet2_map_standardized.osm  # 点密度标准化后的地图
│   ├── lanelet2_summary.json          # 地图摘要信息
│   ├── lanelet2_overlay.png           # 叠加可视化图
│   └── lanelet2_standardized_overlay.png  # 标准化后叠加可视化图
└── road_angle.json

outputs/vedio/
├── {DJI_XXXX}/                      # 每个视频独立子目录
│   ├── H_coarse.npy                 # GPS粗对齐单应矩阵
│   ├── ortho_crop.png               # 正射图裁剪区块
│   ├── crop_params.npz              # 裁剪参数
│   ├── ortho_transform.npy          # 正射图仿射变换参数
│   ├── ref_frame.png                # 参考帧 (用于Level 2匹配)
│   ├── H_fine.npy                   # Level 2精对齐单应矩阵
│   ├── transforms.json              # 逐帧稳定变换序列
│   ├── tracking_results.json        # 车辆跟踪结果
│   ├── trajectories.json            # 平滑后轨迹 (UTM+Frenet)
│   ├── analysis_results.json        # 交通分析结果
│   └── eval_ncc/                    # NCC评价结果
│       ├── ncc_report.json          # NCC精度报告
│       └── ncc_debug.png            # NCC调试可视化
├── frames/                          # FFmpeg解码帧
├── undistorted/                     # 去畸变+ROI掩码帧
│   └── {DJI_XXXX}/
│       ├── roi_mask.png             # 道路ROI掩膜
│       └── {NNNNNN}.jpg             # 去畸变帧
└── roi_debug/                       # ROI调试可视化


================================================================================
二、各文件函数与关系详解
================================================================================


--------------------------------------------------------------------------------
文件 0: run_pipeline.py — 主流程入口
--------------------------------------------------------------------------------

作用: Step 1 → Step 2a → GUI 的自动化衔接

函数:
  run_step01_and_step02(config_path)
    作用: 执行 Step 1 加载 + Step 2a HSV提取
    输入: 配置文件路径 (默认 configs/project.yaml)
    输出: dict {bgr, alpha, meta, mask, png_path, raw_mask_path}
    关键逻辑:
      - 加载 YAML 配置
      - 调用 load_index_map 读取 GeoTIFF
      - 保存为 PNG 中转文件 (color_index.png)
      - 调用 extract_markings 做 HSV 阈值提取
      - 保存原始 mask (raw_mask.png)
      - 验证尺寸一致性

  launch_gui(index_path, mask_path, step, session_path)
    作用: 启动 GUI 编辑器
    输入: 指数图路径, Mask路径, 初始步骤, 会话文件
    关键逻辑: 动态导入 PyQt5 + Step02Editor, 启动事件循环

  main()
    作用: CLI 主入口
    命令行参数:
      --step N      : 初始步骤 (2或3), 默认2
      --no-gui      : 只执行 Step 1+2a, 不启动 GUI
      --index PATH  : 直接指定指数图路径 (跳过 Step 1+2a)
      --mask PATH   : 直接指定 Mask 路径 (跳过 Step 1+2a)
      --session PATH: 会话文件路径
      --config PATH : 配置文件路径, 默认 configs/project.yaml
    模式:
      模式1: --index + --mask → 直接启动 GUI
      模式2: 执行 Step 1+2a → 根据 --no-gui 决定是否启动 GUI

用法示例:
  python run_pipeline.py              # 执行 Step 1+2a， 然后启动 GUI
  python run_pipeline.py --step 3     # 执行 Step 1+2a， 启动 Step 3 模式 GUI
  python run_pipeline.py --no-gui     # 只执行 Step 1+2a， 不启动 GUI
  python run_pipeline.py --index outputs/map/color_index.png --mask outputs/map/masks/raw_mask.png
                                     # 跳过 Step 1+2a， 直接启动 GUI


--------------------------------------------------------------------------------
文件 1: src/map/__init__.py — 全局常量
--------------------------------------------------------------------------------

常量:
  LINE_TYPES = {
      "solid": 1,
      "dashed": 2,
      "chevron": 3,
      "arrow": 4,
      "unknown": 0,
  }
  作用: 标线类型→数字编码映射

  LINE_COLORS = {
      "solid": (255, 0, 0),       # 红
      "dashed": (0, 255, 0),      # 绿
      "chevron": (255, 255, 0),   # 黄
      "arrow": (255, 0, 255),     # 品红
      "unknown": (128, 128, 128), # 灰
  }
  作用: 标线类型→BGR颜色映射 (可视化用)


--------------------------------------------------------------------------------
文件 2: src/map/step01_load.py — 加载 + 坐标系
--------------------------------------------------------------------------------

函数:
  load_index_map(tif_path)
    作用: 用rasterio读取GeoTIFF彩色指数图
    输入: TIF文件路径
    输出: (bgr, alpha, meta)
      bgr   : (H, W, 3) uint8 BGR格式
      alpha : (H, W) uint8 有效区域mask
      meta  : dict 地理元数据(transform/crs/gsd等)
    关键逻辑:
      - 必须用rasterio读取(不能用cv2, 会读到overview缩略图)
      - 支持RGBA(4波段)和RGB(3波段)
      - 非uint8数据类型自动转换
      - RGB→BGR转换供OpenCV使用

  _to_uint8(arr)
    作用: 将任意数值类型数组归一化到uint8 [0,255]
    输入: ndarray (任意dtype)
    输出: uint8 ndarray
    关键逻辑: (arr - min) / (max - min) * 255

  save_bgr_png(bgr, alpha, output_path)
    作用: 将BGR+Alpha保存为PNG中转文件
    输入: bgr (H,W,3), alpha (H,W), 输出路径
    输出: PNG文件路径
    关键逻辑:
      - 解决cv2不能正确读取GeoTIFF的问题
      - 保存后回读验证尺寸一致性

类:
  CoordinateSystem
    作用: pixel ↔ local(米) ↔ WGS84 坐标系管理

    __init__(tif_path, road_rotation_deg=13.0)
      作用: 读取GeoTIFF建立变换矩阵+旋转矩阵
      内部属性:
        self.transform  - rasterio仿射变换
        self.crs        - 坐标参考系统
        self.gsd        - 地面采样距离(米/像素)
        self.origin_e/n - 原点东向/北向坐标
        self.R / R_inv  - 道路旋转矩阵及其逆
        self._to_wgs84  - pyproj坐标转换器
        self.H_video    - 视频单应性矩阵(标定后)

    pixel_to_local(col, row)
      作用: 像素坐标→本地米坐标
      输入: (col, row) 像素坐标
      输出: (x, y) 本地坐标(米)

    local_to_pixel(x, y)
      作用: 本地米坐标→像素坐标
      输入: (x, y) 本地坐标
      输出: (col, row) 像素坐标

    pixel_to_local_batch(coords_px)
      作用: 批量像素→本地坐标
      输入: Nx2 数组
      输出: Nx2 数组

    local_to_wgs84(x, y)
      作用: 本地坐标→经纬度
      输入: (x, y)
      输出: (lon, lat)

    calibrate_video(video_pts, local_pts)
      作用: 视频标定, 计算单应性矩阵H
      输入: 视频点对, 本地点对
      输出: 标定误差数组
      关键逻辑:
        >=4对点用findHomography(RANSAC)
        <4对点用estimateAffinePartial2D

    video_to_local(trajectory)
      作用: 视频坐标→本地坐标
      输入: 轨迹点数组
      输出: 本地坐标数组

  调用关系:
    load_index_map → _to_uint8 (类型转换)
                   → rasterio.open (读取GeoTIFF)
    save_bgr_png   → cv2.imwrite (保存PNG)
    CoordinateSystem → rasterio, pyproj.Transformer, cv2.findHomography


--------------------------------------------------------------------------------
文件 3: src/map/step02_canvas.py — Qt画布UI
--------------------------------------------------------------------------------

函数:
  numpy_to_qimage(arr)
    作用: numpy BGR/BGRA/Gray → QImage (格式桥接)
    输入: ndarray (2D灰度 / 3通道BGR / 4通道BGRA)
    输出: QImage
    关键逻辑:
      灰度 → Format_Grayscale8
      BGR  → cvtColor→RGB → Format_RGB888
      BGRA → cvtColor→RGBA → Format_RGBA8888

  make_mask_overlay(mask, arrow_mask=None, alpha=100)
    作用: 将mask转为半透明RGBA图像用于叠加显示
    输入: mask (H,W), arrow_mask (H,W), 透明度
    输出: overlay (H,W,4) BGRA
    关键逻辑:
      普通标线像素 → 红色 (255,0,0,alpha)
      箭头区域像素 → 蓝色 (0,0,255,alpha)

类:
  ImageCanvas(QGraphicsView)
    作用: 可缩放/平移的大图画布, 4层结构

    信号:
      mouse_moved(float, float)        - 图像坐标
      mouse_pressed(float, float, int) - x, y, button
      mouse_released(float, float, int)
      mouse_double_clicked(float, float, int)

    图层Z序:
      底图 (ZValue=0) → Mask叠加 (ZValue=1) → 标注层 (ZValue=2)

    set_background(bgr)
      作用: 设置彩色指数图作为底图
      输入: bgr (H,W,3) uint8

    update_overlay(mask, arrow_mask=None)
      作用: 更新Mask叠加层
      输入: mask (H,W), arrow_mask (H,W)

    update_annotations(annotation_image)
      作用: 更新标注层 (桥接线/箭头边框等)
      输入: annotation_image (H,W,4) BGRA

    set_tool(tool)
      作用: 设置当前编辑工具 (或None)

    fit_in_view()
      作用: 缩放到适应窗口

    _to_scene_pos(event)
      作用: 将鼠标事件坐标转为场景(图像)坐标

    wheelEvent(event)
      作用: 滚轮缩放 (factor=1.15)

    mousePressEvent(event)
      作用: 中键→平移, 其他→转发给工具+发射信号

    mouseMoveEvent(event)
      作用: 平移拖拽 或 转发给工具

    mouseReleaseEvent(event)
      作用: 释放平移 或 转发给工具

    mouseDoubleClickEvent(event)
      作用: 转发双击给工具

    keyPressEvent(event)
      作用: 转发按键给工具


--------------------------------------------------------------------------------
文件 4: src/map/step02_extract.py — HSV颜色提取
--------------------------------------------------------------------------------

函数:
  extract_markings(bgr, alpha, cfg_thresh, cfg_morph)
    作用: 从彩色指数图提取标线二值mask
    输入:
      bgr        : (H,W,3) 指数图BGR
      alpha      : (H,W) 有效区域
      cfg_thresh : dict 阈值参数 (h_low_1/h_high_1/h_low_2/h_high_2/s_low/s_high/v_low/v_high)
      cfg_morph  : dict 形态学参数 (noise_remove_kernel/iter/gap_fill_kernel/iter/min_area_px)
    输出: mask (H,W) uint8 (255=标线, 0=背景)
    关键逻辑:
      步骤1: BGR→HSV
      步骤2: 双区间色相分割
        区间1: H∈[h_low_1, h_high_1] (红→橙, 约0~20)
        区间2: H∈[h_low_2, h_high_2] (紫红→红, 约160~180)
        同时要求 S > s_low, V > v_low
      步骤3a: 开运算去噪 (去除幽灵车辆残留/孤立像素)
      步骤3b: 闭运算填孔 (填充标线内部小孔洞)
      步骤3c: 面积过滤 (删除面积过小的连通域)
      步骤4: 统计输出

  visualize_extraction(bgr, mask, output_path)
    作用: 三图对比可视化 (原图/mask/叠加)
    输入: bgr, mask, 输出路径
    输出: matplotlib保存的PNG

  tune_threshold_interactive(bgr, alpha)
    作用: 交互式HSV阈值调节工具
    输入: bgr, alpha
    输出: 最优参数dict
    关键逻辑: cv2窗口+滑动条实时预览, 按ESC退出


--------------------------------------------------------------------------------
文件 5: src/map/step02_session.py — 编辑会话管理 (v2)
--------------------------------------------------------------------------------

类:
  EditSession
    作用: 编辑会话管理器 (序列化/反序列化/撤销重做)
    VERSION = 2  # 升级版本号

    Step2 工具类型
    step2_types = {"arrow_region", "bridge", "supplement", "erase"}
    Step3 工具类型
    step3_types = {"direction_line"}

    __init__(raw_mask_path, index_image_path, session_path=None)
      作用: 初始化会话
      属性:
        self.raw_mask_path     - 原始mask路径
        self.index_image_path  - 挌数图路径
        self.session_path      - 会话JSON路径
        self.step2_operations   - Step 02 操作列表 (独立)
        self.step3_operations   - Step 03 操作列表 (独立)
        self._step2_undo_stack  - Step 02 撤销栈 (独立)
        self._step3_undo_stack  - Step 03 撤销栈 (独立)
        self._op_counter       - 操作ID计数器
        self._current_step    - 当前活动步骤 (2 或 3)

    set_current_step(step) / get_current_step()
      作用: 设置/获取当前活动步骤

    add_operation(op_type, **kwargs)
      作用: 添加操作记录, 自动根据类型分配到对应步骤
      关键逻辑:
        if op_type in STEP2_TYPES → step2_operations + 清空 _step2_undo_stack
        elif op_type in STEP3_TYPES → step3_operations + 清空 _step3_undo_stack

    undo(step=None) / redo(step=None)
      作用: 撤销/重做指定步骤的最后一个操作
      输入: step (None则使用当前步骤)
      输出: 被撤销/重做的操作dict (或None)

    can_undo(step=None) / can_redo(step=None)
      作用: 查询指定步骤是否可撤销/重做

    get_operations_by_type(op_type)
      作用: 按类型过滤操作列表 (自动选择对应的步骤)

    get_arrow_regions() / get_bridges() / get_direction_lines()
      作用: 获取指定类型的所有操作

    get_mainline_direction_line()
      作用: 返回标签为 mainline 的第一条方向线 (或None)

    get_step2_count() / get_step3_count()
      作用: 返回各步骤的操作数量

    operations [property]
      作用: 兼容旧接口, 返回所有操作 (step2 + step3)

    save(path=None)
      作用: 保存会话到JSON (v2 格式)
      关键逻辑: 分别保存 step2/step3 操作和撤销栈

    _serialize_operations(ops)
      作用: 将操作列表转为 JSON 可序列化格式

    _serialize_value(val)
      作用: 递归序列化值 (处理嵌套的numpy类型)

    load(cls, path)
      作用: 从JSON加载会话
      迁移逻辑: 支持 v1→v2 迁移, 旧版 operations 按类型拆分到 step2/step3

    exists(cls, path)
      作用: 检查会话文件是否存在

    rebuild_mask(raw_mask)
      作用: 从原始mask + Step 02 操作历史重建当前mask
      输入: raw_mask (H,W) uint8
      输出: (mask, arrow_mask) 两个 (H,W) uint8
      关键逻辑:
        仅遍历 step2_operations:
          "bridge"       → cv2.fillPoly(mask, polygon, 255)
          "supplement"   → cv2.line(mask, pt1, pt2, 255, width)
          "arrow_region" → cv2.fillPoly(arrow_mask, polygon, 255)
          "erase"        → cv2.fillPoly(mask, polygon, 0) [新版polygon格式]
                         → cv2.polylines(mask, pts, 0, thickness) [旧版strokes格式]

  操作类型数据结构:
    bridge:
      {"type":"bridge", "id":N, "polygon":[[x,y],...], "timestamp":T}
    supplement:
      {"type":"supplement", "id":N, "pt1":[x,y], "pt2":[x,y], "width":6, "timestamp":T}
    arrow_region:
      {"type":"arrow_region", "id":N, "polygon":[[x,y],...], "timestamp":T}
    erase:
      {"type":"erase", "id":N, "polygon":[[x,y],...], "timestamp":T}
    direction_line:
      {"type":"direction_line", "id":N, "points":[[x,y],...], "segments":[...],
       "label":"mainline", "avg_angle_deg":F, "overall_angle_deg":F,
       "merge_nodes":{...}, "lanelet_segments":[...], "timestamp":T}

  merge_nodes 数据结构 (仅 ramp 标签):
    {
      "A": {"point_index": int, "coords": [x, y]},  # 物理鼻端
      "B": {"point_index": int, "coords": [x, y]},  # 实线结束点
      "C": {"point_index": int, "coords": [x, y]},  # 汇合消失点
    }


--------------------------------------------------------------------------------
文件 6: src/map/step02_tools.py — 5个编辑工具
--------------------------------------------------------------------------------

类: BaseTool (工具基类)
    name = "base"
    __init__(editor)  - 保存editor引用
    on_press(x, y, button)       - 鼠标按下 (空实现)
    on_move(x, y)                - 鼠标移动 (空实现)
    on_release(x, y, button)     - 鼠标释放 (空实现)
    on_double_click(x, y, button)- 鼠标双击 (空实现)
    on_key(key)                  - 按键 (空实现)
    activate()                   - 激活 (空实现)
    deactivate()                 - 停用 (空实现)
    _in_bounds(x, y)             - 检查坐标是否在mask范围内

------

类: ArrowRegionTool(BaseTool) — 工具1: 多边形圈选箭头区域
    name = "arrow_region"
    操作:
      左键点击 → 添加多边形顶点
      双击/Enter → 闭合多边形, 记录arrow_region操作
      Escape → 取消

    activate()         - 清空顶点, 显示提示
    deactivate()       - 清空顶点, 刷新标注
    on_press()         - 添加顶点, 刷新临时多边形显示
    on_move()          - 更新临时多边形+光标预览
    on_double_click()  - 调用_close_polygon
    on_key()           - Enter闭合 / Esc取消
    _close_polygon()   - 至少3顶点, session.add_operation, apply_all_operations

------

类: BridgeTool(BaseTool) — 工具2: 多边形填充掩码
    name = "bridge"
    操作:
      左键点击 → 添加多边形顶点
      双击/Enter → 闭合多边形, 内部填充为白色 (255)
      Escape → 取消

    activate()         - 清空顶点, 显示提示
    deactivate()       - 清空顶点, 刷新标注
    on_press()         - 添加顶点, 刷新临时多边形
    on_move()          - 更新临时多边形+光标+闭合预览
    on_double_click()  - 调用_close_and_fill
    on_key()           - Enter填充 / Esc取消
    _close_and_fill()  - 至少3顶点, session.add_operation, apply_all_operations

------

类: SupplementTool(BaseTool) — 工具3: 两点连直线补充标线
    name = "supplement"
    属性: line_width = 6 (默认线宽)
    操作:
      左键第1次 → 记录起点
      左键第2次 → 画直线连接, 自动检测线宽
      +/- → 调节线宽 (1~50px)
      Escape → 取消起点

    activate()         - 清空起点, 显示提示
    deactivate()       - 清空起点, 刷新标注
    on_press()         - 第1点记录起点; 第2点→_decide_width→add_operation→apply
    on_move()          - 显示起点+预览线
    on_key()           - +/-调线宽 / Esc取消
    _decide_width(pt1, pt2) - 调用_local_line_width检测附近标线宽度, 取平均

------

类: EraseTool(BaseTool) — 工具4: 多边形擦除
    name = "erase"
    操作:
      左键点击 → 添加多边形顶点
      双击/Enter → 闭合多边形, 内部清除为黑色 (0)
      Escape → 取消

    activate()         - 清空顶点, 显示提示
    deactivate()       - 清空顶点, 刷新标注
    on_press()         - 添加顶点, 刷新临时多边形
    on_move()          - 更新临时多边形+光标+闭合预览
    on_double_click()  - 调用_close_and_erase
    on_key()           - Enter擦除 / Esc取消
    _close_and_erase() - 至少3顶点, session.add_operation, apply_all_operations

------

类: DirectionLineTool(BaseTool) — 工具5: 画方向折线 (v2: 支持合流节点标记)
    name = "direction_line"

    v2 新增: 对 ramp 标签支持三阶段合流节点标记 (A/B/C)

    操作 (普通模式):
      左键点击 → 依次添加折线顶点 (沿道路走向)
      双击 / Enter → 结束折线, 弹出标签选择
      Escape → 取消当前折线

    操作 (节点标记模式, 仅 ramp):
      折线完成并选择 ramp 标签后自动进入
      左键点击 → 标记当前节点 (按 A→B→C 顺序)
      Enter → 确认全部节点
      Escape → 跳过节点标记, 保存无节点的折线

    标签系统:
      LABELS = ["mainline", "left_branch", "right_branch", "ramp"]
      LABEL_NAMES = {"mainline":"主路", "left_branch":"左分支", "right_branch":"右分支", "ramp":"匝道"}
      LABEL_COLORS_BGRA = {
        "mainline":     (255, 255, 255, 220),  白色
        "left_branch":  (255, 150, 0, 220),    橙色
        "right_branch": (0, 0, 255, 220),      红色
        "ramp":         (0, 200, 200, 220),    青色
      }

    节点定义:
      A (物理鼻端): 匝道物理隔离结束位置
      B (实线结束点): 加速车道实线变虚线位置
      C (汇合消失点): 车道完全汇入主线位置

    activate()          - 清空顶点, 重置节点模式
    deactivate()        - 清空顶点, 刷新标注
    on_press()          - 普通模式: 添加折线顶点; 节点模式: 调用_mark_node
    on_move()           - 更新临时折线+光标预览
    on_double_click()   - 调用_finish_polyline
    on_key()            - Enter结束 / Esc取消
    _finish_polyline()  - 至少2点, 计算segments, 加权平均角, 弹出标签选择
    _weighted_avg_angle(segments) [staticmethod]
      作用: 用向量分量加权求和避免角度环绕问题
    _ask_label()
      作用: QInputDialog弹出标签选择
    _mark_node(x, y)
      作用: 计算点击位置与折线的最近点，标记合流节点 A/B/C
    _enter_segmentation_mode(...)
      作用: 激活匝道节点标记的专属交互模式
    _generate_lanelet_segments()
      作用: 根据标记的 A/B/C 节点，自动生成 Lanelet 逻辑分段
    _finalize_with_nodes() / _save_without_nodes()
      作用: 带节点信息或跳过节点信息将会话操作持久化保存

    输出数据结构:
      points: [[x1,y1], [x2,y2], ..., [xN,yN]]  折线顶点
      segments: [{"pt1":[x,y], "pt2":[x,y], "angle_deg":F, "length_px":F}, ...]
      avg_angle_deg: float  加权平均方向角
      overall_angle_deg: float  起点→终点整体角度
      merge_nodes: {"A": {...}, "B": {...}, "C": {...}}  (仅 ramp)
      lanelet_segments: [...]  (仅 ramp, 自动生成)


--------------------------------------------------------------------------------
文件 7: src/map/step02_export.py — 导出最终Mask
--------------------------------------------------------------------------------

函数:
  export_final(edited_mask, arrow_mask, road_angle_deg=None, output_dir, ...)
    作用: 导出最终Mask及分层结果
    输入:
      edited_mask       : (H,W) uint8
      arrow_mask        : (H,W) uint8
      road_angle_deg    : float or None (None则自动计算)
      output_dir        : str
      double_line_gap_px: int (激进闭运算核大小, 35~40)
      use_rotated_kernel: bool
      blob_erode_px     : int
      direction_lines   : list of dict
    输出: dict (各文件路径 + road_angle)
    关键逻辑 (6步):
      步骤1: 保存 binary_mask_edited.png
      步骤2: 按arrow_mask分离 Lines/Blobs
      步骤3: 计算/使用 road_angle
      步骤4: 调用step02b_layer_morph的merge_double_lines + isolate_blobs
      步骤5: 合并生成 scanline_mask.png
      步骤6: 保存 road_angle.json (含方向线数据)

  _compute_road_angle(mask)
    作用: 从最大连通域fitLine计算道路方向角
    输入: mask (H,W) uint8
    输出: float (度)
    关键逻辑: connectedComponentsWithStats→最大连通域→fitLine→arctan2


--------------------------------------------------------------------------------
文件 8: src/map/step02b_layer_morph.py — 分层形态学处理
--------------------------------------------------------------------------------

策略:
  1. 按长宽比分离: Lines (aspect >= 阈值) vs Blobs (aspect < 阈值)
  2. Lines 层: 横向闭运算 → 合并双实线为一堵厚墙
  3. Blobs 层: 轻度腐蚀 → 确保箭头与相邻标线断开
  4. 合并两层 → 供 Scanline 使用的完美 Mask

函数:
  separate_by_aspect(mask, min_aspect=3.0)
    作用: 按连通域长宽比分离Lines层/Blobs层
    输入: mask (H,W), min_aspect (分离阈值, 3.0=车道线与箭头天然分界)
    输出: (mask_lines, mask_blobs, sep_stats)
    关键逻辑:
      connectedComponentsWithStats → 遍历每个连通域
      long_side/short_side >= min_aspect → Lines层
      否则 → Blobs层

  merge_double_lines(mask_lines, road_angle_deg, gap_px=25, use_rotated_kernel=True)
    作用: 对Lines层施加定向闭运算, 合并双实线
    输入:
      mask_lines        : (H,W) uint8
      road_angle_deg    : float
      gap_px            : int (核长度, 必须>双实线间距, <最窄车道宽)
      use_rotated_kernel: bool
    输出: merged (H,W) uint8
    关键逻辑:
      闭运算 = 膨胀 + 腐蚀
      核方向 = 垂直于道路方向 (cross-road = road_angle - 90度)
      旋转核用_make_line_kernel, 否则用简单水平核
      K值逻辑: 15 < K < 139 (安全区间)

  _make_line_kernel(length, angle_deg)
    作用: 创建旋转的线形态学核
    输入: 核长度(像素), 核方向角(度)
    输出: kernel ndarray uint8
    关键逻辑: 计算画布大小(确保奇数), 画线thickness=1

  isolate_blobs(mask_blobs, erode_px=2)
    作用: 对Blobs层做轻度腐蚀, 确保箭头与相邻标线断开
    输入: mask_blobs (H,W), erode_px (腐蚀量, 0~3)
    输出: isolated (H,W) uint8
    关键逻辑: 椭圆核腐蚀, 箭头整体缩小2px不影响质心和方向

  prepare_scanline_mask(mask, road_angle_deg, min_aspect, double_line_gap_px, use_rotated_kernel, blob_erode_px)
    作用: 完整4步流水线
    输入: mask + 各参数
    输出: (scanline_mask, mask_lines, mask_blobs, sep_stats)
    关键逻辑:
      Step1: separate_by_aspect → 分离
      Step2: merge_double_lines → 合并双实线
      Step3: isolate_blobs → 腐蚀隔离
      Step4: bitwise_or → 合并两层

  visualize_layers(mask_original, mask_lines_raw, mask_blobs_raw, mask_lines_merged, mask_blobs_eroded, scanline_mask, output_dir)
    作用: 输出6张独立图展示各阶段

  visualize_merge_detail(mask_lines_raw, mask_lines_merged, road_angle_deg, output_dir)
    作用: 双实线合并效果彩色对比图 (红=移除, 绿=新增, 白=共有)

  visualize_zoom_comparison(mask_before, mask_after, row_start, row_end, col_start, col_end, title, output_dir)
    作用: 指定区域放大对比


--------------------------------------------------------------------------------
文件 9: src/map/step02_editor.py — 编辑器主窗口
--------------------------------------------------------------------------------

启动方式:
  python src/map/step02_editor.py --index outputs/map/color_index.png --mask outputs/map/masks/raw_mask.png
  python src/map/step02_editor.py --index outputs/map/color_index.png --mask outputs/map/masks/mask_lines.png --step 3

类: Step02Editor(QMainWindow)
  作用: 标线编辑器主窗口, 支持Step02/Step03模式切换

  --- 初始化与UI构建 ---

  __init__(index_path, mask_path, session_path=None, initial_step=2)
    作用: 加载底图+Mask、尺寸校验、恢复/新建会话、创建全部工具实例、构建UI
    关键逻辑:
      - cv2.imread加载底图和mask
      - 尺寸校验 (指数图和mask必须一致)
      - 检查已有会话 → 弹框询问是否恢复
      - 创建5个工具实例: arrow_region, bridge, supplement, erase, direction_line
      - 调用_init_ui(), _init_autosave(), _switch_step()

  _init_ui()
    作用: 构建完整UI
    布局:
      QSplitter 水平分割:
        左侧: ImageCanvas (可缩放/平移)
        右侧: 固定260px面板
          步骤切换 QGroupBox: [Step02按钮] [Step03按钮]
          Step02工具面板: 4个checkable按钮 (圈箭头[1]/填充[2]/补线[3]/擦除[4])
          Step03工具面板: 加载mask按钮 + 方向线按钮[5] + 方向线信息 + 运行检测按钮
          工具大小 QSpinBox: 1~100, 默认6
          操作: 撤销/重做/适应窗口
          保存/导出: 保存会话/导出按钮
          统计标签
      底部: QStatusBar

  _setup_shortcuts()
    作用: 注册快捷键
      1 → arrow_region
      2 → bridge
      3 → supplement
      4 → erase
      5 → direction_line
      Ctrl+Z → undo
      Ctrl+Y → redo
      Ctrl+S → save
      F → fit_in_view

  _init_autosave()
    作用: 启动10秒自动保存定时器

  _autosave()
    作用: 定时器回调, session.save()

  --- 步骤切换 ---

  _switch_step(step, first_load=False)
    作用: 切换Step02/Step03模式
    关键逻辑:
      - 停掉当前工具, 取消按钮选中
      Step 02:
        显示_step2_panel, 隐藏_step3_panel
        调用_rebuild_mask_step2() (raw_mask + 操作历史重建)
        导出按钮文本 = "导出 Mask"
      Step 03:
        隐藏_step2_panel, 显示_step3_panel
        调用_load_mask_lines_auto() (加载mask_lines.png只读)
        导出按钮文本 = "导出道路结构"
      最后: refresh_display() + refresh_annotations()

  --- 工具切换 ---

  _select_tool(tool_name)
    作用: 切换工具, 自动检查步骤权限
    关键逻辑:
      Step02工具(arrow_region/bridge/supplement/erase): 仅Step02可用
      Step03工具(direction_line): 不在Step03则自动切换
      deactivate旧工具 → activate新工具 → canvas.set_tool()

  _on_size_changed(value)
    作用: 同步SpinBox值到SupplementTool.line_width

  --- Mask刷新 ---

  apply_all_operations()
    作用: 工具完成操作后的核心回调
    关键逻辑:
      Step02: _rebuild_mask_step2() (重放所有操作)
      Step03: 方向线不改mask, 只刷新标注层
      两者都: refresh_display() + refresh_annotations()

  _rebuild_mask_step2()
    作用: Step02: 从raw_mask + 操作历史重建当前mask
    调用: session.rebuild_mask(self.raw_mask)

  _load_mask_lines_auto()
    作用: Step03: 加载 outputs/map/masks/mask_lines.png 作为只读mask

  _load_mask_lines()
    作用: 按钮点击版本, 重新加载mask_lines.png

  refresh_display()
    作用: 更新画布Mask叠加层 + 统计 + 标注
    调用: canvas.update_overlay() + _update_stats() + refresh_annotations()

  --- 标注层渲染 ---

  refresh_annotations(**kwargs)
    作用: 更新标注层, 按当前步骤过滤显示内容
    关键逻辑:
      创建空BGRA画布 (H,W,4)

      Step 02 模式才显示:
        已有箭头区域 → 黄色边框 (255,200,0,200)
        已有桥接区域 → 绿色边框+半透明绿色填充
        已有补充标线 → 青色线段+端点圆
        已有擦除区域 → 红色边框+半透明红色填充

      Step 02 + Step 03 都显示:
        方向折线 → 按标签颜色
          新版(points): 折线段+顶点(起点大圆)+箭头+标签文字+每段角度
          旧版(pt1/pt2): 两点线段+箭头+起点圆+标签

      临时图形:
        调用 _draw_temp_annotations(anno, **kwargs)

      最终: canvas.update_annotations(anno)

  _draw_temp_annotations(anno, **kwargs)
    作用: 分派绘制各种临时交互图形
    支持的kwargs:
      temp_polygon          → 黄色临时多边形 (箭头圈选)
      temp_bridge_polygon   → 绿色临时多边形+闭合预览 (填充)
      temp_erase_polygon    → 红色临时多边形+闭合预览 (擦除)
      supplement_start/cursor/width → 青色起点+预览线 (补线)
      temp_direction_polyline → 橙色折线+顶点+预览线+箭头 (方向折线)
      temp_cursor           → 通用光标位置

  _draw_temp_poly(anno, verts, cursor, color, close_preview=False) [staticmethod]
    作用: 绘制临时多边形 (顶点圆+线段+光标预览线+可选闭合预览)

  _draw_arrow(img, pt1, pt2, color, size=20) [staticmethod]
    作用: 在pt2处画三角形箭头
    关键逻辑: 计算方向向量+垂直向量, 三角形fillPoly

  --- Step 03: 车道检测 ---

  _run_lane_detection()
    作用: GUI内运行车道检测
    关键逻辑:
      1. 获取方向线, 校验非空
      2. 校验mask非空
      3. 保存临时mask到 _temp_step3_mask.png
      4. 调用 step03_lane_detect.detect_all_lanes()
      5. 结果对话框: 处理N条方向线, 检测到M条车道

  --- 操作与保存 ---

  do_undo()
    作用: session.undo() → apply_all_operations() → 状态提示

  do_redo()
    作用: session.redo() → apply_all_operations() → 状态提示

  do_save()
    作用: session.save() → 状态提示

  do_export()
    作用: 根据当前步骤分派到 _export_step2 或 _export_step3

  _export_step2()
    作用: 导出Step02结果
    关键逻辑:
      1. 确认对话框
      2. session.save()
      3. 从方向线提取mainline的road_angle
      4. 调用 step02_export.export_final()
      5. 结果对话框

  _export_step3()
    作用: 导出Step03结果 (方向线+车道结构)
    关键逻辑:
      1. session.save()
      2. 获取方向线, 提取mainline的road_angle
      3. 保存road_angle.json (含方向线数据, 去除timestamp)
      4. 结果对话框

  --- 辅助 ---

  set_status(text)
    作用: 设置状态栏消息

  _on_mouse_moved(x, y)
    作用: 状态栏实时显示
    格式: [Step XX] 工具:名称 (x,y) ■/□ 操作:N

  _update_stats()
    作用: 更新右侧统计标签
    内容: 操作数/方向线数/白色像素数/箭头区域数/填充区域数

  closeEvent(event)
    作用: 关闭窗口时自动保存会话

函数:
  main()
    作用: 命令行入口
    参数:
      --index   指数图PNG (必需)
      --mask    Mask PNG (必需)
      --session 会话文件 (可选)
      --step    初始步骤 2或3 (默认2)


--------------------------------------------------------------------------------
文件 10: src/map/step03_lane_mask.py — Mask 预处理模块 (新增)
--------------------------------------------------------------------------------

功能:
  1. 桥接虚线间隙 (形态学方法)
  2. 轮廓端点连接法桥接相邻方向线之间的区域
  3. 输出预处理后的 mask 供 step03_lane_detect.py 使用

函数:
  _make_bridge_kernel(length, angle_deg)
    作用: 创建沿指定方向的线形态学核，用于桥接虚线间隙
    输入: 核长度(像素), 核方向角(度)
    输出: kernel ndarray uint8
    特性: 使用 @lru_cache 缓存, 避免重复创建

  bridge_dashed_lines_in_roi(mask, direction_line, roi_half_px, gsd_m, ...)
    作用: 在带状 ROI 内做定向桥接虚线间隙 (ramp 专用)
    输入: mask, 方向线, ROI半宽, GSD
    输出: (bridged_mask, roi_mask)

  _contour_endpoints_along_direction(contour, direction_vec)
    作用: 沿 direction_vec 方向投影轮廓的所有点，返回头/尾端点
    输入: 轮廓点, 方向向量
    输出: (head, tail, proj_min, proj_max)

  _estimate_contour_width(contour)
    作用: 估算轮廓的宽度 (最小外接矩形的短边)

  bridge_between_direction_lines(mask, dl1, dl2, gsd_m, ...)
    作用: 在两条相邻方向线之间的区域，用轮廓端点连接法桥接虚线间隙
    流程:
      1. 构建两条方向线之间的多边形 ROI
      2. 提取 ROI 内白色像素
      3. findContours 找出所有虚线段轮廓
      4. 沿方向线平均方向投影，找每段轮廓的头/尾端点
      5. 按投影值排序轮廓
      6. 所有相邻轮廓无条件用粗线连接 (尾→头)
      7. 腐蚀回原始虚线宽度
    输出: (bridged_mask, roi_mask)

  visualize_bridge_result(bgr, roi_mask, bridged_mask, direction_line, output_path)
    作用: 可视化桥接效果，生成对比图

  test_bridge_single_direction(mask_path, direction_line, output_dir, ...)
    作用: 测试单条方向线的桥接效果

  test_bridge_all_directions(mask_path, road_angle_path, output_dir, gsd_m)
    作用: 测试所有方向线的桥接效果

  bridge_all_directions(mask, direction_lines, gsd_m, output_dir)
    作用: 对所有方向线区域进行桥接处理 (供外部调用的主要入口)
    输入: mask, 方向线列表, GSD, 输出目录
    输出: {"bridged_mask": ..., "group_results": ..., "ramp_results": ...}


--------------------------------------------------------------------------------
文件 11: src/map/step03_lane_detect.py — 车道检测 (发泡沫填充法)
--------------------------------------------------------------------------------

流程 (v3 重构):
  1. Phase 0: Mask 预处理 (调用 step03_lane_mask 桥接虚线)
  2. Phase 1: 发泡沫填充 (所有方向线)
     - 主线系: flood fill + 头尾封口
     - 匝道: flood fill + 仅起点封口
  3. Phase 2: 匝道 A/B/C 分段
  4. Phase 3: 共享边界构建
  5. Phase 4: 标线类型标注
  6. Phase 5: 汇总所有车道多边形 + NMS 去重
  7. Phase 6: 可视化 + 保存

--- 基础辅助函数 ---

  _polyline_to_dense_samples(points, sample_step=5, extend_px=0)
    作用: 将折线按固定步长密集采样，返回采样点列表和每点的切线/横向方向

  _find_nearest_on_polyline(point, polyline_points)
    作用: 找到折线上距离 point 最近的点，返回该点及其切线方向

  _project_point_to_polyline(point, dense_pts, dense_road, dense_cross, cumul_dist)
    作用: 将一个点投影到折线上，返回纵向距离和横向偏移

  _resample_boundary(boundary, n_target)
    作用: 将边界点序列重采样到 n_target 个点

  _smooth_step(t)
    作用: Hermite 平滑阶跃: 3t² - 2t³

  _json_default(obj)
    作用: JSON 序列化辅助: 处理 numpy 类型

--- 发泡沫填充法 — 核心函数 ---

  _draw_seal_lines(mask, points, seal_length_m, gsd_m, seal_head=True, seal_tail=True)
    作用: 在 mask 上画头尾封口线
    输入: mask (会被直接修改), 方向线节点, 封口线长度
    输出: seal_info dict

  _find_seed_point(mask, points)
    作用: 在方向线节点中找到第一个落在黑色像素上的点作为种子

  flood_fill_lane(bridged_mask, direction_line, gsd_m, seal_length_m, ...)
    作用: 对单条方向线做发泡沫填充，得到车道区域
    流程:
      1. 复制 mask 副本
      2. 画封口线
      3. 找种子点
      4. Flood fill
      5. 提取填充区域
      6. findContours 提取轮廓
      7. 密集采样方向线
      8. 拆分左右边界
      9. 计算宽度
      10. 构建多边形
    输出: fill_result dict

  _split_contour_to_boundaries_v2(contour_pts, dense_pts, ..., head_margin=0, tail_margin=0)
    作用: 将车道轮廓拆分为左右边界 (支持不对称的头尾边距)

  _split_fill_into_lanelets(fill_result, direction_line, merge_nodes, gsd_m)
    作用: 将 flood fill 结果按 A/B/C 节点切分为 Lanelet 子段
    输出: lane_polygons 列表

--- 共享边界处理 ---

  build_shared_boundaries(fill_results, direction_lines, gsd_m)
    作用: 构建相邻车道的共享边界
    流程:
      - 按 id 排序方向线，确定相邻关系
      - 对相邻主线系车道: 重采样到相同点数，取平均作为共享边界
      - 用共享边界替换各自边界，重建多边形
    输出: (shared_boundaries, updated_fill_results)

--- 标线类型标注 ---

  annotate_line_types(fill_results, direction_lines, ramp_result, gsd_m)
    作用: 标注每条车道的左右边界标线类型
    规则:
      - 最左侧: road_border
      - 最右侧: road_border
      - 中间: dashed
      - right_branch 特殊处理 (含 A/B/C 段规则)

  _annotate_right_branch(result, rb_dl, ramp_dl, merge_nodes, gsd_m)
    作用: 标注 right_branch 的标线类型
    左边界: A→C 段实线, 其余虚线
    右边界: B→C 段虚线, 其余道路边界

--- NMS 去重 ---

  nms_lane_polygons(all_polygons, direction_lines, mask_shape, iou_threshold=0.25)
    作用: 非极大值抑制 — 剔除不同方向线重复检测的同一车道
    关键逻辑:
      1. 缩小画布光栅化所有多边形
      2. 计算质心
      3. 跳过同一方向线内部比较
      4. 质心距离>500px → 跳过
      5. 计算 IoU 和 IoS
      6. IoU>0.25 或 IoS>0.50 → 冲突
      7. 保留面积更大的

--- 可视化 ---

  visualize_all_lanes(mask, direction_lines, all_polygons, fill_results, shared_boundaries, output_dir, gsd_m)
    作用: 综合可视化: 车道多边形 + 方向线 + 共享边界
    输出: all_lanes_visualization.png
    颜色方案:
      mainline:     金黄色系
      left_branch:  绿色系
      right_branch: 蓝色系
      ramp:         紫色系

--- 主流程入口 ---

  detect_all_lanes(mask_lines_path, direction_lines, gsd_m, output_dir, preprocess_mask=True, ...)
    作用: 对所有方向线做车道检测 (统一使用发泡沫填充法)
    流程:
      Phase 0: Mask 预处理 (桥接虚线)
      Phase 1: 发泡沫填充 (所有方向线)
      Phase 2: 匝道 A/B/C 分段
      Phase 3: 共享边界
      Phase 4: 标线类型标注
      Phase 5: 汇总 + NMS 去重
      Phase 6: 可视化 + 保存
    输出: combined dict


--------------------------------------------------------------------------------
文件 12: src/map/step04_lanelet2_gen.py — Lanelet2 地图生成 (新增)
--------------------------------------------------------------------------------

功能:
  1. 加载 step03 输出的 all_lanes.json
  2. 像素坐标 → 局部米制坐标 (→ 可选 WGS84)
  3. 分配共享边界 (shared 覆盖 mixed 标注)
  4. 拆分 mixed 边界为多段 (按 type_segments 切割)
  5. 解析合流拓扑 (rb.right.seg[2] = ramp B→C.left)
  6a. DP 简化所有 unique segment
  6b. taper 闭合 (ramp B→C 末端)
  6b2. 匝道端点自动连接 (左右边界终点 → 最近非本边界节点)
  6c. 全局点池注册 (grid 哈希去重)
  7. 构建 Linestring (way) — 每个 unique seg_id → 一个 way
  8. 构建 Lanelet (relation) — 支持多 way member
  9. 输出 .osm XML

车道分布 (按方向线):
┌─────────────────────────────────────────────────────┐
│ left_branch  │ 主线最左车道, 左=road_border 右=dashed│
│ mainline     │ 主线中间车道, 左=dashed    右=dashed │
│ right_branch │ 主线最右车道, 左=mixed     右=mixed  │
│              │ (含 A/B/C 分段: dashed→solid→dashed)│
│ ramp         │ 匝道, 已按 A/B/C 分为 3 个子段        │
│              │  start→A: ramp       (solid/solid)  │
│              │  A→B:     accel_lane (solid/solid)  │
│              │  B→C:     accel_lane (dashed/solid, │
│              │           taper)                    │
└─────────────────────────────────────────────────────┘

函数:
  px_to_local_m(px_x, px_y, image_h, gsd_m)
    作用: 像素坐标 → 局部米制坐标 (y 轴翻转, 原点在图像左下角)

  local_m_to_latlon(local_x, local_y, origin_lat, origin_lon)
    作用: 局部米制坐标 → WGS84 (lat, lon)

  douglas_peucker(points, epsilon=0.05)
    作用: Douglas-Peucker 线简化算法
    输入: 点列表, 容差 (米)
    输出: 简化后的点列表

  convert_pts_list(pts_list, image_h, gsd_m)
    作用: 批量坐标转换 [[px_x, px_y], ...] → [(local_x, local_y), ...]
    输入: 像素坐标列表, 图像高度, GSD
    输出: 局部米制坐标列表

  _find_nearest_idx(pts_list, target)
    作用: 在点列表中找到距 target 最近的点的索引

  _concat_segments_pts(segs)
    作用: 拼接多个 segment 的 pts_m 为一条完整点序列, 相邻尾首去重

  _detect_direction_breaks(pts, angle_threshold_deg=15.0)
    作用: 正向和反向扫描方向突变点
    输入: 点序列, 角度阈值
    输出: (fwd_break_idx, fwd_break_pt, rev_break_idx, rev_break_pt) 或 None

  _average_two_lines(line1_pts, line2_pts, n_output_pts=None)
    作用: 取两条线的首尾中点, 中间等距线性插值, 得到中间线

  _project_point_on_polyline(point, polyline)
    作用: 将 point 投影到 polyline 上
    输出: (proj_pt, proj_idx, dist)

  map_boundary_type_to_tags(boundary_type)
    作用: step03 标线类型 → Lanelet2 way tags 映射

  map_lanelet_subtype(lane_info)
    作用: 确定 lanelet 的 subtype (road/exit)

  generate_lanelet2_map(json_path, output_dir, ...)
    作用: 外部调用入口 — 从 all_lanes.json 生成 Lanelet2 地图

类:
  PointPool
    作用: 全局点池, 对坐标去重 + 编号
    使用 grid 哈希实现 O(1) 近似查找

    __init__(merge_tolerance=0.02)
    get_or_create(x, y)  - 查找或创建点, 返回 point_id
    register_points(pts_list)  - 注册一组点, 返回 point_id 列表

  Lanelet2Builder
    作用: 从 step03 的 all_lanes.json 构建 Lanelet2 地图

    __init__(dp_epsilon=0.05, point_merge_tol=0.02, origin_lat, origin_lon)
      属性:
        self.dp_epsilon      - DP 简化容差 (米)
        self.point_merge_tol - 点合并容差 (米)
        self.point_pool      - 全局点池
        self.ways            - OrderedDict of ways
        self.relations       - OrderedDict of relations

    load(json_path)
      作用: 加载 all_lanes.json

    build()
      作用: 执行完整构建流程
      Phase 2: 坐标转换 (px → meter)
      Phase 3: 分配共享边界
      Phase 4: 拆分 mixed 边界为多段
      Phase 5: 解析合流拓扑
        - 主线系相邻 lanelet 邻接关系
        - 合流拓扑: ramp B→C ↔ right_branch
          (检测共享 midline way, 建立 adjacentLeft/adjacentRight/succeeding/preceding)
      Phase 6a: DP 简化所有 segments
      Phase 6b: taper 闭合
      Phase 6b2: 匝道端点自动连接 (8步算法):
        Step A: 拼接 rb 右边界完整点序列
        Step B: 检测方向突变点 (正向/反向扫描)
        Step C: 投影点计算 (用于 rb.right 切割位置)
        Step D: 获取匝道侧合流线 (ramp B→C 原始左边界)
        Step E: 取平均得到中间线
        Step F: 重切 rb 右边界为 3~4 段 (road_border→solid→dashed→road_border)
        Step G: 端点连接 (A→B.left[-1]=mid_start, B→C.right[-1]=mid_end)
        Step H: 匝道右边界纵向对齐
      Phase 6c: 全局点池注册
      Phase 7: 构建 Linestring (way)
      Phase 8: 构建 Lanelet (relation) + 拓扑

    write_osm(output_path)
      作用: 输出 Lanelet2 .osm 文件

    write_summary(output_path)
      作用: 输出地图摘要信息 JSON

    overlay_on_image(base_image_path, output_path)
      作用: 将 Lanelet2 边界线叠加到底图上

    run(json_path, output_dir, base_image_path)
      作用: 一键运行: 加载 → 构建 → 输出

    内部方法:
      _convert_coords()
      _assign_shared_boundaries()
      _split_mixed_boundaries()
      _do_split_mixed(pts_m, pts_px, type_segments, source)
      _resolve_merge_topology()
      _simplify_all_segments()
      _apply_taper_closure()
      _auto_connect_ramp_endpoints()  # 8步匝道连接算法
      _register_point_pool()
      _build_linestrings()
      _build_lanelets()

  调用关系:
    Lanelet2Builder → PointPool (点去重)
                 → douglas_peucker (线简化)
                 → xml.etree.ElementTree (XML 输出)

  调用关系:
    Lanelet2Builder → PointPool (点去重)
                   → douglas_peucker (线简化)
                   → xml.etree.ElementTree (XML 输出)


--------------------------------------------------------------------------------
文件 13: src/map/step05_point_density_standardize.py — 点密度标准化 + 中心线生成
--------------------------------------------------------------------------------

功能:
  1. 解析 OSM XML → nodes, ways, relations
  2. 建立 way → relation 映射
  3. 为每条 Way 确定区域类别和最大目标间距
  4. 自适应重采样 (基于局部曲率)
  5. 生成中心线 (首尾连接, 支持拓扑排序)
  6. 检测并处理三角区 (gore area)
  7. 合并匝道三段中心线为一条完整中心线
  8. 输出标准化 OSM 和可视化

目标间距规则 (按优先级):
  - 三角区边界: 0.5m (gore_boundary)
  - taper 段边界: 1.5m
  - 中间线共享 Way: 1.5m (midline)
  - 虚拟边界: 2.0m (virtual)
  - 弯曲段 (R<250m): min(5.0, sqrt(0.4*R))
  - 直线段 (R>=250m): 5.0m (default_max)

常量:
  CURVATURE_RADIUS_THRESHOLD = 250.0  # 曲率半径阈值 (米)
  CHORD_DEVIATION_THRESHOLD = 0.05    # 弦偏差阈值 (米)
  TARGET_SPACING = {gore_boundary: 0.5, taper: 1.5, midline: 1.5, virtual: 2.0, default_max: 5.0}
  CENTERLINE_SAMPLING_INTERVAL = 1.0  # 中心线采样间距 (米)

函数:
  calculate_curvature_radius(p1, p2, p3)
    作用: 三点法计算曲率半径 (外接圆半径 R = abc / 4S)
    输入: 三个连续点 (x, y)
    输出: 曲率半径 (米), 共线返回 inf

  calculate_local_curvature_radius(points, idx)
    作用: 计算某点处的局部曲率半径 (滑动窗口, 前后各一点)
    输入: 点序列, 当前点索引
    输出: 曲率半径 (米)

  calculate_arc_length(points)
    作用: 计算累积弧长
    输入: 点序列
    输出: 累积弧长列表

  interpolate_point(points, arc_lengths, target_arc)
    作用: 在指定弧长位置线性插值得到新点
    输入: 点序列, 弧长列表, 目标弧长
    输出: 插值点 (x, y)

  calculate_adaptive_step(curvature_radius, max_step)
    作用: 根据曲率半径计算自适应采样步长
    输入: 曲率半径, 最大步长
    输出: 采样步长 (米)
    关键逻辑: step = min(max_step, sqrt(0.4*R)), 同时保证弦偏差 <= 0.05m

  adaptive_resample(points, max_target_spacing, way_id)
    作用: 自适应重采样 (保留首尾端点)
    输入: 原始点序列, 最大目标间距, Way ID
    输出: 重采样后的点序列

  determine_way_target_spacing(way_id, way_tags, ...)
    作用: 确定 Way 的目标间距 (按优先级判断区域类别)
    输出: 目标间距 (米)

  detect_gore_areas(osm_data)
    作用: 检测三角区 (人字形导流区)
    识别条件: type=line_thin + subtype=solid, 两条 Way 首尾共享
    输出: gore_areas 列表 [{way_ids, node_ids}]

  generate_centerline(left_points, right_points, interval)
    作用: 从左右边界生成中心线
    关键逻辑: 按弧长比例插值左右边界, 取中点
    输出: 中心线点序列

  interpolate_by_t(points, arc_lengths, t)
    作用: 按参数 t (0~1) 插值
    输出: 插值点 (x, y)

  standardize_point_density(input_path, output_dir, base_image_path, gsd_m)
    作用: 点密度标准化主入口 (外部调用)

类:
  OSMData
    作用: OSM 数据结构

    属性:
      self.nodes              - dict {id: (x, y)}
      self.ways               - dict {id: {point_refs, tags}}
      self.relations          - dict {id: {members, tags}}
      self.way_to_relations   - dict {way_id: [rel_id]}

    parse(osm_path)
      作用: 解析 OSM 文件 (读取 local_x/local_y 坐标)

    _build_way_to_relation_map()
      作用: 建立 way → relation 映射

    get_way_points(way_id)
      作用: 获取 Way 的点坐标序列

    get_relation_way_ids(rid, role)
      作用: 获取 Relation 中指定 role 的 way IDs

  PointDensityStandardizer
    作用: 点密度标准化处理器

    __init__()
      属性:
        self.osm_data            - OSMData 实例
        self.gore_areas          - 三角区列表
        self.new_nodes           - 新节点字典
        self.new_ways            - 新 Way 字典
        self.new_relations       - 新 Relation 字典
        self.centerlines         - 中心线字典 {rel_id: points}
        self._next_node_id       - 新节点 ID 分配器 (负数递减)
        self._next_way_id        - 新 Way ID 分配器 (负数递减)
        self._centerline_way_map - 中心线 Way 映射 {rel_id: way_id}

    load(osm_path)
      作用: 加载 OSM 文件, 初始化 ID 分配器

    detect_gore_areas()
      作用: 检测三角区

    standardize_ways()
      作用: 标准化所有 Way 的点密度
      关键逻辑:
        - 三角区边界: 不重采样, 保持原始点
        - 其他 Way: 自适应重采样 (基于曲率)

    generate_centerlines()
      作用: 为每个 Lanelet 生成中心线, 确保首尾连接
      关键逻辑:
        1. 建立相邻关系映射 (succeeding/preceding)
        2. 计算边界中心点 (左右边界起/终点的平均值)
        3. 按拓扑顺序处理 (先处理无前驱的, 沿 succeeding 链)
        4. 三角区边界: 排除折角, 只取直线部分
        5. 强制首尾端点使用共享的边界中心点
        6. 合并匝道三段中心线 (start→A + A→B + B→C) 为一条完整中心线

    _merge_ramp_centerlines()
      作用: 合并匝道三段中心线为一条完整中心线
      关键逻辑: 按 segment_range 排序 (start→A, A→B, B→C), 拼接去重

    _extract_straight_portion(way)
      作用: 从三角区边界 Way 中提取直线部分 (排除折角)
      关键逻辑: 检测方向突变 (角度 > 30°), 返回折角之后的点

    create_gore_areas()
      作用: 创建三角区 Area (type=area, subtype=gore, access=no)

    copy_relations()
      作用: 复制原有 relations, 添加中心线成员 (role=centerline)

    write_osm(output_path)
      作用: 输出标准化 OSM 文件 (含 lat/lon 转换)

    generate_overlay(osm_path, base_image_path, output_path, gsd_m)
      作用: 生成可视化叠加图 (way 按类型着色)
      颜色方案:
        实线 (line_thin/solid): 红色
        虚线 (line_thin/dashed): 黄色
        路缘 (curbstone/high): 蓝色
        虚拟 (virtual): 灰色
        中心线 (centerline): 绿色

    run(input_path, output_dir, base_image_path, gsd_m)
      作用: 一键运行完整流程 (Phase 1~8)
      流程:
        Phase 1: 加载 OSM
        Phase 2: 检测三角区
        Phase 3: Way 点密度标准化
        Phase 4: 中心线生成 (首尾连接)
        Phase 5: 创建三角区 Area
        Phase 6: 复制 Relations + 添加中心线
        Phase 7: 输出标准化 OSM
        Phase 8: 生成叠加图

    内部方法:
      _alloc_node_id() / _alloc_way_id()
      _get_way_ids_by_role(rel, role)
      _get_way_endpoint(way_id, endpoint)

  CLI 入口:
    python src/map/step05_point_density_standardize.py
      --input   输入 OSM 文件路径 (默认 outputs/map/lanelet2/lanelet2_map.osm)
      --output  输出目录 (默认 outputs/map/lanelet2)
      --base-image  叠加可视化的底图路径
      --gsd     地面采样距离 (默认 0.0269)

  调用关系:
    PointDensityStandardizer → OSMData (OSM 解析)
                            → calculate_curvature_radius (曲率计算)
                            → adaptive_resample (自适应重采样)
                            → generate_centerline (中心线生成)
                            → detect_gore_areas (三角区检测)
                            → xml.etree.ElementTree (XML 输出)
                            → xml.dom.minidom (格式化 XML)


================================================================================
文件 14: src/vedio/__init__.py — 视频管线模块概述
================================================================================

模块文档字符串:
  无人机悬停视频帧 → 正射图自动配准 + 车辆轨迹提取 + 交通分析

  模块结构:
    phase0_preprocess      — FFmpeg 解码 + 相机内参适配 + 畸变校正
    phase1_level1_gps      — SRT 解析 + GPS 粗对齐 + 正射图裁剪
    phase1_level2_match    — LoFTR 稠密匹配 + MAGSAC++ 精对齐
    phase1_level3_chamfer  — 标线几何 + Chamfer Distance 精细化
    phase2_stabilize       — AKAZE 逐帧稳定 + 锚帧链
    phase3_detect_track    — YOLOv8 + 背景建模 + ByteTrack 跟踪
    phase4_transform       — 坐标变换链 + Frenet 投影 + S-G 平滑
    phase5_analysis        — TTC/PET/间隙接受/通行能力/热力图


--------------------------------------------------------------------------------
文件 15: src/vedio/phase_minus1_road_roi.py — 道路 ROI 掩膜生成 (Phase -1)
--------------------------------------------------------------------------------

作用: 在 phase0 之前运行, 基于 LSD 线段检测生成道路 ROI 掩膜,
      用于遮盖视频帧中的无效区域 (建筑、停车场、植被等)

处理流程:
  1. 正射图 LSD → 长度加权角度直方图 → θ_ortho (道路主方向)
  2. θ_video = θ_ortho - coarse_rotation_deg
  3. 视频帧 LSD → 三重过滤 (长度+角度+横向) → 道路线段
  4. 画线 + 大核膨胀 + 最大连通域 → ROI 掩膜
  5. 覆盖率校验 + HSV 回退 → 最终掩膜

函数:
  detect_road_direction_ortho(ortho_path, downsample_factor=4)
    作用: 从正射图有效区域做 LSD, 通过长度加权角度直方图确定道路主方向
    输入: 正射图路径, 降采样倍数
    输出: theta_ortho (度, [0, 180))

  extract_sample_frames(video_path, sample_positions, expected_resolution)
    作用: 从视频中按比例位置提取采样帧
    输入: 视频路径, 采样位置列表 (如 [0.1, 0.25, 0.5, 0.75, 0.9])
    输出: 帧列表

  detect_lines_lsd(frame_gray)
    作用: LSD 线段检测
    输入: 灰度图
    输出: 线段列表 [(x1,y1,x2,y2,length,angle), ...]

  detect_road_direction_video(frame_gray, min_length=30)
    作用: 从视频帧 LSD 线段中确定道路方向
    输入: 灰度图, 最小线段长度
    输出: 道路角度 (度)

  filter_road_lines(lines, road_angle_deg, min_length, angle_tol, ...)
    作用: 三重过滤 — 长度阈值 + 角度容差 + 横向位置
    输入: 线段列表, 道路方向角, 各阈值参数
    输出: 过滤后线段列表

  generate_roi_mask(lines, frame_shape, line_thickness, dilate_factor)
    作用: 从过滤后线段生成 ROI 掩膜
    关键逻辑: 画线 → 大核膨胀 → 最大连通域

  validate_and_fix_roi_mask(mask, frame_bgr, road_angle, lines_gray, ...)
    作用: 校验 ROI 掩膜覆盖率, 必要时用 HSV 方法回退
    输入: 掩膜, 原始帧, 道路角度, 灰度图
    输出: 修复后的掩膜

  create_road_mask_hsv_local(image)
    作用: HSV 颜色空间局部道路区域检测 (回退方案)

  aggregate_masks_from_samples(masks_list)
    作用: 聚合多采样帧的掩膜 (逐像素投票)

  find_road_yband_by_density(filtered_lines, frame_h, ...)
    作用: 基于线段密度剖面确定道路纵向 (Y) 范围
    输入: 过滤后线段, 帧高
    输出: (y_lo, y_hi, density_profile)

  clip_mask_by_density(mask, filtered_lines, margin_ratio)
    作用: 根据密度剖面裁剪掩膜纵向范围

  save_density_profile(profile, y_lo, y_hi, bin_height, frame_h, output_path)
    作用: 保存密度剖面数据 (调试用)

  save_debug_images(output_dir, ...)
    作用: 保存调试可视化图

  process_single_video(video_path, stem, ortho_path, theta_ortho, ...)
    作用: 单视频完整 ROI 处理流程

  load_config(config_path)
    作用: 加载 YAML 配置

  main()
    作用: CLI 入口
    参数: --config, --video

CLI 用法:
  python src/vedio/phase_minus1_road_roi.py \
      --config configs/video_pipeline.yaml \
      [--video data/vedio/DJI_0980.MP4]


--------------------------------------------------------------------------------
文件 16: src/vedio/phase0_preprocess.py — FFmpeg 解码 + 畸变校正 (Phase 0)
--------------------------------------------------------------------------------

作用: 将 MP4 视频解码为帧序列, 并用 Pix4D 标定参数做相机畸变校正

函数:
  decode_video_ffmpeg(video_path, output_dir, fmt='png')
    作用: FFmpeg 硬件加速解码 MP4 → 帧图片序列
    输入: 视频路径, 输出目录, 格式 (jpg/png)
    输出: 帧文件列表

  get_video_intrinsics(resolution, photo_params, altitude)
    作用: 从照片模式标定参数推算视频模式相机内参
    输入: 分辨率 ("4K"/"5.1K"), 标定参数字典, 飞行高度
    输出: dict {K, dist_coeffs, image_size, gsd_video}

  build_undistort_map(K, dist_coeffs, image_size, alpha=0)
    作用: 构建畸变校正映射 (initUndistortRectifyMap)
    输入: 内参矩阵, 畸变系数, 图像尺寸, 裁剪参数
    输出: (map1, map2)

  undistort_frame(frame, map1, map2)
    作用: 单帧畸变校正 (remap)

  batch_undistort(frames_dir, K, dist_coeffs, image_size, ...)
    作用: 多进程批量畸变校正
    关键逻辑: 进程池 + 共享 undistort_map (避免重复计算)

  scan_video_dir(video_dir)
    作用: 扫描视频目录, 匹配 MP4+SRT 对
    输出: [(video_path, srt_path, stem), ...]

  apply_roi_mask_to_frames(frames_dir, roi_mask_path)
    作用: 将 ROI 掩膜应用到已去畸变帧 (多进程)
    关键逻辑: 黑色区域像素置零, 保留 ROI 内道路区域

  process_single_video(video_path, srt_path, stem, frames_dir, undistorted_dir, ...)
    作用: 单视频完整预处理流程 (解码 → 去畸变 → 掩膜)

CLI 用法:
  python src/vedio/phase0_preprocess.py --config configs/video_pipeline.yaml


--------------------------------------------------------------------------------
文件 17: src/vedio/phase1_level1_gps.py — GPS 粗对齐 (Phase 1 Level 1)
--------------------------------------------------------------------------------

作用: 解析 DJI SRT 副标题获取 GPS/IMU, 计算粗对齐单应矩阵 H_coarse

函数:
  parse_srt(srt_path)
    作用: 解析 DJI SRT 文件, 提取 GPS 坐标 + 云台角度 + 相对高度
    输入: SRT 文件路径
    输出: list of dict {frame_idx, lat, lon, rel_alt, gb_yaw, gb_pitch, ...}

  gps_to_utm(lat, lon, target_crs)
    作用: GPS 经纬度 → UTM 坐标
    输入: lat, lon, 目标 CRS
    输出: (easting, northing, crs)

  read_ortho_metadata(ortho_path)
    作用: 读取正射图 GeoTIFF 元数据
    输入: 正射图路径
    输出: dict {transform, crs, gsd, shape, ...}

  compute_h_coarse(gps_utm, altitude, gb_yaw_rad, video_size, ortho_transform)
    作用: 从 GPS + IMU 计算粗对齐单应矩阵
    关键逻辑:
      - 飞行高度 + 内参 → GSD_video
      - 云台 yaw → 旋转
      - GPS UTM → 平移
      - 正射图仿射变换 → 组合 H_coarse

  crop_and_resample_ortho(ortho_path, H_coarse, video_size, gsd_video, ...)
    作用: 裁剪正射图对应区域并重采样到视频分辨率
    输入: 正射图路径, H_coarse, 视频尺寸, GSD
    输出: dict {ortho_crop, crop_offset, crop_scale, ...}

  run_level1(srt_path, ortho_path, video_resolution, altitude, config)
    作用: Level 1 完整流程 (SRT解析 → H_coarse → 正射图裁剪)
    输入: SRT路径, 正射图路径, 分辨率, 高度, 配置
    输出: dict {H_coarse, ortho_crop, crop_offset, crop_scale, ref_frame, ...}

  load_config(config_path)
    作用: 加载 YAML 配置


--------------------------------------------------------------------------------
文件 18: src/vedio/phase1_level1_batch.py — 批量 GPS 粗对齐 (Phase 1)
--------------------------------------------------------------------------------

作用: 自动匹配 MP4-SRT 对, 逐个运行 GPS 粗对齐, 保存结果

函数:
  extract_ref_frame(mp4_path, frame_idx, save_path, save_dir)
    作用: 优先从 undistorted 目录获取已掩码帧, 不存在时回退到从 MP4 抽取
    输入: MP4路径, 帧号 (1-based), 保存路径, 输出根目录
    输出: 帧图像

  main()
    作用: CLI 入口 — 批量处理
    关键逻辑:
      1. 扫描目录匹配 MP4+SRT 对
      2. 逐个调用 run_level1
      3. 保存 H_coarse.npy + ortho_crop.png + crop_params.npz + ortho_transform.npy
      4. 抽取参考帧 (优先已去畸变帧)

CLI 用法:
  python src/vedio/phase1_level1_batch.py \
      --srt-dir data/vedio \
      --ortho data/orthomosaic_utm.tif \
      --save-dir outputs/vedio


--------------------------------------------------------------------------------
文件 19: src/vedio/phase1_level2_match.py — LoFTR 精对齐 (Phase 1 Level 2)
--------------------------------------------------------------------------------

作用: LoFTR 稠密匹配 + MAGSAC++ 鲁棒估计, 实现视频帧与正射图精对齐

关键算法:
  LoFTR (Local Feature Transformer): 无检测器的稠密特征匹配
  MAGSAC++: 基于局部尺度一致性的鲁棒单应估计
  分块匹配: 大图自动切分, 支持 CLAHE 预处理 + 重叠融合
  旋转搜索: 多角度搜索最优对齐 (±5°, 步长1°)

函数:

  --- 图像预处理 ---
  normalize_appearance(image, mode='gradient', clahe_clip_limit, ...)
    作用: 归一化图像外观 (梯度/CLAHE/原始), 增强匹配鲁棒性

  prepare_loftr_input(image, max_dim, mode, ...)
    作用: 将图像转换为 LoFTR 输入张量 (预处理 + 转 tensor)

  --- LoFTR 匹配 ---
  _get_loftr_model(device='cuda')
    作用: 懒加载 LoFTR 模型 (带缓存, 首次调用时加载)

  run_loftr(img0_tensor, img1_tensor, confidence_threshold, ...)
    作用: 运行 LoFTR 稠密匹配
    输入: 两张图像张量
    输出: dict {pts0, pts1, confidences, n_matches}

  --- 旋转搜索 ---
  search_best_rotation(ref_img_bgr, ortho_img_bgr, center_angle, ...)
    作用: 多角度旋转搜索最优对齐
    关键逻辑: 遍历角度范围, 每个角度做 LoFTR 匹配, 选最优

  --- 分块匹配 ---
  _tile_ref_frame(ref_img_bgr, ortho_img_bgr, max_dim, mode, ...)
    作用: 分块处理大图 (切分+独立匹配+融合)
    关键逻辑: 按 tile_overlap 重叠切分, 分别匹配后合并

  match_with_tiling(ref_img_bgr, ortho_img_bgr, max_dim, mode, ...)
    作用: 带分块的完整匹配流程
    输出: dict {pts0, pts1, confidences, n_matches, n_tiles}

  --- 空间分布检查 ---
  check_spatial_distribution(pts, image_size, grid, min_grid_coverage)
    作用: 检查匹配点是否均匀分布在图像上
    输入: 匹配点, 图像尺寸, 网格大小, 最少覆盖格数
    输出: dict {coverage_ratio, grid_mask, is_good}

  --- 单应估计 ---
  estimate_homography_magsac(pts0, pts1, reproj_thresh, ...)
    作用: MAGSAC++ 估计单应矩阵
    输入: 两组匹配点
    输出: dict {H, inlier_mask, n_inliers, inlier_ratio}

  map_h_to_full_ortho(H_half, crop_offset, crop_scale, video_ds_factor, ...)
    作用: 将裁剪空间下的 H 映射回完整正射图坐标

  --- 辅助函数 ---
  rotate_image(image, angle_deg)
    作用: 图像旋转 (保持中心, 填充黑色)

  crop_to_content(image, black_thresh, pad_pixels)
    作用: 裁剪图像到有效内容区域

  create_road_mask_hsv(image, downsample_factor)
    作用: HSV 颜色空间道路区域掩膜

  --- 主入口 ---
  run_level2(ref_frame_path, ortho_crop, crop_offset, crop_scale, video_resolution, config)
    作用: Level 2 完整流程
    流程:
      1. 加载参考帧 + 正射图裁剪
      2. CLAHE 预处理
      3. 分块 LoFTR 匹配
      4. MAGSAC++ 估计 H
      5. 空间分布检查
      6. (可选) 旋转搜索
      7. 映射回完整正射图坐标
    输出: dict {H_ref_to_ortho, n_inliers, inlier_ratio, ...}

  warp_ref_to_crop_space(ref_frame, ortho_crop, H_coarse, crop_offset, ...)
    作用: 用 H_coarse 预 warp 参考帧到裁剪空间 (GSD 归一化)

  compute_overlap_crop(img_a, img_b, black_thresh, pad_pixels)
    作用: 计算两幅预对齐图像的有效重叠区域

  match_with_opencv_features(img_a, img_b, max_features, ...)
    作用: OpenCV SIFT/ORB + RANSAC 回退匹配 (LoFTR 不可用时)

  run_level2_gps(ref_frame_path, ortho_crop, H_coarse, ...)
    作用: GPS 模式下的 Level 2 (用 H_coarse 预 warp + LoFTR 精调)

CLI 用法:
  python src/vedio/phase1_level2_match.py --config configs/video_pipeline.yaml


--------------------------------------------------------------------------------
文件 20: src/vedio/phase1_level3_chamfer.py — 标线几何精细化 (Phase 1 Level 3)
--------------------------------------------------------------------------------

作用: 利用 Lanelet2 地图标线 + Chamfer Distance 优化单应矩阵

函数:
  detect_lane_markings(frame_gray, method='threshold', config)
    作用: 从参考帧中检测道路标线
    输入: 灰度帧, 方法 (threshold/sam2)
    输出: 标线二值掩膜

  _skeletonize(binary_mask)
    作用: 形态学骨架化

  compute_distance_map(skeleton)
    作用: 距离变换 (标线骨架 → 距离图)

  extract_lanelet2_lines(map_path, origin_lat, origin_lon)
    作用: 从 Lanelet2 .osm 地图提取线段坐标
    输入: 地图路径, 原点经纬度
    输出: 线段列表 [(p1_utm, p2_utm), ...]

  _parse_osm_xml(map_path)
    作用: OSM XML 解析 (lanelet2 API 不可用时的回退)

  utm_to_ortho_pixel(utm_x, utm_y, ortho_transform)
    作用: UTM 坐标 → 正射图像素坐标

  sample_points_on_segment(p1, p2, spacing)
    作用: 沿线段均匀采样点

  _params_to_matrix(h_params)
    作用: 8参数向量 → 3×3 单应矩阵

  _matrix_to_params(H)
    作用: 3×3 单应矩阵 → 8参数向量

  _huber(r, delta)
    作用: Huber 鲁棒损失函数

  chamfer_residuals(h_params, map_lines_ortho, dist_map, image_size)
    作用: Chamfer Distance 残差 (用于 scipy.optimize)
    关键逻辑: 对每条 Lanelet2 线段采样点, 变换后查距离图, 计算 Huber 残差

  optimize_homography_chamfer(H_init, map_lines_ortho, dist_map, image_size, config)
    作用: scipy.optimize.least_squares 优化单应矩阵
    输入: 初始 H, 地图线段 (像素), 距离图, 图像尺寸
    输出: dict {H_optimized, initial_error, final_error, n_points, ...}

  run_level3(H_ref_to_ortho_full, ref_frame_path, lanelet2_path, ortho_transform, config)
    作用: Level 3 完整流程
    流程:
      1. 检测参考帧标线
      2. 骨架化 + 距离变换
      3. 解析 Lanelet2 地图线段
      4. 坐标转换到正射图像素
      5. Chamfer Distance 优化
    输出: dict {H_refined, n_map_lines, initial_error, final_error, ...}

CLI 用法:
  python src/vedio/phase1_level3_chamfer.py --config configs/video_pipeline.yaml


--------------------------------------------------------------------------------
文件 21: src/vedio/phase2_stabilize.py — AKAZE 逐帧稳定 (Phase 2)
--------------------------------------------------------------------------------

作用: 以参考帧为基准, 使用 AKAZE 特征逐帧对齐, 构建锚帧链

核心策略 — 锚帧链:
  每隔 anchor_interval 帧设一个锚帧, 锚帧之间链式传递
  避免长序列累积漂移, 同时保持时序连续性

函数:
  extract_akaze_features(frame_gray, downsample_factor=2)
    作用: 提取 AKAZE 特征点和描述子
    输入: 灰度帧, 降采样因子
    输出: dict {keypoints, descriptors, kpts_xy}

  align_frame_to_ref(frame_gray, ref_feats, downsample_factor, ...)
    作用: 单帧对齐到参考帧 (AKAZE 匹配 + RANSAC)
    输入: 当前帧, 参考帧特征, RANSAC 参数
    输出: dict {H, n_good, n_inliers, inlier_ratio, success}

  build_anchor_chain(frames_dir, ref_frame_idx, interval=300)
    作用: 构建锚帧链
    关键逻辑:
      - 以 ref_frame 为锚帧0
      - 每隔 interval 帧添加新锚帧
      - 每个锚帧提取 AKAZE 特征并缓存
    输出: list of {frame_idx, features}

  stabilize_all_frames(frames_dir, ref_frame_idx, H_ref_to_ortho, ...)
    作用: 完整逐帧稳定流程
    流程:
      1. 构建锚帧链
      2. 遍历每帧, 找到最近的锚帧
      3. AKAZE 对齐到锚帧
      4. 链式组合 H_anchor_to_ortho × H_frame_to_anchor
      5. 质量标记 (连续失败计数)
    输出: dict {transforms, n_total, n_success, n_fail, quality_flags}

  save_transforms(transforms_data, output_path)
    作用: 保存变换序列到 JSON

  load_transforms(output_path)
    作用: 从 JSON 加载变换序列

CLI 用法:
  python src/vedio/phase2_stabilize.py --config configs/video_pipeline.yaml


--------------------------------------------------------------------------------
文件 22: src/vedio/phase2_eval_ncc.py — NCC 匹配精度评价 (Phase 2 评价)
--------------------------------------------------------------------------------

作用: 在正射图裁剪区块上自动选取高纹理 patch, 对每帧 warp 后计算 NCC,
      得到亚像素级偏移量, 检测并补偿系统偏差

函数:

  --- Patch 选取 ---
  select_patches(ortho_crop, grid=(5,5), patch_size=64, min_std=15.0, margin=10)
    作用: 在 ortho_crop 上按网格自动选取高纹理 patch
    输入: 正射图裁剪区块, 采样网格, patch 大小, 最小标准差
    输出: list of dict {patch_img, center_x, center_y, std}

  --- NCC 计算 ---
  compute_ncc_offset(warped_gray, patch_img, expected_x, expected_y, search_radius=10)
    作用: 在 warp 后图像上计算 NCC 偏移量
    关键逻辑: cv2.matchTemplate (TM_CCOEFF_NORMED) + 亚像素精化
    输出: dict {offset_x, offset_y, ncc_peak} 或 None

  _subpixel_refine(ncc_map, peak_x, peak_y)
    作用: 在 NCC 峰值周围 3×3 邻域拟合二次曲面, 返回亚像素偏移

  --- 单帧评价 ---
  evaluate_frame(frame_gray, H_frame_to_crop, ortho_crop_gray, patches, search_radius)
    作用: 评价单帧的 NCC 对齐精度
    输出: dict {mean_offset, median_offset, max_offset, n_valid, total}

  --- 系统偏差检测 ---
  detect_systematic_bias(frame_results, threshold=2.0)
    作用: 检测逐帧匹配中的系统性偏差
    关键逻辑: 统计所有 patch 偏移的中位数方向, 若超过阈值则认为存在系统偏差
    输出: dict {has_bias, bias_x, bias_y, magnitude, direction, ...}

  compensate_and_reevaluate(frames_dir, transforms, ortho_crop, ...)
    作用: 自动补偿系统偏差并重新评价
    流程:
      1. 检测系统偏差
      2. 将偏差量添加到每帧变换矩阵
      3. 重新评价 NCC
    输出: dict {original_results, compensated_results, bias_info}

  --- 批量评价 ---
  evaluate_all_frames(frames_dir, transforms, ortho_crop, ...)
    作用: 评价所有帧的 NCC 精度 (支持多进程)
    输出: dict {frame_results, summary}

  --- 输出 ---
  save_report(results, output_path)
    作用: 保存 NCC 评价报告 JSON

  save_debug_image(ortho_crop, patches, frame_results, output_path, ...)
    作用: 保存 NCC 调试可视化图

CLI 用法:
  python src/vedio/phase2_eval_ncc.py --video-name DJI_0980 --sample-step 30 --save-debug


--------------------------------------------------------------------------------
文件 23: src/vedio/phase3_detect_track.py — YOLOv8 + ByteTrack 车辆跟踪 (Phase 3)
--------------------------------------------------------------------------------

作用: YOLOv8 目标检测 + 背景建模 + ByteTrack 多目标跟踪

检测策略 — 双模态融合:
  1. YOLOv8: VisDrone 微调权重 (俯视角车辆检测)
     回退: COCO 预训练权重
  2. 背景建模: 分块中值背景 + 前景差分
  3. IoU 融合: 合并两种检测的检测结果

跟踪器: ByteTrack (低阈值二次匹配策略, 适合俯视角小目标)

函数:

  --- 背景建模 ---
  build_background_model(frames_dir, sample_interval=30, n_blocks=4, ...)
    作用: 内存高效分块中值背景建模 (4×4 网格)
    输入: 帧目录, 采样间隔, 分块数
    输出: 背景图像 (H, W, 3)

  extract_foreground_blobs(frame, background, diff_thresh=30, min_area=100, ...)
    作用: 背景减除提取前景 blob
    输出: list of {bbox, area, confidence}

  --- YOLO 检测 ---
  _resolve_yolo_model(model_path)
    作用: 解析 YOLO 模型路径 (自动下载 VisDrone 权重)

  run_yolo_detection(frame, model_path, conf_thresh, iou_thresh, classes)
    作用: YOLOv8 目标检测
    输入: 帧, 模型路径, 置信度阈值, IoU 阈值, 类别过滤
    输出: list of {bbox, confidence, class_id}

  --- 融合 ---
  compute_iou(box1, box2)
    作用: 计算两个 bounding box 的 IoU

  fuse_detections(blobs, yolo_dets, iou_thresh=0.3)
    作用: 融合背景减除 blob 和 YOLO 检测结果
    关键逻辑: IoU > 阈值的保留 YOLO (更精确), 否则合并

  --- 跟踪 ---
  init_tracker(tracker_type='bytetrack', track_thresh, track_buffer, ...)
    作用: 构建 ByteTrack 配置
    输出: tracker_config dict

  _tracker_config_to_yaml(tracker_config)
    作用: 将跟踪配置写入临时 YAML (带缓存)

  run_yolo_tracking(frame, model_path, tracker_config, ...)
    作用: YOLOv8 + ByteTrack 联合检测+跟踪
    输出: list of {bbox, track_id, confidence, class_id}

  --- 完整流程 ---
  process_video_detection(frames_dir, background, yolo_model_path, tracker_config, ...)
    作用: 完整检测+跟踪流程
    流程:
      1. 遍历每帧
      2. YOLO 检测 + 背景减除
      3. 融合检测结果
      4. ByteTrack 跟踪
      5. 记录轨迹 {frame_idx, track_id, bbox, class_id, confidence}
    输出: list of detection dicts

CLI 用法:
  python src/vedio/phase3_detect_track.py --config configs/video_pipeline.yaml


--------------------------------------------------------------------------------
文件 24: src/vedio/phase4_transform.py — 坐标变换 + Frenet 投影 (Phase 4)
--------------------------------------------------------------------------------

作用: 像素轨迹 → UTM 坐标 → Frenet 坐标 + Savitzky-Golay 平滑

函数:

  --- 坐标变换 ---
  pixel_to_utm(px, py, H_frame_to_ortho, geo_transform)
    作用: 单点像素 → UTM 坐标
    关键逻辑: H × [px, py, 1]ᵀ → 正射图像素 → UTM

  batch_pixel_to_utm(px_coords, py_coords, H_frame_to_ortho, geo_transform)
    作用: 向量化批量像素 → UTM 转换

  --- Lanelet2 地图 ---
  load_lanelet2_map(map_path, origin_lat, origin_lon)
    作用: 加载 Lanelet2 地图 (优先 lanelet2 API, 回退 OSM XML 解析)

  _parse_osm_map(map_path)
    作用: OSM XML 解析 Lanelet2 线串和 lanelet

  find_nearest_lanelet(E, N, lanelet_map, centerlines_cache, max_dist)
    作用: 查找最近车道 (带缓存中心线)
    输出: dict {lanelet_id, s, d, centerline_point, ...}

  --- Frenet 投影 ---
  densify_centerline(points, max_spacing=0.5)
    作用: 中心线插值加密 (确保点间距 ≤ max_spacing)

  project_to_frenet(E, N, centerline_points)
    作用: UTM 坐标 → Frenet 坐标 (s=纵向距离, d=横向偏移)
    关键逻辑: 最近点查找 + 符号判断 (左正右负)

  --- 平滑 ---
  smooth_trajectories(trajectories, window_pos, window_vel, window_acc, polyorder, fps)
    作用: Savitzky-Golay 多项式平滑 (位置/速度/加速度)
    关键逻辑:
      - 位置: 直接平滑
      - 速度: 对平滑位置求一阶导
      - 加速度: 对平滑位置求二阶导

  --- 主入口 ---
  transform_trajectories(pixel_trajectories, frame_transforms, H_ref_to_ortho, ...)
    作用: 完整变换流程
    流程:
      1. 像素 → UTM (逐帧 H_frame_to_ortho)
      2. 加载 Lanelet2 地图
      3. Frenet 投影
      4. S-G 平滑
    输出: dict {trajectories, fps, n_tracks, ...}

CLI 用法:
  python src/vedio/phase4_transform.py --config configs/video_pipeline.yaml


--------------------------------------------------------------------------------
文件 25: src/vedio/phase5_analysis.py — 交通冲突分析 (Phase 5)
--------------------------------------------------------------------------------

作用: 基于 Frenet 轨迹的交通冲突分析: TTC/PET/间隙接受/通行能力/速度热力图

冲突严重性分级:
  严重 (severe) / 中等 (moderate) / 轻微 (minor) / 安全 (safe)

函数:

  --- 辅助 ---
  _severity(value, thresholds)
    作用: 根据 阈值 判定严重性等级
  _group_by_frame(trajectories)
    作用: 按 帧索引 分组
  _group_by_track(trajectories)
    作用: 按 track_id 分组并按 帧排序

  --- TTC (碰撞时间) ---
  compute_ttc_longitudinal(trajectories, vehicle_length=4.5, thresholds)
    作用: 纵向 TTC (跟车场景)
    关键逻辑: 同一车道内前后车距离 / 相对速度
    输出: list of {frame, track_id, ttc, severity, ...}

  compute_ttc_2d(trajectories, safety_dist=3.0, horizon=5.0, fps=30)
    作用: 二维 TTC (合流轨迹交叉场景)
    关键逻辑: 预测轨迹交叉点, 计算到达时间差

  --- PET (后侵占时间) ---
  compute_pet(trajectories, conflict_zones, fps, thresholds)
    作用: 后侵占时间 (冲突区域占用时间差)
    输入: 轨迹, 冲突区域定义, FPS
    输出: list of {frame, track_pair, pet, severity, ...}

  --- 合流分析 ---
  identify_merge_events(trajectories, merge_lane_ids, main_lane_ids, merge_s_range)
    作用: 识别匝道合流事件
    输出: list of {track_id, merge_frame, merge_s, ...}

  analyze_gap_acceptance(merge_events, max_gap=10.0, n_bins=20)
    作用: 间隙接受分析 (合流车辆接受/拒绝的间隙分布)
    输出: dict {accepted_gaps, rejected_gaps, histogram, critical_gap}

  --- 通行能力 ---
  compute_flow_rate(trajectories, s_section, duration_sec, lane_id, fps)
    作用: 虚拟检测器计算流量 (辆/小时)
    输出: dict {flow_rate_veh_hr, count, ...}

  --- 速度热力图 ---
  build_speed_heatmap(trajectories, s_range, d_range, s_bin, d_bin, speed_unit)
    作用: 构建 Frenet 空间速度热力图
    输出: dict {heatmap, s_edges, d_edges, ...}

  --- 主入口 ---
  run_full_analysis(trajectories, config)
    作用: 运行完整交通分析套件
    输出: dict {ttc_long, ttc_2d, pet, merge_events, gap_acceptance, flow_rate, heatmap}

  export_results(results, output_dir, format='json')
    作用: 导出分析结果 (JSON/CSV)

CLI 用法:
  python src/vedio/phase5_analysis.py --config configs/video_pipeline.yaml


--------------------------------------------------------------------------------
文件 26: src/vedio/phase2_mask.py — 正射图覆盖区域掩膜 (Phase 2.5)
--------------------------------------------------------------------------------

作用: 对去畸变后的帧应用正射图有效覆盖区域掩膜, 剔除无正射图数据的区域

函数:
  build_ortho_valid_mask(ortho_path, black_thresh=5, expand_radius=3)
    作用: 加载正射图, 生成有效区域掩膜 (非黑色像素=有效)
    输入: 正射图路径, 黑色阈值, 外扩半径
    输出: mask (H, W) uint8, 255=有效
    关键逻辑:
      - 支持 GeoTIFF/TIFF/PNG 格式 (rasterio + cv2 双路径)
      - 灰度 → 阈值化 → 膨胀补偿 warp 插值边缘
      - 缓存到同目录下 .npy 文件, 避免重复计算

  warp_mask_to_frame(H_frame_to_ortho, ortho_mask, frame_h, frame_w)
    作用: 将正射图掩膜反投影到帧像素坐标系
    输入: 帧到正射图的单应矩阵, 正射图掩膜, 帧尺寸
    输出: frame_mask (frame_h, frame_w) uint8
    关键逻辑: H_frame_to_ortho 逆变换 → cv2.warpPerspective

  apply_mask_to_frames(video_dir, ortho_path, transforms_path, output_dir)
    作用: 批量对去畸变帧应用覆盖掩膜
    输入: 视频目录, 正射图路径, 逐帧变换JSON, 输出目录
    输出: outputs/vedio/<video>/undistorted_mask/ — 掩膜后的帧序列
    关键逻辑: 多进程并行处理 (ProcessPoolExecutor)

CLI 用法:
  python src/vedio/phase2_mask.py --config configs/video_pipeline.yaml


--------------------------------------------------------------------------------
文件 27: src/vedio/track_smoothing.py — 轨迹平滑工具集
--------------------------------------------------------------------------------

作用: 轨迹抗抖动优化模块, 提供从检测框平滑到轨迹后处理的完整工具链

类:
  EMABBoxSmoother
    作用: 按 track_id 维护 bbox 尺寸 (w, h) 的指数移动平均
    原理: 正射视角下车辆像素尺寸恒定, EMA 平滑消除检测框"呼吸效应"
    参数: alpha (EMA融合系数, 0.1~0.2), warmup (前N帧透传原始值)
    方法: smooth(track_id, bbox_xyxy) → 平滑后的 bbox

  方法 (模块级函数):

  install_vehicle_kalman_filter(byte_tracker)
    作用: 将 ByteTrack 默认 Kalman 参数替换为车辆优化参数
    原理: monkey-patch BYTETracker 的 KalmanFilter, 降低过程噪声协方差
    效果: 减少俯视角小目标跟踪抖动

  detect_trajectory_gaps(trajectories, max_gap_frames=5)
    作用: 检测轨迹中的帧间隙, 按间隙拆分为子段
    输入: 轨迹列表, 最大允许间隙帧数
    输出: 子段列表 [{track_id, start, end, frames}, ...]

  remove_outliers_mad(coords, k=3.0)
    作用: MAD (Median Absolute Deviation) 自适应异常值检测与剔除
    输入: Nx2 坐标数组, MAD倍数阈值
    输出: (clean_coords, outlier_mask)

  apply_rts_smoothing(E, N, dt=1.0, q_pos=0.5, q_vel=1.0, r_pos=2.0)
    作用: 6D Kalman 前向滤波 + RTS (Rauch-Tung-Striebel) 后向平滑
    状态向量: [E, N, vE, vN, aE, aN] (位置/速度/加速度)
    输入: 东向/北向坐标序列, 时间步长, 过程/测量噪声参数
    输出: (E_smooth, N_smooth, velocity, acceleration)
    关键逻辑:
      - filterpy KalmanFilter 前向递推
      - RTS 后向平滑消除前向滤波滞后
      - 边界保护: 首尾帧使用单侧平滑

  enforce_physics(E, N, velocity, dt, max_speed=50, max_accel=10)
    作用: 物理约束软执行 — 限制速度/加速度到合理范围
    输入: 平滑后的位置/速度序列
    输出: 约束后的 (E, N, velocity)
    关键逻辑: 速度限幅 → 位置修正 → 单调性检查

  compute_quality_grade(trajectory, fps)
    作用: 轨迹质量评分 (A/B/C/D 四级)
    评分维度: 轨迹长度、帧数、平滑度、速度方差
    输出: {grade, score, details}

调用关系:
  phase3_detect_track → EMABBoxSmoother (在线bbox平滑)
                     → install_vehicle_kalman_filter (跟踪参数调校)
  phase4_transform → detect_trajectory_gaps (段拆分)
                  → remove_outliers_mad (异常值剔除)
                  → apply_rts_smoothing (前向+后向平滑)
                  → enforce_physics (物理约束)
                  → compute_quality_grade (质量评分)


--------------------------------------------------------------------------------
文件 28: src/vedio/async_inference.py — 异步推理Pipeline
--------------------------------------------------------------------------------

作用: I/O线程池并行读取帧 + GPU批量推理 + 结果回调后处理, 最大化GPU利用率

适用场景: 机械硬盘等I/O瓶颈场景, 让磁盘I/O与GPU推理并行

类:
  AsyncInferencePipeline
    作用: 异步推理主类

    架构:
      - I/O线程池: 并行读取帧 (解耦磁盘I/O与GPU推理)
      - 帧缓冲队列: 缓冲已读取的帧 (queue_size=24)
      - GPU推理线程: 积累batch后批量推理 (batch_size=16)
      - 后处理线程: blob提取 + WBF融合 + 轨迹收集

    __init__(model_path, tracker_config, batch_size=16, num_io_workers=3,
             queue_size=24, conf_thresh=0.3, iou_thresh=0.45, ...)
      关键参数:
        batch_size: GPU每批推理帧数 (RTX A5500 24GB推荐16)
        num_io_workers: I/O线程数 (HDD推荐3, SSD可更高)
        queue_size: 帧缓冲队列大小
        half: FP16推理加速

    process_video(frames_dir, output_path, frame_cache=None)
      作用: 完整视频异步检测+跟踪流程
      输入: 帧目录, 输出路径, 预加载帧缓存
      输出: tracking_results.json

内部线程:
  _io_worker(frame_paths): 从磁盘读取帧字节 → 放入缓冲队列
  _gpu_worker(): 从队列取帧 → 批量YOLO推理 → 推入后处理队列
  _postprocess_worker(): blob提取 + fuse_detections + ByteTrack更新

调用关系:
  AsyncInferencePipeline → track_smoothing (EMABBoxSmoother + Kalman调校)
                        → phase3_detect_track (fuse_detections, blob提取)


--------------------------------------------------------------------------------
文件 29: src/vedio/preload_utils.py — 预加载工具模块
--------------------------------------------------------------------------------

作用: 在计算开始前将所有帧文件和GeoTIFF数据一次性读取到RAM, 避免计算过程中反复磁盘I/O

适用场景: HDD环境, 多次遍历帧序列的场景 (Phase 2稳定 + Phase 3检测)

函数:
  preload_frames_raw(frames_dir, extensions=('.png', '.jpg', '.jpeg'))
    作用: 预加载目录中所有帧文件的原始字节到RAM
    策略: 存储压缩字节 (非解码后数组), 使用时cv2.imdecode解码, 节省内存
    输入: 帧目录路径
    输出: dict {str(path): bytes} 帧路径→原始字节映射

  preload_frames_raw_batch(dirs)
    作用: 批量预加载多个目录的帧
    输入: 目录列表
    输出: dict {dir_name: {path: bytes}}

  decode_frame(raw_bytes)
    作用: 从原始字节解码为numpy数组
    输入: 帧文件原始字节
    输出: BGR ndarray 或 None

  preload_geotiff(tif_path)
    作用: 预加载GeoTIFF到RAM (rasterio读取 + numpy缓存)
    输入: GeoTIFF路径
    输出: dict {bands, meta, path}

调用关系:
  preload_utils → async_inference (frame_cache参数)
               → phase2_mask (帧预加载)


--------------------------------------------------------------------------------
文件 30: src/vedio/cuda_processing.py — CUDA加速预处理 [已弃用]
--------------------------------------------------------------------------------

状态: 已弃用, 保留仅为兼容性参考

弃用原因: CuPy多次CPU↔GPU传输 + 朴素形态学循环反而慢于OpenCV CPU实现
替代方案: phase3_detect_track.extract_foreground_blobs (CPU OpenCV)

类:
  CUDAAccelerator (保留但标记弃用)
    原设计: 背景差分/灰度转换/阈值化/形态学运算在GPU上执行
    方法:
      cuda_available() → 检查CuPy是否可用
      to_gpu() / to_cpu() → 数据传输
      background_subtract() → GPU背景减除
      morphology() → GPU形态学运算

  导入时触发 DeprecationWarning


--------------------------------------------------------------------------------
文件 31: src/vedio/test_trajectory_smoothing.py — 轨迹平滑方法对比测试
--------------------------------------------------------------------------------

作用: 对比多种平滑方法在车辆轨迹上的效果, 输出可视化图片和统计指标

用法:
  python test_trajectory_smoothing.py --video-name DJI_0026
  python test_trajectory_smoothing.py --video-name DJI_0026 --n-sample 5
  python test_trajectory_smoothing.py --video-name DJI_0026 --track-ids 1,5,12

平滑方法:
  angle_filter_track(E, N, angle_min=100, angle_max=275, n_iter=3)
    作用: 迭代角度筛选 — 筛除相邻段夹角不在保留范围的点
    参数: 夹角保留范围 [angle_min, angle_max], 迭代次数
    特点: 起点终点始终保留

  sg_filter_track(E, N, window=15, poly=2)
    作用: Savitzky-Golay 多项式拟合平滑
    参数: 窗口长度, 多项式阶数

  kalman_filter_track(E, N, dt, q, r)
    作用: 6D Kalman 前向滤波 (无RTS后向平滑)

  rts_smoothing_track(E, N, dt, q_pos, q_vel, r_pos)
    作用: 6D Kalman 前向 + RTS 后向平滑 (完整版)

输出:
  outputs/vedio/<video>/smoothing_comparison/
    track_{id}_comparison.png — 单条轨迹多方法对比图
    summary_statistics.json — 各方法统计指标


--------------------------------------------------------------------------------
文件 32: src/test/phase3_preview.py — Phase 3 检测框叠加预览视频
--------------------------------------------------------------------------------

作用: 将检测/跟踪结果叠加到帧上, 合成预览视频输出

策略: 分段并行绘制 → FFmpeg 拼接, 充分利用多核CPU

用法:
  python phase3_preview.py --video-name DJI_0980
  python phase3_preview.py --video-name DJI_0980 --scale 0.5 --fps 15
  python phase3_preview.py --video-name DJI_0980 --segments 8 --workers 4

函数:
  _collect_video_frames(frames_dir)
    作用: 收集帧目录中的视频帧, 排除非数字命名的辅助图像

  _color_for_track(track_id)
    作用: 为每个 track_id 分配固定HSV颜色 (一致性可视化)

  draw_frame(frame_path, tracks, output_path, scale=1.0)
    作用: 单帧绘制 — 检测框 + track_id + 速度标注
    用于: ProcessPoolExecutor 并行绘制

  generate_preview(video_dir, tracking_path, output_path, ...)
    作用: 完整预览视频生成流程
    流程: 分段 → 多进程绘制 → FFmpeg拼接

输出:
  outputs/vedio/<video>/preview.mp4 — 检测框叠加预览视频


--------------------------------------------------------------------------------
文件 33: src/test/phase3_trajectory_stats.py — 轨迹长度统计图表
--------------------------------------------------------------------------------

作用: 读取Phase 3输出的轨迹文件, 计算统计指标并生成分布图表

用法:
  python phase3_trajectory_stats.py --video-name DJI_0980
  python phase3_trajectory_stats.py --input outputs/vedio/DJI_0980/phase3_trajectories.npy

函数:
  load_trajectories(npy_path)
    作用: 加载轨迹 .npy 文件

  compute_track_stats(trajectories)
    作用: 按 track_id 分组, 计算帧数和空间长度
    输出: {track_lengths: {id: int}, track_spatial: {id: float}}

  plot_stats(track_lengths, track_spatial, output_path)
    作用: 绘制双轴直方图 (帧数分布 + 空间长度分布)

输出:
  outputs/vedio/<video>/trajectory_stats.png — 轨迹长度统计图表


================================================================================
三-A、地图处理管线流程图
================================================================================

GeoTIFF ──→ step01_load.load_index_map
             ├→ bgr (彩色指数图)
             ├→ alpha (有效区域)
             └→ meta (GSD/CRS/变换)
                   │
                   ▼
step02_extract.extract_markings
(HSV双区间 + 形态学清理)
             │
             ▼ raw_mask
                   │
step02_editor (GUI编辑器)
├── Step 02 模式:
│   ├ step02_session + step02_tools
│   ├ ArrowRegionTool → 圈选箭头
│   ├ BridgeTool      → 多边形填充
│   ├ SupplementTool  → 直线补充
│   ├ EraseTool       → 多边形擦除
│   └ DirectionLineTool → 画方向线 (含合流节点 A/B/C)
│             │
│             ▼ edited_mask + arrow_mask
│             │
│   step02_export.export_final
│   ├→ step02b_layer_morph.separate_by_aspect
│   ├→ step02b_layer_morph.merge_double_lines
│   ├→ step02b_layer_morph.isolate_blobs
│             │
│             ▼
│   scanline_mask.png + mask_lines.png + road_angle.json
│
├── Step 03 模式:
│   ├ 加载 mask_lines.png (只读)
│   ├ DirectionLineTool → 画方向线
│   └ _run_lane_detection()
│             │
│             ▼
│   step03_lane_mask.bridge_all_directions (Mask预处理)
│             │
│             ▼
│   step03_lane_detect.detect_all_lanes
│   ├→ Phase 1: flood_fill_lane × N (发泡沫填充)
│   ├→ Phase 2: _split_fill_into_lanelets (匝道分段)
│   ├→ Phase 3: build_shared_boundaries
│   ├→ Phase 4: annotate_line_types
│   ├→ Phase 5: nms_lane_polygons
│   └→ Phase 6: visualize_all_lanes
│             │
│             ▼
│   all_lanes.json + all_lanes_shared.json + all_lanes_visualization.png
│
├── Step 04 (Lanelet2 生成):
│   └ step04_lanelet2_gen.generate_lanelet2_map
│             │
│             ▼
│   lanelet2_map.osm + lanelet2_summary.json + lanelet2_overlay.png
│
├── Step 05 (点密度标准化):
│   └ step05_point_density_standardize.standardize_point_density
│             │
│             ▼
│   lanelet2_map_standardized.osm + lanelet2_standardized_overlay.png


================================================================================
三-B、视频处理管线流程图
================================================================================

正射图 GeoTIFF ──→ phase_minus1_road_roi
(LSD线段检测)         │
                       ├→ θ_ortho (道路主方向)
                       └→ roi_mask.png (道路ROI掩膜)
                              │
MP4 + SRT ──→ phase0_preprocess ──→ 去畸变帧 + ROI掩码帧
                   │
                   ▼
phase1_level1_gps (或 phase1_level1_batch 批量)
  ├→ parse_srt → GPS/IMU 数据
  ├→ compute_h_coarse → H_coarse.npy
  └→ crop_and_resample_ortho → ortho_crop.png + crop_params.npz
                   │
                   ▼
phase1_level2_match (LoFTR + MAGSAC++)
  ├→ prepare_loftr_input (CLAHE/梯度预处理)
  ├→ match_with_tiling (分块LoFTR匹配)
  ├→ estimate_homography_magsac (MAGSAC++估计)
  ├→ check_spatial_distribution (空间分布检查)
  └→ [可选] search_best_rotation (旋转搜索)
                   │
                   ▼ H_ref_to_ortho (精对齐单应矩阵)
                   │
phase1_level3_chamfer (可选, 默认关闭)
  ├→ detect_lane_markings (参考帧标线检测)
  ├→ extract_lanelet2_lines (Lanelet2地图线段)
  └→ optimize_homography_chamfer (Chamfer优化)
                   │
                   ▼ H_refined
                   │
phase2_stabilize (AKAZE逐帧稳定)
  ├→ build_anchor_chain (锚帧链构建)
  ├→ align_frame_to_ref × N (逐帧AKAZE+RANSAC)
  └→ stabilize_all_frames → transforms.json
                   │
                   ▼
phase2_mask (正射图覆盖掩膜, 可选)
  ├→ build_ortho_valid_mask (正射图有效区域掩膜)
  ├→ warp_mask_to_frame × N (反投影到帧坐标系)
  └→ apply_mask_to_frames → undistorted_mask/ (掩膜后的帧序列)
                   │
                   ▼
phase2_eval_ncc (NCC精度评价, 可选)
  ├→ select_patches (高纹理patch选取)
  ├→ evaluate_frame × N (逐帧NCC偏移计算)
  ├→ detect_systematic_bias (系统偏差检测)
  └→ compensate_and_reevaluate (偏差补偿)
                   │
                   ▼
phase3_detect_track (YOLOv8 + ByteTrack)
  ├→ build_background_model (分块中值背景)
  ├→ run_yolo_detection × N (YOLOv8车辆检测)
  ├→ extract_foreground_blobs × N (背景减除)
  ├→ fuse_detections (双模态融合)
  └→ run_yolo_tracking × N (ByteTrack跟踪)
                   │
                   ▼ tracking_results.json (像素坐标轨迹)
                   │
phase4_transform (坐标变换 + Frenet)
  ├→ pixel_to_utm (像素→UTM, 逐帧H变换)
  ├→ find_nearest_lanelet (最近车道匹配)
  ├→ project_to_frenet (Frenet投影: s/d)
  └→ smooth_trajectories (S-G平滑: 位置/速度/加速度)
                   │
                   ▼ trajectories.json (Frenet坐标轨迹)
                   │
phase5_analysis (交通冲突分析)
  ├→ compute_ttc_longitudinal (纵向TTC)
  ├→ compute_ttc_2d (二维TTC)
  ├→ compute_pet (后侵占时间)
  ├→ identify_merge_events (合流事件识别)
  ├→ analyze_gap_acceptance (间隙接受分析)
  ├→ compute_flow_rate (通行能力)
  └→ build_speed_heatmap (速度热力图)
                   │
                   ▼ analysis_results.json


================================================================================
四、模块间调用关系
================================================================================

Step02Editor (step02_editor.py)
├── ImageCanvas (step02_canvas.py)
│   ├── set_background()      ← __init__
│   ├── update_overlay()      ← refresh_display()
│   ├── update_annotations()  ← refresh_annotations()
│   └── set_tool()            ← _select_tool()
│
├── EditSession (step02_session.py)
│   ├── load/save/exists      ← __init__ / do_save / _autosave
│   ├── add_operation()       ← 各Tool完成操作时
│   ├── undo/redo             ← do_undo / do_redo
│   ├── rebuild_mask()        ← _rebuild_mask_step2
│   └── get_*()               ← refresh_annotations
│
├── Tools (step02_tools.py)
│   ├── ArrowRegionTool       ← tools["arrow_region"]
│   ├── BridgeTool            ← tools["bridge"]
│   ├── SupplementTool        ← tools["supplement"]
│   ├── EraseTool             ← tools["erase"]
│   └── DirectionLineTool     ← tools["direction_line"]
│       每个Tool内部调用:
│           editor.session.add_operation()
│           editor.apply_all_operations()
│           editor.refresh_annotations()
│           editor.set_status()
│
├── export_final (step02_export.py)
│   └── ← _export_step2()
│       └── merge_double_lines / isolate_blobs (step02b_layer_morph.py)
│
└── detect_all_lanes (step03_lane_detect.py)
    └── ← _run_lane_detection()
        ├── bridge_all_directions (step03_lane_mask.py)
        ├── flood_fill_lane() × N
        │   └── _draw_seal_lines / _find_seed_point / _split_contour_to_boundaries_v2
        ├── _split_fill_into_lanelets()
        ├── build_shared_boundaries()
        ├── annotate_line_types()
        ├── nms_lane_polygons()
        └── visualize_all_lanes()

Lanelet2Builder (step04_lanelet2_gen.py)
├── generate_lanelet2_map() ← 外部调用入口 / CLI
│
├── Lanelet2Builder
│   ├── load()               ← 加载 all_lanes.json
│   ├── build()              ← 完整构建流程
│   │   ├── _convert_coords()
│   │   ├── _assign_shared_boundaries()
│   │   ├── _split_mixed_boundaries()
│   │   ├── _resolve_merge_topology()
│   │   ├── _simplify_all_segments()  ← douglas_peucker()
│   │   ├── _apply_taper_closure()
│   │   ├── _auto_connect_ramp_endpoints()
│   │   ├── _register_point_pool()    ← PointPool
│   │   ├── _build_linestrings()
│   │   └── _build_lanelets()
│   ├── write_osm()          ← 输出 .osm XML
│   ├── write_summary()      ← 输出摘要 JSON
│   └── overlay_on_image()   ← 叠加可视化
│
└── PointPool
    └── get_or_create() / register_points()

PointDensityStandardizer (step05_point_density_standardize.py)
├── standardize_point_density() ← 外部调用入口 / CLI
│
├── PointDensityStandardizer
│   ├── load()                    ← 加载 OSM (OSMData.parse)
│   ├── detect_gore_areas()       ← 三角区检测
│   ├── standardize_ways()        ← 自适应重采样 (adaptive_resample)
│   │   └── determine_way_target_spacing() ← 目标间距确定
│   ├── generate_centerlines()    ← 中心线生成 (generate_centerline)
│   │   └── _merge_ramp_centerlines() ← 匝道中心线合并
│   ├── create_gore_areas()       ← 三角区 Area 创建
│   ├── copy_relations()          ← 复制 Relations + 添加中心线
│   ├── write_osm()               ← 输出标准化 OSM XML
│   └── generate_overlay()        ← 叠加可视化
│
└── OSMData
    ├── parse()                   ← 解析 OSM 文件
    ├── get_way_points()          ← 获取 Way 坐标
    └── get_relation_way_ids()    ← 获取 Relation Way IDs


视频管线模块调用关系 (src/vedio/)
================================================================================

phase_minus1_road_roi (道路ROI)
├── detect_road_direction_ortho() ← rasterio + LSD
├── detect_road_direction_video() ← LSD + 长度加权直方图
├── filter_road_lines()          ← 三重过滤 (长度+角度+横向)
├── generate_roi_mask()          ← 画线+膨胀+最大连通域
├── validate_and_fix_roi_mask()  ← 覆盖率校验 + HSV回退
├── find_road_yband_by_density() ← 线段密度剖面
└── process_single_video()       ← 完整ROI流程

phase0_preprocess (预处理)
├── decode_video_ffmpeg()   ← subprocess FFmpeg
├── get_video_intrinsics()  ← 照片标定参数→视频内参
├── build_undistort_map()   ← cv2.initUndistortRectifyMap
├── batch_undistort()       ← 多进程 + remap
├── scan_video_dir()        ← glob MP4+SRT
└── apply_roi_mask_to_frames() ← 多进程 + ROI掩膜

phase1_level1_gps (GPS粗对齐)
├── parse_srt()              ← SRT字幕解析
├── gps_to_utm()             ← pyproj坐标转换
├── read_ortho_metadata()    ← rasterio元数据
├── compute_h_coarse()       ← GPS+IMU→单应矩阵
└── run_level1()             ← 完整Level 1流程

phase1_level1_batch (批量GPS)
├── load_config()            ← YAML配置
├── extract_ref_frame()      ← 优先undistorted/回退MP4
└── run_level1()             ← 调用phase1_level1_gps

phase1_level2_match (LoFTR精对齐)
├── prepare_loftr_input()       ← CLAHE/梯度预处理
├── _get_loftr_model()          ← 懒加载kornia LoFTR
├── run_loftr()                 ← kornia LoFTR匹配
├── search_best_rotation()      ← 多角度旋转搜索
├── match_with_tiling()         ← 分块匹配+融合
├── estimate_homography_magsac()← kornia MAGSAC++
├── check_spatial_distribution()← 空间网格覆盖检查
├── map_h_to_full_ortho()       ← 裁剪坐标→完整坐标
├── run_level2()                ← 完整Level 2流程
├── warp_ref_to_crop_space()    ← H_coarse预warp
└── match_with_opencv_features()← SIFT/ORB回退

phase1_level3_chamfer (Chamfer精细化)
├── detect_lane_markings()      ← 阈值/tophat标线检测
├── compute_distance_map()      ← 骨架+距离变换
├── extract_lanelet2_lines()    ← Lanelet2 .osm解析
├── chamfer_residuals()         ← Huber残差计算
├── optimize_homography_chamfer()← scipy.optimize.least_squares
└── run_level3()                ← 完整Level 3流程

phase2_stabilize (逐帧稳定)
├── extract_akaze_features()    ← cv2.AKAZE
├── align_frame_to_ref()        ← AKAZE+BFMatcher+RANSAC
├── build_anchor_chain()        ← 锚帧链构建
├── stabilize_all_frames()      ← 完整稳定流程
├── save_transforms() / load_transforms() ← JSON序列化
└── _init_pool_worker / _match_frame_worker ← 多进程

phase2_mask (正射图覆盖掩膜)
├── build_ortho_valid_mask()    ← rasterio/cv2 + 阈值化 + 膨胀
├── warp_mask_to_frame()        ← cv2.warpPerspective (H逆变换)
└── apply_mask_to_frames()      ← ProcessPoolExecutor 多进程

phase2_eval_ncc (NCC评价)
├── select_patches()               ← 网格patch选取
├── compute_ncc_offset()           ← matchTemplate NCC
├── _subpixel_refine()             ← 3×3二次曲面拟合
├── evaluate_frame()               ← 单帧NCC评价
├── detect_systematic_bias()       ← 系统偏差检测
├── compensate_and_reevaluate()    ← 偏差补偿+重评
├── evaluate_all_frames()          ← 多进程批量评价
└── save_report() / save_debug_image()

phase3_detect_track (检测+跟踪)
├── build_background_model()   ← 分块中值背景
├── extract_foreground_blobs() ← 背景减除
├── _resolve_yolo_model()      ← 模型路径解析
├── run_yolo_detection()       ← ultralytics YOLO
├── compute_iou()              ← IoU计算
├── fuse_detections()          ← 双模态融合
├── init_tracker()             ← ByteTrack配置
├── run_yolo_tracking()        ← YOLO+ByteTrack联合
└── process_video_detection()  ← 完整检测+跟踪流程
    └── track_smoothing → EMABBoxSmoother (在线bbox平滑)
                      → install_vehicle_kalman_filter (Kalman调校)

async_inference (异步推理, 可选替代方案)
├── AsyncInferencePipeline.__init__() ← 模型+跟踪器初始化
├── _io_worker()               ← ThreadPoolExecutor 帧读取
├── _gpu_worker()              ← 批量YOLO推理
├── _postprocess_worker()      ← blob提取+融合+ByteTrack
└── process_video()            ← 完整异步检测+跟踪
    └── preload_utils → preload_frames_raw (帧预加载)
    └── track_smoothing → EMABBoxSmoother + Kalman调校
    └── phase3_detect_track → fuse_detections + extract_foreground_blobs

preload_utils (预加载工具)
├── preload_frames_raw()       ← 帧目录→字节dict (压缩存储)
├── preload_frames_raw_batch() ← 多目录批量预加载
├── decode_frame()             ← bytes→BGR ndarray
└── preload_geotiff()          ← GeoTIFF→bands+meta缓存

phase4_transform (坐标变换)
├── pixel_to_utm() / batch_pixel_to_utm() ← H×像素→UTM
├── load_lanelet2_map()        ← lanelet2 API / OSM XML
├── find_nearest_lanelet()     ← 最近车道匹配
├── densify_centerline()       ← 中心线加密
├── project_to_frenet()        ← UTM→Frenet投影
├── smooth_trajectories()      ← Savitzky-Golay平滑
└── transform_trajectories()   ← 完整变换流程
    └── track_smoothing → detect_trajectory_gaps (段拆分)
                      → remove_outliers_mad (MAD异常值剔除)
                      → apply_rts_smoothing (6D Kalman + RTS后向平滑)
                      → enforce_physics (物理约束)
                      → compute_quality_grade (质量评分)

phase5_analysis (交通分析)
├── compute_ttc_longitudinal()  ← 纵向TTC
├── compute_ttc_2d()            ← 二维TTC
├── compute_pet()               ← 后侵占时间
├── identify_merge_events()     ← 合流事件
├── analyze_gap_acceptance()    ← 间隙接受
├── compute_flow_rate()         ← 虚拟检测器流量
├── build_speed_heatmap()       ← Frenet空间速度热力图
├── run_full_analysis()         ← 完整分析套件
└── export_results()            ← JSON/CSV导出


================================================================================
五、关键设计模式
================================================================================

1. Tool模式:
   BaseTool → 子类实现 on_press/on_move/on_double_click/on_key 等钩子
   ImageCanvas.set_tool() 切换当前工具
   鼠标/键盘事件自动转发给当前工具

2. 操作日志:
   EditSession 记录所有操作 (append到operations列表)
   支持 undo/redo (operations ↔ _undo_stack)
   可从 raw_mask 完整重建当前状态 (rebuild_mask)
   JSON序列化/反序列化, 10秒自动保存

3. 分层处理:
   Lines (细长, aspect>=3) vs Blobs (块状, aspect<3)
   Lines层: 横向闭运算合并双实线
   Blobs层: 腐蚀隔离箭头
   最终合并 → scanline_mask

4. 坐标桥接:
   pixel ↔ local(米) ↔ WGS84
   支持视频标定 (单应性矩阵)

5. 双模式UI:
   Step 02: 标线编辑 (圈箭头/填充/补线/擦除), mask可写
   Step 03: 道路结构定义 (画方向线/运行车道检测), mask只读
   共享同一个EditSession, 方向线两个模式都显示

6. 发泡沫填充法 (v3 新增):
   桥接虚线 → 封口 → flood fill → 提取轮廓 → 拆分左右边界
   支持匝道 A/B/C 节点分段
   相邻车道共享边界 (取平均)

7. 合流节点标记 (v2 新增):
   方向线工具支持 ramp 标签的三阶段节点标记
   A (物理鼻端) → B (实线结束点) → C (汇合消失点)
   自动生成 Lanelet 分段属性

8. Mask 预处理 (v3 新增):
   形态学定向桥接虚线间隙
   轮廓端点连接法桥接相邻方向线之间的区域
   生成 mask_lines_bridged.png 供车道检测使用

9. Lanelet2 地图生成 (v4 新增):
   像素坐标 → 米制坐标 → WGS84 坐标转换
   Douglas-Peucker 线简化 (容差可配置)
   全局点池去重 (grid 哈希 O(1) 查找)
   共享边界复用 (same_direction/cross_direction)
   支持多 way member 的 Lanelet relation
   匝道端点自动投影连接

10. 点密度标准化 + 中心线 (v6 新增):
    基于局部曲率的自适应重采样 (步长随曲率变化)
    目标间距按区域类别分级 (三角区0.5m → 直线段5.0m)
    拓扑排序的中心线生成 (首尾端点共享)
    三角区 (gore area) 检测与处理 (排除折角)
    匝道三段中心线合并为一条完整中心线

11. 三级空间配准 (视频管线):
    Level 1 GPS: SRT副标题 → GPS/IMU → 粗单应矩阵 H_coarse
    Level 2 LoFTR: 稠密特征匹配 + MAGSAC++ → 精单应矩阵
    Level 3 Chamfer: Lanelet2标线几何 → scipy.optimize → 亚像素优化

12. 锚帧链稳定 (视频管线):
    每隔 anchor_interval 帧设锚帧, AKAZE 特征链式传递
    避免长序列累积漂移, 支持连续失败检测和质量标记

13. 双模态检测融合 (视频管线):
    YOLOv8 (VisDrone微调/COCO回退) + 背景减除
    IoU 融合策略: 互补检测 + 精度提升
    ByteTrack 跟踪: 低阈值二次匹配, 适合俯视角小目标

14. NCC 系统偏差补偿 (视频管线):
    高纹理 patch 自动选取 + NCC 亚像素偏移计算
    系统偏差检测: 中位数方向统计
    自动补偿: 偏差量叠加到变换矩阵后重新评价

15. Frenet 坐标系分析 (视频管线):
    像素 → UTM → Frenet (s/d) 投影到 Lanelet2 中心线
    S-G 平滑: 位置/速度/加速度分别独立窗口
    冲突指标: TTC纵向/二维, PET, 间隙接受, 流量

16. 异步推理Pipeline (视频管线 v3 新增):
    I/O线程池 + GPU推理线程 + 后处理线程 三级流水线
    帧缓冲队列解耦磁盘I/O与GPU计算
    预加载策略: 压缩字节存储 + 按需解码, 节省内存
    针对HDD优化: num_io_workers=3, queue_size=24, batch_size=16

17. 轨迹抗抖动优化 (视频管线 v3 新增):
    EMA bbox平滑: 消除检测框"呼吸效应" (在线)
    车辆Kalman调校: monkey-patch ByteTrack默认参数 (在线)
    6D Kalman + RTS后向平滑: 消除前向滤波滞后 (后处理)
    MAD异常值检测: 自适应阈值, 不依赖固定参数
    物理约束: 速度/加速度限幅 + 单调性检查
    轨迹质量评分: A/B/C/D四级, 多维度综合评估

18. 正射图覆盖掩膜 (视频管线 v3 新增):
    Phase 2.5: 利用逐帧变换矩阵反投影正射图有效区域
    剔除无正射图数据的帧区域, 避免无效像素干扰后续分析
    多进程并行处理, 掩膜缓存避免重复计算


================================================================================
六、快捷键汇总
================================================================================

编辑器内:
  1        → 圈选箭头区域 (ArrowRegionTool)
  2        → 多边形填充 (BridgeTool)
  3        → 两点补线 (SupplementTool)
  4        → 多边形擦除 (EraseTool)
  5        → 画方向线 (DirectionLineTool)
  Ctrl+Z   → 撤销
  Ctrl+Y   → 重做
  Ctrl+S   → 保存会话
  F        → 适应窗口

工具内通用:
  Enter    → 确认/闭合当前操作
  Escape   → 取消当前操作
  鼠标中键  → 平移画布
  滚轮      → 缩放 (1.15倍)

SupplementTool专用:
  +/=      → 增大线宽 (max 50)
  -        → 减小线宽 (min 1)

DirectionLineTool (节点标记模式):
  Enter    → 确认已标记的节点 A/B/C
  Escape   → 跳过节点标记，保存无节点的折线


================================================================================
七、输出文件说明
================================================================================

outputs/map/masks/
  binary_mask_edited.png   - 编辑后的原始二值mask
  mask_lines_raw.png       - 分离后的线条层 (未合并双实线)
  mask_lines.png           - 线条层 (合并双实线后)
  mask_blobs.png           - 块状物层 (箭头等)
  scanline_mask.png        - 最终扫描线mask (线条+块状物合并)
  edit_session.json        - 编辑会话 (操作历史)

outputs/map/road_angle.json    - 道路角度 + 方向线数据
  {
    "road_angle_deg": float,
    "road_angle_rad": float,
    "direction_lines": [
      {
        "type": "direction_line",
        "id": int,
        "points": [[x,y], ...],
        "segments": [...],
        "label": "mainline" | "left_branch" | "right_branch" | "ramp",
        "avg_angle_deg": float,
        "overall_angle_deg": float,
        "merge_nodes": {...},       // 仅 ramp
        "lanelet_segments": [...]   // 仅 ramp
      }
    ]
  }

outputs/map/lane_detect/
  mask_lines_preprocessed.png      - 预处理后的 mask (桥接虚线)
  mask_lines_bridged.png           - 桥接后的完整 mask
  all_lanes.json                   - 综合车道检测结果
  all_lanes_shared.json            - 含共享边界信息
  all_lanes_visualization.png      - 全分辨率综合可视化
  {idx}_{label}/                   - 每条方向线的单独结果
    fill_{label}.png               - flood fill 调试图
    lane_structure.json            - 单条方向线的车道结构

outputs/map/lanelet2/
  lanelet2_map.osm                 - Lanelet2 格式地图文件 (.osm)
  lanelet2_map_standardized.osm    - 点密度标准化后的地图 (含中心线 + 三角区)
  lanelet2_summary.json            - 地图摘要信息 (节点/way/lanelet 数量)
  lanelet2_overlay.png             - 叠加可视化 (边界线 + 车道填充)
  lanelet2_standardized_overlay.png - 标准化后叠加可视化 (含中心线)

outputs/map/figures/layer_morph/       - 分层形态学处理可视化
  1_original_mask.png
  2_lines_raw.png
  3_blobs_raw.png
  4_lines_merged.png
  5_blobs_eroded.png
  6_scanline_mask.png
  merge_detail.png

outputs/vedio/                               - 视频管线输出
  frames/{DJI_XXXX}/                         - FFmpeg 解码帧
    {NNNNNN}.jpg                              - 原始帧图片
  undistorted/{DJI_XXXX}/                    - 去畸变帧
    roi_mask.png                              - 道路 ROI 掩膜 (phase_minus1)
    {NNNNNN}.jpg                              - 去畸变 + ROI 掩码帧
  undistorted_mask/{DJI_XXXX}/               - 正射图掩膜后的帧 (phase2_mask)
    {NNNNNN}.jpg                              - 掩膜后的帧 (非覆盖区域置黑)
  roi_debug/                                 - ROI 调试可视化
    {DJI_XXXX}_roi_debug.png
  {DJI_XXXX}/                                - 每个视频独立输出目录
    H_coarse.npy                              - GPS 粗对齐单应矩阵
    ortho_crop.png                            - 正射图裁剪区块
    crop_params.npz                           - 裁剪参数 (offset, scale, gsd)
    ortho_transform.npy                       - 正射图仿射变换 6 参数
    ref_frame.png                             - 参考帧 (Level 2 匹配用)
    H_fine.npy                                - Level 2 精对齐单应矩阵
    transforms.json                           - 逐帧稳定变换序列 + 质量标记
    tracking_results.json                     - 车辆跟踪结果 (像素坐标)
    trajectories.json                         - 平滑后轨迹 (UTM + Frenet)
    analysis_results.json                     - 交通分析结果
      {
        "ttc_longitudinal": [...],            // 纵向 TTC
        "ttc_2d": [...],                      // 二维 TTC
        "pet": [...],                         // 后侵占时间
        "merge_events": [...],                // 合流事件
        "gap_acceptance": {...},              // 间隙接受分析
        "flow_rate": {...},                   // 通行能力
        "speed_heatmap": {...}                // 速度热力图
      }
    eval_ncc/                                 - NCC 评价结果
      ncc_report.json                         - NCC 精度报告
      ncc_debug.png                           - NCC 调试可视化
    preview.mp4                               - 检测框叠加预览视频 (phase3_preview)
    trajectory_stats.png                      - 轨迹长度统计图表 (phase3_trajectory_stats)
    smoothing_comparison/                     - 轨迹平滑对比结果 (test_trajectory_smoothing)
      track_{id}_comparison.png               - 单条轨迹多方法对比图
      summary_statistics.json                 - 各方法统计指标


================================================================================
七-B、配置文件说明
================================================================================

configs/project.yaml — 地图处理管线配置
-----------------------------------------

  data:                           # 数据路径
    index_map_path:               # GeoTIFF 彩色指数图路径
    ortho_path:                   # 正射图路径 (可视化用)
    crs: "EPSG:32649"             # 坐标参考系统 (UTM 49N)
    gsd: 0.02693                  # 地面采样距离 (米/像素)
    road_rotation_deg: 13.0       # 道路旋转角度

  threshold:                      # HSV 阈值参数
    marking:                      # 标线颜色 (橙红色)
      h_low_1 / h_high_1:         # 色相区间1 (红→橙, 0~16)
      h_low_2 / h_high_2:         # 色相区间2 (紫红→红, 160~180)
      s_low / s_high:             # 饱和度范围
      v_low / v_high:             # 亮度范围

  morphology:                     # 形态学参数
    noise_remove_kernel: 3        # 开运算去噪核
    gap_fill_kernel: 5            # 闭运算填孔核
    min_area_px: 30               # 最小连通域面积

  classification:                 # 标线分类参数
    solid_min_length_px: 400      # 实线最小长度
    dashed_min/max_length_px:     # 虚线长度范围
    chevron_min_area_px: 2000     # 导流线最小面积
    arrow_min/max_area_px:        # 箭头面积范围

  merge_zone:                     # 合流区参数
    gore_start_row / merge_end_row: # 合流区行范围
    main_lanes: 4                 # 主线车道数
    ramp_lanes: 1                 # 匝道车道数
    merge_side: "right"           # 合流方向

  refine:                         # Mask 优化参数
    min_aspect: 2.0               # 长宽比白名单
    min_area_px: 100              # 面积过滤阈值
    max_bridge_dist_px: 200       # 断口桥接最大距离
    bridge_width_px: 5.7          # 桥接线宽

  layer_morph:                    # 分层形态学参数
    min_aspect: 3.0               # Lines/Blobs 分离阈值
    double_line_gap_px: 25        # 双实线合并核长度
    use_rotated_kernel: true      # 使用旋转核
    blob_erode_px: 2              # Blobs 腐蚀量


configs/video_pipeline.yaml — 视频处理管线配置
-----------------------------------------------

  data:                           # 数据路径
    video_dir:                    # 视频目录 (批量扫描 .MP4)
    ortho_path:                   # 正射 GeoTIFF
    lanelet2_path:                # Lanelet2 地图 (.osm)
    frames_dir / undistorted_dir  # 帧/去畸变帧目录

  video:                          # 视频参数
    resolution: "4K"              # 分辨率 (4K / 5.1K)
    fps: 30
    max_duration_sec: 415
    photo_calibration:            # Pix4D 空三标定参数
      fx / fy / cx / cy           # 内参 (5280×2970 照片模式)
      dist_coeffs                 # 畸变系数 [k1, k2, p1, p2, k3]

  phase_roi:                      # Phase -1 道路 ROI
    ortho_downsample_factor: 4    # 正射图降采样
    sample_positions: [...]       # 视频采样位置
    min_coverage / max_coverage   # 覆盖率范围 (5%~60%)

  phase0:                         # 预处理
    decode_format: "jpg"          # 解码格式
    undistort_alpha: 0            # 去畸变裁剪参数
    undistort_interpolation       # 插值方法

  phase1:                         # 空间配准
    level1:                       # GPS 粗对齐
      coarse_rotation_deg: 80.5   # 粗调旋转角
      video_altitude_m: 198.1     # 飞行高度
    level2:                       # LoFTR 精对齐
      max_dim: 1200               # LoFTR 输入最大分辨率
      appearance_mode: "clahe"    # 预处理模式
      tile_overlap: 0.25          # 分块重叠
      rotation_search_range_deg: 5.0  # 旋转搜索范围
      loftr_confidence_threshold: 0.2
      spatial_grid: [3, 3]        # 空间分布检查网格
    level3:                       # Chamfer 精细化 (可选)
      enabled: false
      chamfer_huber_delta: 5.0

  phase2:                         # 逐帧稳定
    ref_frame_range: [100, 300]   # 参考帧范围
    anchor_interval: 300          # 锚帧间隔 (10秒)
    ransac_reproj_threshold: 2.0

  phase3:                         # 检测与跟踪
    yolo_model: "yolov8s-visdrone"  # VisDrone 微调权重
    yolo_model_fallback: "yolov8n.pt"
    bg_sample_interval: 30        # 背景采样间隔
    track_buffer: 30              # ByteTrack 最大丢失帧数

  phase4:                         # 坐标变换
    sg_window_position: 15        # S-G 位置平滑窗口
    centerline_max_spacing_m: 0.5

  phase5:                         # 交通分析
    ttc_thresholds: {severe: 1.5, moderate: 3.0, minor: 5.0}
    heatmap_s_bin_m: 5.0          # 热力图纵向格子
    heatmap_d_bin_m: 0.5          # 热力图横向格子


================================================================================
八、版本更新记录
================================================================================

地图管线:
--------

v6 (2026-03-28):
  - 新增 step05_point_density_standardize.py: 点密度标准化模块
  - 基于局部曲率的自适应重采样 (步长随曲率变化, 弦偏差约束)
  - 目标间距按区域类别分级 (三角区0.5m / taper1.5m / 中间线1.5m / 虚拟2.0m / 默认5.0m)
  - 拓扑排序的中心线生成 (按 preceding/succeeding 链排序, 首尾端点共享)
  - 三角区 (gore area) 检测: 首尾共享的 solid 线对, 创建 Area relation
  - 三角区边界折角检测与排除 (方向突变 > 30°)
  - 匝道三段中心线合并 (start→A + A→B + B→C) 为一条完整中心线
  - step04_lanelet2_gen.py 新增合流拓扑解析:
    ramp B→C ↔ right_branch 的 adjacentLeft/adjacentRight/succeeding/preceding
  - 输出: lanelet2_map_standardized.osm + lanelet2_standardized_overlay.png

v5 (2026-03-26):
  - 新增 run_pipeline.py: 主流程入口脚本
  - 支持命令行参数: --step, --no-gui, --index, --mask, --session, --config
  - 自动执行 Step 1 加载 + Step 2a HSV 提取
  - step02_session.py 升级到 v2: 分离 Step2/Step3 操作历史
  - step04_lanelet2_gen.py 新增辅助函数:
    convert_pts_list() - 批量坐标转换
    _find_nearest_idx() - 查找最近点索引
    _concat_segments_pts() - 拼接多段点序列
    _detect_direction_breaks() - 方向突变检测
    _average_two_lines() - 取两线平均
    _project_point_on_polyline() - 点投影到折线
  - 匝道端点自动连接算法升级为 8 步流程

v4 (2026-03):
  - 新增 step04_lanelet2_gen.py: Lanelet2 地图生成模块
  - 像素坐标 → 米制坐标 → WGS84 坐标转换
  - Douglas-Peucker 线简化 (容差可配置)
  - 全局点池去重 (grid 哈希加速)
  - 共享边界复用 (same_direction/cross_direction)
  - 匝道端点自动投影连接
  - 支持多 way member 的 Lanelet relation
  - 输出 .osm XML + 摘要 JSON + 叠加可视化

v3 (2026-03):
  - 重构 step03_lane_detect.py: 从投影直方图法改为"发泡沫填充法"
  - 新增 step03_lane_mask.py: Mask 预处理模块 (桥接虚线)
  - 统一主线系和匝道使用相同的 flood fill 流程
  - 新增共享边界构建 (build_shared_boundaries)
  - 新增标线类型分段标注 (A/B/C 段不同类型)

v2 (2026-03):
  - DirectionLineTool 新增合流节点标记功能 (A/B/C)
  - 支持 ramp 标签的三阶段节点交互
  - 自动生成 Lanelet 分段属性
  - step02_session 支持嵌套 dict 序列化

v1 (初始版本):
  - HSV 颜色提取 + 形态学清理
  - 5 个编辑工具
  - 分层形态学处理
  - 投影直方图法车道检测

视频管线:
--------

v3 (2026-04-16):
  - 新增 phase2_mask.py: 正射图覆盖区域掩膜 (Phase 2.5)
    - 利用逐帧变换矩阵将正射图有效区域反投影到帧坐标系
    - 剔除无正射图数据的帧区域, 避免无效像素干扰后续分析
    - 支持 GeoTIFF/TIFF/PNG 格式, 掩膜缓存避免重复计算
  - 新增 track_smoothing.py: 轨迹抗抖动工具集
    - EMABBoxSmoother: bbox 尺寸 EMA 平滑 (消除检测框"呼吸效应")
    - install_vehicle_kalman_filter: ByteTrack Kalman 参数调校
    - detect_trajectory_gaps: 轨迹帧间隙检测与段拆分
    - remove_outliers_mad: MAD 自适应异常值检测与剔除
    - apply_rts_smoothing: 6D Kalman 前向滤波 + RTS 后向平滑
    - enforce_physics: 物理约束软执行 (速度/加速度限幅)
    - compute_quality_grade: 轨迹质量评分 (A/B/C/D)
  - 新增 async_inference.py: 异步推理Pipeline
    - I/O线程池 + GPU推理线程 + 后处理线程三级流水线
    - 针对HDD优化: 并行帧读取 + 批量GPU推理 + 回调后处理
  - 新增 preload_utils.py: 预加载工具模块
    - 帧文件压缩字节预加载 (节省内存 vs numpy数组)
    - GeoTIFF 预加载缓存
  - 新增 cuda_processing.py: [已弃用] CuPy GPU预处理 → 改用CPU OpenCV
  - 新增 test_trajectory_smoothing.py: 轨迹平滑方法对比测试脚本
    - 角度筛选 / S-G / Kalman / RTS 多方法对比
  - 新增 src/test/phase3_preview.py: 检测框叠加预览视频生成
    - 分段并行绘制 + FFmpeg拼接
  - 新增 src/test/phase3_trajectory_stats.py: 轨迹长度统计图表
  - phase4_transform.py: 引入 track_smoothing 工具链
    - RTS后向平滑替代单纯S-G平滑
    - MAD异常值剔除 + 物理约束执行 + 轨迹质量评分
  - 新增 docs/async_pipeline_optimization_analysis.md: 异步Pipeline优化分析

v2 (2026-04-04):
  - 新增 phase_minus1_road_roi.py: 道路 ROI 掩膜生成 (LSD线段检测)
  - 新增 phase1_level1_batch.py: 批量 GPS 粗对齐 (MP4-SRT 自动匹配)
  - 新增 phase2_eval_ncc.py: NCC 匹配精度评价 + 系统偏差补偿
  - phase1_level2_match.py: SuperPoint+LightGlue → LoFTR+MAGSAC++ 精对齐
  - 新增 LoFTR 分块匹配 + 旋转搜索 + 空间分布检查
  - 新增 OpenCV SIFT/ORB 回退匹配 (LoFTR 不可用时)
  - phase0_preprocess: 新增 apply_roi_mask_to_frames (ROI 掩膜应用)
  - phase3_detect_track: 明确 YOLOv8 + ByteTrack + 背景建模融合策略
  - 新增 configs/video_pipeline.yaml: 完整视频管线配置 (相机内参/配准/检测/分析)

v1 (初始版本):
  - FFmpeg 解码 + 畸变校正
  - GPS 粗对齐
  - AKAZE 逐帧稳定
  - YOLO 车辆检测
  - 坐标变换 + Frenet 投影
  - TTC/PET 交通分析


================================================================================
文档结束
================================================================================

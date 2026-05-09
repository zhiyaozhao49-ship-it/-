# AGENT.md

## Scope

本文件只覆盖 `src/` 目录下的源码与说明文件，用于帮助后续 agent 或维护者快速理解：

- `src/map`：正射图标线提取、编辑、车道结构恢复、Lanelet2 生成。
- `src/vedio`：无人机视频预处理、空间配准、稳定、检测跟踪、坐标转换、交通分析。
- `src/test`：验证、可视化、统计与评估脚本。

本文件不负责完整说明以下目录，但会在需要时提到它们与 `src/` 的关系：

- `configs/`
- `outputs/` 或本地改名后的输出目录
- 根目录入口脚本，例如 `run_pipeline.py`
- LaTeX、论文、汇报材料

## High-Level Map

### 1. `src/map`

这一部分是“从正射图到结构化地图”的流水线，核心任务是：

1. 读取 GeoTIFF 正射图与地理元数据。
2. 从彩色指数图中提取标线初始 mask。
3. 通过 GUI 人工修补与标注方向线、汇流节点。
4. 从 mask 和方向线恢复车道边界、共享边界、匝道分段。
5. 生成 Lanelet2 地图，并可进一步做点密度标准化和中心线补全。

### 2. `src/vedio`

这一部分是“从无人机视频到车辆轨迹与交通指标”的流水线，核心任务是：

1. 视频解码、畸变校正、ROI 约束。
2. 视频与正射图/Lanelet2 地图的多阶段配准。
3. 逐帧稳定，得到帧到正射图的变换链。
4. 车辆检测、跟踪、轨迹平滑。
5. 像素坐标转正射图/UTM/Frenet，并做交通分析。

注意：目录名是 `vedio`，这是当前仓库的既有命名，不要轻易重命名为 `video`，否则会影响导入、脚本路径和已有输出目录。

### 3. `src/test`

这里不是单元测试目录，而是“验证与可视化工具目录”。多数文件是：

- 质量评估脚本
- 结果预览脚本
- 统计分析脚本

它们通常依赖前面阶段已经生成的中间结果。

## Recommended Workflows

### 地图主链路

推荐阅读顺序：

1. `src/map/step01_load.py`
2. `src/map/step02_extract.py`
3. `src/map/step02_editor.py`
4. `src/map/step03_lane_mask.py`
5. `src/map/step03_lane_detect.py`
6. `src/map/step04_lanelet2_gen.py`
7. `src/map/step05_point_density_standardize.py`

典型分工：

- `step01` 到 `step02_extract`：自动预处理。
- `step02_editor` 及相关工具：人工交互修订。
- `step03*`：从 mask 恢复车道结构。
- `step04`：导出 Lanelet2。
- `step05`：对 Lanelet2 做标准化和补充几何结构。

### 视频主链路

推荐阅读顺序：

1. `src/vedio/phase_minus1_road_roi.py`
2. `src/vedio/phase0_preprocess.py`
3. `src/vedio/phase1_level1_gps.py`
4. `src/vedio/phase1_level2_match.py`
5. `src/vedio/phase1_level3_chamfer.py`
6. `src/vedio/phase2_stabilize.py`
7. `src/vedio/phase2_mask.py`
8. `src/vedio/phase3_detect_track.py`
9. `src/vedio/phase4_transform.py`
10. `src/vedio/phase5_analysis.py`

典型分工：

- `phase-1` 到 `phase1`：建立视频到正射图的全局配准。
- `phase2*`：把这一配准推广到所有帧，并剔除无效区域。
- `phase3`：提取车辆轨迹。
- `phase4`：转到物理空间与车道参考系。
- `phase5`：输出交通指标。

### 调试与验证入口

如果你是在“定位问题”而不是“跑主链路”，建议优先看：

- 地图问题：`step02_editor.py`、`step03_lane_mask.py`、`step03_lane_detect.py`
- 配准问题：`phase1_level1_gps.py`、`phase1_level2_match.py`、`src/test/phase2_eval_ncc.py`
- 跟踪问题：`phase3_detect_track.py`、`track_smoothing.py`、`test_parallel_video.py`
- 结果可视化：`src/test/phase3_preview.py`、`src/test/phase3_trajectory_stats.py`

## Conventions And Pitfalls

### Windows 与中文路径

本仓库显然长期在 Windows 中文路径环境下使用。多处代码专门处理了 Unicode 路径、中文目录名和 OpenCV 在 Windows 下的读写限制。改动文件 I/O 时，优先延续现有做法，不要默认假设只有 ASCII 路径。

### `vedio` 是既有命名

`src/vedio`、`outputs/vedio`、脚本内默认路径都使用了 `vedio`。除非要做一次完整的重构，不要单独修正拼写。

### `src/test` 不等于 pytest 测试

这里大多是可执行分析脚本，而不是自动化测试用例。新增真正的测试时，最好不要直接混入现有命名语义里，除非你就是在扩展这些评估脚本。

### 许多脚本自带 CLI 入口

很多文件底部都有 `if __name__ == "__main__":`。在改模块内部函数时，要同时检查：

- 作为库函数被导入时是否兼容
- 作为独立脚本运行时是否兼容

### 输出路径可能存在历史分叉

代码里大量默认路径仍使用 `outputs/...`。如果本地环境改成了 `out/...` 或其他目录，不要只改单处调用；需要同步检查：

- YAML 配置
- CLI 默认参数
- 脚本中的硬编码路径
- 临时分析脚本

### `__pycache__` 不属于维护目标

`src/` 下能看到大量 `__pycache__` 和 `.pyc`。它们是构建/运行副产物，不要把它们当成源代码说明对象，也不要在文档里为它们建立维护约定。

### 文档与代码可能有轻微漂移

根目录 `README.md` 已经很详细，但它更像“项目结构说明书”，不一定与每个脚本的最新实现完全同步。遇到冲突时，以实际源码为准。

## Editing Guidance For Future Agents

### 改地图流水线时

- 先确认是“自动提取问题”还是“GUI 标注/编辑问题”。
- 如果输出错在最终 Lanelet2，通常不要直接改 `step04`，先回溯 `step03` 的边界、共享边界和方向线输入。
- 如果只是渲染或颜色显示问题，优先看 `step02_canvas.py` 和 `src/map/__init__.py`。

### 改视频流水线时

- 先判断问题属于哪一层：预处理、配准、稳定、检测、坐标转换还是分析。
- 配准相关问题优先从 `phase1_level1_gps.py` 和 `phase1_level2_match.py` 看起，不要直接跳到 `phase4_transform.py`。
- 轨迹抖动问题通常同时涉及 `phase3_detect_track.py` 与 `track_smoothing.py`。
- 大部分视频脚本都依赖上游中间文件；单独改某一阶段时要核对输入文件名和序列化格式。

### 改验证脚本时

- 这些脚本常常默认某个固定视频名或固定输出目录。
- 修改前先看是否只是个人临时分析逻辑，不要把“临时实验参数”误固化为全局默认。

### 新增脚本时

- 如果是主链路阶段，优先沿用 `stepXX_*` 或 `phaseX_*` 命名。
- 如果只是实验、排障、可视化，优先放在 `src/test` 或用明显的实验性名称，避免和主链路入口混淆。

## File Index

下面的索引以“当前 `src/` 下的非缓存文件”为准。

### `src/__init__.py`

- 当前基本为空。
- 作用更像把 `src` 视作包目录，而不是承载逻辑。

### `src/map/__init__.py`

- 定义地图标线相关的常量，例如 `LINE_TYPES`、`LINE_COLORS`。
- 适合放少量全局枚举和颜色映射，不适合塞入复杂业务逻辑。

### `src/map/step01_load.py`

- 地图流水线起点。
- 负责读取 GeoTIFF、转换成 OpenCV 友好的图像表示，并建立像素到地理/本地坐标的转换。
- 关键对象是 `CoordinateSystem`。
- 涉及 `rasterio`、`pyproj`、GeoTIFF 元数据，改动时要特别注意坐标系一致性。

### `src/map/step02_extract.py`

- 从彩色指数图中提取标线初始 mask。
- 负责 HSV 阈值与基础形态学处理。
- 属于“自动初提取”阶段，不处理复杂的车道结构推理。

### `src/map/step02_canvas.py`

- GUI 画布层。
- 主要负责底图、mask、标注层的显示和交互转发。
- 如果是缩放、平移、叠加层、鼠标坐标显示问题，优先看这里。

### `src/map/step02_tools.py`

- GUI 编辑工具集合。
- 包含补线、擦除、方向线等交互工具。
- 这是 `step02_editor.py` 的核心依赖之一。

### `src/map/step02_session.py`

- GUI 编辑会话管理。
- 管理操作历史、序列化、撤销/重做，以及 Step2/Step3 不同类型标注的存储。
- 改编辑器行为时，常常需要同步更新这里的状态结构。

### `src/map/step02_editor.py`

- 地图 GUI 主入口。
- 连接画布、工具、会话与导出逻辑。
- 如果要改交互流程、快捷键、按钮行为或 UI 组织，这里通常是主修改点。

### `src/map/step02_export.py`

- 导出编辑后的最终 mask 和部分衍生信息。
- 处于 GUI 编辑与后续车道检测之间的桥接位置。

### `src/map/step02b_layer_morph.py`

- 对 mask 做分层形态学处理。
- 目标是把线状结构、块状结构、扫描线相关区域拆开处理。
- 更偏“图像预处理工具模块”而不是主入口。

### `src/map/step03_lane_mask.py`

- `step03` 前半段的预处理模块。
- 重点是桥接虚线、局部连接、为后续车道恢复提供更连续的 mask。
- 如果车道恢复失败但原始 mask 看起来只差一点连接，优先看这里。

### `src/map/step03_lane_detect.py`

- 地图侧最关键的大文件之一。
- 从 mask 和方向线恢复车道边界、多车道结构、共享边界、匝道分段等。
- 逻辑复杂、耦合高，改动前先确认问题属于：
  - 投影/采样
  - flood fill
  - 边界分割
  - 匝道切分
  - shared boundary 构建
- 如果不是必要，不要直接在这里做大范围风格性重构。

### `src/map/step04_lanelet2_gen.py`

- 将 `step03` 结果转换成 Lanelet2 `.osm`。
- 包含坐标转换、几何简化、点池去重、way/relation 构建、拓扑组织和可视化叠加。
- 输出结构性很强，改动时要检查生成结果是否仍满足 Lanelet2 语义。

### `src/map/step05_point_density_standardize.py`

- 对生成后的 Lanelet2 地图做点密度标准化、中心线与局部结构补充。
- 更偏后处理与地图几何优化。
- 如果 `step04` 产物能用，但点分布/中心线/局部 area 结构不理想，优先看这里。

### `src/vedio/__init__.py`

- 视频流水线总览说明。
- 不承担核心逻辑，但能快速告诉你各 phase 的职责。

### `src/vedio/VEDIO_README.md`

- 视频流水线的详细技术文档。
- 内容覆盖 Phase 0 到 Phase 5 的整体设计、参数来源和目标。
- 当你需要理解“为什么这样做”而不只是“代码怎么写”时，这份文档非常有价值。

### `src/vedio/phase_minus1_road_roi.py`

- 视频侧前置步骤。
- 通过正射图与视频采样帧估计道路 ROI，生成后续可复用的道路掩膜。
- 如果视频里背景干扰很大，且下游检测/配准质量差，先排查这里。

### `src/vedio/phase0_preprocess.py`

- 视频流水线起点之一。
- 负责：
  - FFmpeg 解码
  - 相机内参适配
  - 畸变校正
  - ROI 掩膜应用
  - 多视频批处理和按 SRT 时间分组
- 这是一个很重要的“输入标准化”模块。

### `src/vedio/preload_utils.py`

- 预加载工具。
- 用于批量缓存帧文件或 GeoTIFF，以减少重复 I/O。
- 性能优化、并行处理、内存占用问题常与这里有关。

### `src/vedio/cuda_processing.py`

- 与 CUDA 加速相关的旧模块或实验模块。
- 当前仓库里它更像“可选技术路线”而不是主线依赖。
- 修改前先确认是否真的仍被主链路调用。

### `src/vedio/phase1_level1_gps.py`

- 配准 Level 1。
- 通过 SRT 中的 GPS/姿态信息做粗对齐，并裁剪正射图。
- 如果全局位置或朝向一开始就错了，下游通常全错，所以这是配准问题的首查文件。

### `src/vedio/phase1_level1_batch.py`

- `phase1_level1_gps.py` 的批处理/批量辅助入口。
- 主要用于多视频或批量提取参考帧、粗对齐组织。

### `src/vedio/phase1_level2_match.py`

- 配准 Level 2。
- 负责更高精度的图像匹配与单应性估计，是视频配准链路的核心大文件之一。
- 涉及 LoFTR、MAGSAC++、平移/旋转搜索、特征回退、局部修正等。
- 如果精对齐漂移、局部错位、重叠区域不稳定，优先从这里排查。

### `src/vedio/phase1_level3_chamfer.py`

- 配准 Level 3。
- 利用标线几何与 Chamfer Distance 对 `Level 2` 结果做进一步精细化。
- 这是增强模块，不一定在所有流程里都开启。

### `src/vedio/phase2_stabilize.py`

- 逐帧稳定与锚帧链构建。
- 负责把参考帧到正射图的关系推广到所有帧。
- 如果单帧配准是对的，但逐帧轨迹在时间上跳动明显，重点看这里。

### `src/vedio/phase2_mask.py`

- 根据正射图有效区域把无覆盖区域从视频帧中剔除。
- 这一步有助于减少后续检测与分析中的无效背景干扰。

### `src/vedio/phase3_detect_track.py`

- 视频侧另一核心大文件。
- 负责背景建模、YOLO 检测、Blob 提取、检测融合、ByteTrack 跟踪。
- 轨迹质量、漏检、抖动、误检都可能和这里有关。

### `src/vedio/track_smoothing.py`

- 轨迹平滑与质量控制工具箱。
- 提供 EMA、Kalman 参数修正、MAD 异常点剔除、RTS 平滑、物理约束、质量评分等。
- 与 `phase3_detect_track.py` 和 `phase4_transform.py` 高度相关。

### `src/vedio/async_inference.py`

- 面向性能优化的异步推理流水线。
- 更偏工程优化路线，而不是最基础的主流程入口。
- 如果目标是提升吞吐、降低 I/O 与 GPU 等待，优先看这里。

### `src/vedio/phase4_transform.py`

- 坐标转换与轨迹几何解释模块。
- 把跟踪结果从像素空间转到正射图、UTM、Lanelet2/Frenet 参考系，并做轨迹平滑与派生量计算。
- 如果物理速度、车道归属、空间投影有问题，这里是主排查点。

### `src/vedio/phase5_analysis.py`

- 交通分析终点模块。
- 负责 TTC、PET、汇流事件、间隙接受、通行能力、速度热力图等。
- 如果前面轨迹质量没问题，而分析指标异常，重点看这里。

### `src/vedio/test_parallel_video.py`

- 并行视频处理可行性/性能实验脚本。
- 不是主生产流水线的一部分，更像验证“分段并行 + 拼接”方案。
- 改这里时要谨慎区分“实验优化”与“生产默认行为”。

### `src/vedio/test_trajectory_smoothing.py`

- 轨迹平滑方法对比实验脚本。
- 用来比较角度筛选、S-G、EMA、Kalman、RTS 等效果。
- 适合做方法评估，不适合直接当成生产入口。

### `src/vedio/1.md`

- 视频/跟踪相关的补充笔记文档。
- 更像研究记录或思路备忘，不是流水线正式接口文档。

### `src/vedio/1.py`

- 明显是一次性或临时分析脚本。
- 当前内容是针对特定轨迹的逐帧位移分析。
- 不应作为主链路依赖；如需长期保留，最好后续重命名为更语义化的文件名。

### `src/test/phase2_eval_ncc.py`

- 配准质量评估脚本。
- 使用 NCC 做帧到正射图匹配的精度评估，并可检测系统偏差。
- 当你怀疑 `phase1/phase2` 的几何变换不稳定时，这个脚本非常关键。

### `src/test/phase3_preview.py`

- 根据轨迹结果生成叠框预览视频。
- 适合快速人工检查检测与跟踪效果。
- 如果用户反馈“看起来不对”，通常先跑这个脚本比看数字日志更直观。

### `src/test/phase3_trajectory_stats.py`

- 对 `phase3` 轨迹做统计图与长轨迹可视化。
- 更偏结果审阅和研究分析。

## Maintenance Recommendations

### 哪些文件最值得先读

如果你是第一次接手这套代码，建议至少先读：

- `src/map/step03_lane_detect.py`
- `src/map/step04_lanelet2_gen.py`
- `src/vedio/phase0_preprocess.py`
- `src/vedio/phase1_level2_match.py`
- `src/vedio/phase3_detect_track.py`
- `src/vedio/phase4_transform.py`

这六个文件基本覆盖了最关键的结构、输入输出与问题来源。

### 哪些文件改动风险最高

- `src/map/step03_lane_detect.py`
- `src/map/step04_lanelet2_gen.py`
- `src/vedio/phase1_level2_match.py`
- `src/vedio/phase3_detect_track.py`
- `src/vedio/phase4_transform.py`

这些文件通常体量大、逻辑深、下游依赖多。改动后不要只看能否运行，还要看中间结果是否仍合理。

### 哪些文件更像工具箱

- `src/map/step01_load.py`
- `src/map/step02b_layer_morph.py`
- `src/vedio/preload_utils.py`
- `src/vedio/track_smoothing.py`

这些文件适合提炼公共逻辑，但也容易被过度复用后形成隐式耦合。

### 哪些文件更像实验或临时分析

- `src/vedio/test_parallel_video.py`
- `src/vedio/test_trajectory_smoothing.py`
- `src/vedio/1.py`
- `src/test/phase3_trajectory_stats.py`

修改它们时，先确认目标是“保留研究灵活性”还是“沉淀为稳定工具”。

## Bottom Line

这个 `src/` 目录并不是松散脚本堆，而是两条互相关联的流水线：

- 地图流水线：正射图标线 -> 车道结构 -> Lanelet2
- 视频流水线：视频帧 -> 配准 -> 跟踪 -> 坐标转换 -> 交通分析

后续 agent 在修改任何阶段时，都应先判断该文件属于哪条流水线、处于哪个阶段、上游输入和下游产物分别是什么，再决定改动范围。对这套代码来说，最常见的风险不是“代码写不出来”，而是“在错误的阶段修补症状，导致真实问题被掩盖”。

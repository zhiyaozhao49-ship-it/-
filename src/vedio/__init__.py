# -*- coding: utf-8 -*-
"""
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
"""

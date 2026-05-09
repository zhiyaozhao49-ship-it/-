import numpy as np
from collections import defaultdict

# 加载 phase4 UTM 轨迹 (同时包含 phase3 的 cx_px, cx_ortho 和 phase4 的 E,N)
trajs = np.load('outputs/vedio/DJI_0980/phase4_trajectories_utm.npy', allow_pickle=True).tolist()

tracks = defaultdict(list)
for pt in trajs:
    tracks[pt['track_id']].append(pt)

# 选 Track 673 做逐帧详细分析
tid = 673
pts = tracks[tid]
pts.sort(key=lambda p: p['frame_idx'])

print(f"Track {tid}: {len(pts)} frames")
print(f"\n逐帧位移分析 (取前 60 帧和零位移帧附近):")
print(f"{'frame':>6s}  {'d_px':>8s}  {'d_ortho':>10s}  {'d_UTM_m':>10s}  {'cx_px':>10s}  {'cy_px':>10s}  {'cx_ortho':>10s}  {'E':>12s}  {'N':>12s}")

for i in range(min(60, len(pts))):
    if i == 0:
        d_px = d_ortho = d_utm = 0.0
    else:
        d_px = ((pts[i].get('cx_px', 0) - pts[i-1].get('cx_px', 0))**2 +
                (pts[i].get('cy_px', 0) - pts[i-1].get('cy_px', 0))**2)**0.5
        d_ortho = ((pts[i].get('cx_ortho', 0) - pts[i-1].get('cx_ortho', 0))**2 +
                   (pts[i].get('cy_ortho', 0) - pts[i-1].get('cy_ortho', 0))**2)**0.5
        d_utm = ((pts[i]['E'] - pts[i-1]['E'])**2 +
                 (pts[i]['N'] - pts[i-1]['N'])**2)**0.5

    print(f"{pts[i]['frame_idx']:>6d}  {d_px:>8.4f}  {d_ortho:>10.6f}  {d_utm:>10.6f}  "
          f"{pts[i].get('cx_px', 0):>10.2f}  {pts[i].get('cy_px', 0):>10.2f}  "
          f"{pts[i].get('cx_ortho', 0):>10.4f}  "
          f"{pts[i]['E']:>12.4f}  {pts[i]['N']:>12.4f}")

# 统计各环节的位移分布
print(f"\n--- 位移分布统计 (全部 {len(pts)} 帧) ---")
d_pxs, d_orthos, d_utms = [], [], []
for i in range(1, len(pts)):
    d_pxs.append(((pts[i].get('cx_px', 0) - pts[i-1].get('cx_px', 0))**2 +
                  (pts[i].get('cy_px', 0) - pts[i-1].get('cy_px', 0))**2)**0.5)
    d_orthos.append(((pts[i].get('cx_ortho', 0) - pts[i-1].get('cx_ortho', 0))**2 +
                     (pts[i].get('cy_ortho', 0) - pts[i-1].get('cy_ortho', 0))**2)**0.5)
    d_utms.append(((pts[i]['E'] - pts[i-1]['E'])**2 +
                   (pts[i]['N'] - pts[i-1]['N'])**2)**0.5)

d_pxs = np.array(d_pxs)
d_orthos = np.array(d_orthos)
d_utms = np.array(d_utms)

print(f"  像素位移 (px):  min={d_pxs.min():.4f}  median={np.median(d_pxs):.4f}  max={d_pxs.max():.4f}  "
      f"<0.01px: {(d_pxs < 0.01).sum()}")
print(f"  ortho位移 (px): min={d_orthos.min():.6f}  median={np.median(d_orthos):.6f}  max={d_orthos.max():.6f}  "
      f"<0.01px: {(d_orthos < 0.01).sum()}")
print(f"  UTM位移 (m):    min={d_utms.min():.6f}  median={np.median(d_utms):.6f}  max={d_utms.max():.6f}  "
      f"<0.01m: {(d_utms < 0.01).sum()}")

# 检查 GSD: 当 ortho 变化 > 0.01px 但 UTM 变化 < 0.01m 时, 估算 GSD
mask = (d_orthos > 0.01) & (d_utms < 0.01)
if mask.any():
    # 这些帧的 ortho 变化了但 UTM 没变
    # 可能是 GeoTIFF 仿射变换精度问题
    idx = np.where(mask)[0]
    print(f"\n  ortho>0.01px 但 UTM<0.01m 的帧数: {mask.sum()}")
    for j in idx[:5]:
        print(f"    frame {pts[j+1]['frame_idx']}: d_ortho={d_orthos[j]:.6f}px, d_utm={d_utms[j]:.8f}m, "
              f"ortho=({pts[j+1].get('cx_ortho',0):.4f}, {pts[j+1].get('cy_ortho',0):.4f})")

# 检查 UTM 零位移帧的 px 和 ortho 位移
utm_zero_mask = d_utms < 0.01
if utm_zero_mask.any():
    print(f"\n  UTM 零位移帧 ({utm_zero_mask.sum()} 帧) 的像素位移统计:")
    print(f"    px 位移:  min={d_pxs[utm_zero_mask].min():.6f}  median={np.median(d_pxs[utm_zero_mask]):.6f}  max={d_pxs[utm_zero_mask].max():.6f}")
    print(f"    ortho位移: min={d_orthos[utm_zero_mask].min():.6f}  median={np.median(d_orthos[utm_zero_mask]):.6f}  max={d_orthos[utm_zero_mask].max():.6f}")

# 检查是否有 cx_px 完全相同的情况
px_zero = d_pxs < 0.001
print(f"\n  cx_px/cy_px 完全相同的帧数 (<0.001px): {px_zero.sum()}")

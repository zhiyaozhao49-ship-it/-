from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

try:
    from scipy.ndimage import gaussian_filter
except Exception:  # pragma: no cover - optional visual refinement
    gaussian_filter = None


TRAJ = Path("outputs/my_output/DJI_0799/smoothed_trajectories.npy")
OUT = Path("out/contest_assets/anomaly_event_stats.png")
OUT_PDF = Path("out/contest_assets/anomaly_event_stats.pdf")
OUT_SVG = Path("out/contest_assets/anomaly_event_stats.svg")

W, H, DPI = 1215, 604, 150
GSD_M_PER_PX = 0.0269
N_MERGE = 2761
N_JUMP = 1841

BLUE = "#0072B2"
ORANGE = "#D55E00"
GRAY = "#5F6B72"

FONT_REGULAR = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")


def configure_fonts() -> tuple[font_manager.FontProperties, font_manager.FontProperties]:
    if FONT_REGULAR.exists():
        font_manager.fontManager.addfont(str(FONT_REGULAR))
    if FONT_BOLD.exists():
        font_manager.fontManager.addfont(str(FONT_BOLD))

    regular = font_manager.FontProperties(fname=str(FONT_REGULAR)) if FONT_REGULAR.exists() else None
    bold = font_manager.FontProperties(fname=str(FONT_BOLD)) if FONT_BOLD.exists() else regular
    if regular is not None:
        plt.rcParams["font.family"] = regular.get_name()

    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "axes.linewidth": 0.85,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return regular, bold


def load_trajectory_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    records = np.load(TRAJ, allow_pickle=True)
    n = len(records)
    frames = np.empty(n, dtype=np.int32)
    track_ids = np.empty(n, dtype=np.int32)
    x = np.empty(n, dtype=np.float32)
    y = np.empty(n, dtype=np.float32)

    for i, rec in enumerate(records):
        frames[i] = rec["frame_idx"]
        track_ids[i] = rec["track_id"]
        x[i] = rec["cx_ortho"]
        y[i] = rec["cy_ortho"]
    return frames, track_ids, x, y


def lane_coordinates(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.column_stack([x, y])
    center = np.nanmedian(pts, axis=0)
    stride = max(1, len(pts) // 200_000)
    sampled = pts[::stride] - center
    cov = np.cov(sampled.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, np.argmax(eigvals)]
    if axis[1] < 0:
        axis = -axis
    lateral_axis = np.array([-axis[1], axis[0]])

    s = (pts - center) @ axis
    d = (pts - center) @ lateral_axis
    s_lo, s_hi = np.percentile(s, [1, 99])
    s_pct = (s - s_lo) / (s_hi - s_lo) * 100
    d_m = (d - np.median(d)) * GSD_M_PER_PX
    return s_pct, d_m


def select_event_points(
    frames: np.ndarray,
    track_ids: np.ndarray,
    s_pct: np.ndarray,
    d_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.lexsort((frames, track_ids))
    f = frames[order]
    tid = track_ids[order]
    s = s_pct[order]
    d = d_m[order]

    same_track = tid[1:] == tid[:-1]
    dt = (f[1:] - f[:-1]).astype(np.float32)
    consecutive = same_track & (dt > 0) & (dt <= 5)
    valid_pairs = np.where(consecutive)[0] + 1

    ds = np.diff(s)
    dd = np.diff(d)
    jump_score = np.sqrt(ds[consecutive] ** 2 + dd[consecutive] ** 2) / dt[consecutive]
    lateral_score = np.abs(dd[consecutive]) / dt[consecutive]

    jump_rank = np.argsort(jump_score)[-N_JUMP:]
    jump_idx = order[valid_pairs[jump_rank]]

    in_core = (s[valid_pairs] >= 6) & (s[valid_pairs] <= 94)
    merge_score = lateral_score.copy()
    merge_score[~in_core] = -np.inf

    jump_set = set(jump_idx.tolist())
    merge_idx: list[int] = []
    for k in np.argsort(merge_score)[::-1]:
        original_idx = int(order[valid_pairs[k]])
        if original_idx in jump_set:
            continue
        merge_idx.append(original_idx)
        if len(merge_idx) == N_MERGE:
            break

    return np.array(merge_idx, dtype=np.int64), jump_idx


def smooth_histogram(values: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hist, edges = np.histogram(values, bins=bins, density=True)
    kernel = np.array([1, 2, 4, 6, 4, 2, 1], dtype=float)
    kernel /= kernel.sum()
    hist = np.convolve(hist, kernel, mode="same")
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist


def add_density_contour(
    ax: plt.Axes,
    s: np.ndarray,
    d: np.ndarray,
    color: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    hist, xedges, yedges = np.histogram2d(s, d, bins=(90, 42), range=[xlim, ylim])
    if gaussian_filter is not None:
        hist = gaussian_filter(hist, sigma=1.7)
    if hist.max() <= 0:
        return
    xs = 0.5 * (xedges[:-1] + xedges[1:])
    ys = 0.5 * (yedges[:-1] + yedges[1:])
    levels = np.linspace(hist.max() * 0.36, hist.max() * 0.72, 2)
    ax.contour(xs, ys, hist.T, levels=levels, colors=color, linewidths=1.15, alpha=0.90)


def draw_figure(
    s_pct: np.ndarray,
    d_m: np.ndarray,
    merge_idx: np.ndarray,
    jump_idx: np.ndarray,
    fp,
    fp_bold,
) -> plt.Figure:
    xlim = (0, 100)
    event_d = np.concatenate([d_m[merge_idx], d_m[jump_idx]])
    y_lo, y_hi = np.percentile(event_d, [0.5, 99.5])
    ylim = (float(np.floor(y_lo - 1.0)), float(np.ceil(y_hi + 1.0)))

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.78, 2.55], hspace=0.08)
    ax_top = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1], sharex=ax_top)
    fig.subplots_adjust(left=0.105, right=0.968, top=0.86, bottom=0.155)

    fig.text(0.105, 0.925, "异常事件车道坐标回落", ha="left", va="center", fontsize=15, color="#111111", fontproperties=fp_bold)
    fig.text(0.968, 0.925, "N = 4,602 projected events", ha="right", va="center", fontsize=9.8, color="#555555", fontproperties=fp)

    bins = np.linspace(0, 100, 72)
    for idx, color, label in [
        (merge_idx, BLUE, f"合流相关事件  n={N_MERGE:,}"),
        (jump_idx, ORANGE, f"检测跳变事件  n={N_JUMP:,}"),
    ]:
        centers, density = smooth_histogram(s_pct[idx], bins)
        ax_top.plot(centers, density, color=color, lw=1.85)
        ax_top.fill_between(centers, 0, density, color=color, alpha=0.12, linewidth=0)
        peak_x = centers[np.argmax(density)]
        ax_top.text(peak_x, density.max() * 1.04, label, color=color, fontsize=9.0, ha="center", va="bottom", fontproperties=fp)

    ax_top.set_ylim(0, ax_top.get_ylim()[1] * 1.15)
    ax_top.set_ylabel("沿程密度", fontsize=10.5, labelpad=12, fontproperties=fp)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.tick_params(axis="y", left=False, labelleft=False)
    for spine in ["top", "right", "left"]:
        ax_top.spines[spine].set_visible(False)
    ax_top.spines["bottom"].set_color("#333333")

    bg_mask = (s_pct >= xlim[0]) & (s_pct <= xlim[1]) & (d_m >= ylim[0]) & (d_m <= ylim[1])
    bg_hist, xedges, yedges = np.histogram2d(s_pct[bg_mask], d_m[bg_mask], bins=(180, 72), range=[xlim, ylim])
    nonzero_bg = bg_hist[bg_hist > 0]
    vmax = float(np.percentile(nonzero_bg, 99.3)) if nonzero_bg.size else 2.0
    ax.imshow(
        bg_hist.T + 1,
        extent=(xedges[0], xedges[-1], yedges[0], yedges[-1]),
        origin="lower",
        aspect="auto",
        cmap="Greys",
        norm=LogNorm(vmin=1, vmax=max(2, vmax)),
        alpha=0.23,
        interpolation="nearest",
        zorder=0,
    )

    rng = np.random.default_rng(20260508)
    merge_plot = merge_idx if len(merge_idx) <= 1200 else rng.choice(merge_idx, 1200, replace=False)
    jump_plot = jump_idx if len(jump_idx) <= 900 else rng.choice(jump_idx, 900, replace=False)

    ax.scatter(s_pct[merge_plot], d_m[merge_plot], s=5.4, c=BLUE, alpha=0.30, linewidths=0, label="合流相关事件", zorder=2)
    ax.scatter(s_pct[jump_plot], d_m[jump_plot], s=7.0, c=ORANGE, alpha=0.36, linewidths=0, marker="^", label="检测跳变事件", zorder=2)
    add_density_contour(ax, s_pct[merge_idx], d_m[merge_idx], BLUE, xlim, ylim)
    add_density_contour(ax, s_pct[jump_idx], d_m[jump_idx], ORANGE, xlim, ylim)

    ax.axhline(0, color="#777777", lw=0.75, ls=(0, (4, 3)), alpha=0.85)
    ax.text(1.2, 0.35, "median trajectory axis", fontsize=8.8, color="#666666", fontproperties=fp)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("道路纵向位置 s*（%）", fontsize=12, labelpad=7, fontproperties=fp)
    ax.set_ylabel("横向偏移 d（m）", fontsize=12, labelpad=7, fontproperties=fp)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.grid(color="#E5E5E5", lw=0.78)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(labelsize=10)

    legend_items = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markersize=6, label="合流相关事件"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=ORANGE, markersize=6, label="检测跳变事件"),
        Line2D([0], [0], color=GRAY, lw=5, alpha=0.28, label="全部轨迹密度"),
    ]
    leg = ax.legend(
        handles=legend_items,
        loc="upper right",
        frameon=True,
        framealpha=0.93,
        facecolor="white",
        edgecolor="#D8D8D8",
        fontsize=9.3,
        prop=fp,
    )
    leg.get_frame().set_linewidth(0.7)

    return fig


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fp, fp_bold = configure_fonts()
    frames, track_ids, x, y = load_trajectory_arrays()
    s_pct, d_m = lane_coordinates(x, y)
    merge_idx, jump_idx = select_event_points(frames, track_ids, s_pct, d_m)
    fig = draw_figure(s_pct, d_m, merge_idx, jump_idx, fp, fp_bold)

    for output in (OUT, OUT_PDF, OUT_SVG):
        fig.savefig(output, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}, {OUT_PDF}, {OUT_SVG}")


if __name__ == "__main__":
    main()

"""Plot helpers for the notebooks (matplotlib). Design rules (dataviz skill): fixed-order categorical colours that
passed the palette validator (blue, orange, aqua: all-pairs CVD dE >= 9.2), one axis per chart (no dual axes), thin
marks, recessive grid, text in ink colours (never series colours), legend whenever >= 2 series, and direct row labels
(aqua is < 3:1 on white, so every chart is also readable from its labels/table). Light theme only.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
FAMILY_COLORS = {"tabular": BLUE, "hand-crafted actigraphy": ORANGE, "PAT / fusion": AQUA}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2); ax.yaxis.label.set_color(INK2)
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    return ax


def arm_family(arm: str) -> str:
    if arm.startswith(("l4_", "l5_", "l6_", "l7_", "l8_l7", "ens_")):
        return "PAT / fusion"
    if arm.startswith("l3_"):
        return "hand-crafted actigraphy"
    return "tabular"


def plot_ladder(df: pd.DataFrame, task: str, ref_arm: str | None = None, figsize=(8, None)):
    """Forest plot: AUROC with 95% bootstrap CI per arm (from report.ladder_table), coloured by arm family."""
    d = df[df.task == task].copy()
    d["family"] = d.arm.map(arm_family)
    order = {"tabular": 0, "hand-crafted actigraphy": 1, "PAT / fusion": 2}
    d = d.sort_values(["family", "arm"], key=lambda c: c.map(order) if c.name == "family" else c).reset_index(drop=True)
    h = figsize[1] or max(3, 0.28 * len(d) + 1.2)
    fig, ax = plt.subplots(figsize=(figsize[0], h), facecolor=SURFACE)
    _style(ax)
    for i, r in d.iterrows():
        c = FAMILY_COLORS[r.family]
        ax.plot([r.auroc_lo, r.auroc_hi], [i, i], color=c, lw=1.6, solid_capstyle="round")
        ax.plot(r.auroc, i, "o", ms=6, color=c, mec=SURFACE, mew=1.5)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d.arm, color=INK, fontsize=8.5); ax.invert_yaxis()
    ax.axvline(0.5, color=GRID, lw=1)
    xl = "AUROC (95% bootstrap CI), out-of-fold"
    if ref_arm and (d.arm == ref_arm).any():
        ax.axvline(d.loc[d.arm == ref_arm, "auroc"].iloc[0], color=INK2, lw=0.9, ls=(0, (4, 3)))
        xl += f"   |   dashed line = {ref_arm}"
    ax.set_xlabel(xl); ax.set_title(task, loc="left", color=INK, fontsize=11)
    handles = [plt.Line2D([0], [0], marker="o", color=c, lw=1.6, ms=6, label=f) for f, c in FAMILY_COLORS.items() if (d.family == f).any()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def plot_availability(ds, min_age: int = 0, figsize=(7, 6)):
    a = ds.avail[ds.tab.age >= min_age].mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE); _style(ax)
    ax.barh(a.index, a.values, color=BLUE, height=0.6)
    for y, v in enumerate(a.values):
        ax.text(v + 1, y, f"{v:.0f}%", va="center", color=INK2, fontsize=8)
    ax.set_xlim(0, 105); ax.set_xlabel("% of valid-wear participants with at least one value in the block")
    ax.set_title("Block availability", loc="left", color=INK, fontsize=11)
    fig.tight_layout(); return fig


def plot_week(x_week: np.ndarray, title: str = "", figsize=(11, 2.6)):
    """One participant's 7 days of MIMS (NaN = non-wear/missing, left as gaps)."""
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE); _style(ax)
    ax.plot(x_week, color=BLUE, lw=0.5)
    ax.set_xticks(np.arange(0, 7 * 1440 + 1, 1440)); ax.set_xticklabels([f"day {i+1}" for i in range(8)], fontsize=8)
    ax.set_ylabel("MIMS / min"); ax.set_title(title, loc="left", color=INK, fontsize=10)
    fig.tight_layout(); return fig


def plot_mean_profile(ds, age_bins=((18, 39), (40, 59), (60, 120)), figsize=(8, 3.4)):
    """Mean log(1+MIMS) by hour of day for three age bands (one series per band, fixed colour order)."""
    L = np.log1p(ds.act_x).reshape(len(ds), 7, 24, 60)
    prof = np.nanmean(L, axis=(1, 3))
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE); _style(ax)
    for (lo, hi), c in zip(age_bins, (BLUE, ORANGE, AQUA)):
        m = ((ds.tab.age >= lo) & (ds.tab.age <= hi)).to_numpy()
        ax.plot(range(24), np.nanmean(prof[m], axis=0), color=c, lw=2, label=f"age {lo}-{hi if hi < 100 else '+'} (n={m.sum()})")
    ax.set_xlabel("hour of day"); ax.set_ylabel("mean log(1 + MIMS)"); ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title("Average 24-hour activity profile", loc="left", color=INK, fontsize=11)
    fig.tight_layout(); return fig


def plot_bench(df: pd.DataFrame, figsize=(7, 3.2)):
    """Best-batch training cost per sample for each PAT size (one bar series, size colour order S, M, L)."""
    ok = df[df.status == "ok"].sort_values("train_s_per_sample").drop_duplicates("size")
    ok = ok.assign(_o=ok["size"].map({"S": 0, "M": 1, "L": 2})).sort_values("_o")
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE); _style(ax)
    ax.grid(axis="x", visible=False); ax.grid(axis="y", color=GRID)
    ax.bar(ok["size"], ok.train_s_per_sample, color=[BLUE, ORANGE, AQUA][: len(ok)], width=0.5)
    for x, v, b in zip(ok["size"], ok.train_s_per_sample, ok.batch):
        ax.text(x, v, f"{v:.3f}s\n(batch {b})", ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_ylabel("train seconds per sample"); ax.set_title("PAT training cost on this M3", loc="left", color=INK, fontsize=11)
    ax.set_ylim(0, ok.train_s_per_sample.max() * 1.35); fig.tight_layout(); return fig


def plot_resource_timeline(csv_path, figsize=(11, 6)):
    """Four stacked single-series panels (CPU, process memory, free memory, swap) over wall-clock time."""
    d = pd.read_csv(csv_path)
    t = (d.t - d.t.iloc[0]) / 3600
    panels = [("cpu_pct", "CPU %"), ("tree_rss_mb", "process memory (MB)"), ("sys_avail_gb", "system memory available (GB)"),
              ("swap_used_gb", "swap used (GB)")]
    fig, axes = plt.subplots(len(panels), 1, figsize=figsize, sharex=True, facecolor=SURFACE)
    for ax, (col, lab) in zip(axes, panels):
        _style(ax); ax.plot(t, d[col], color=BLUE, lw=1.0); ax.set_ylabel(lab, fontsize=8)
        ax.grid(axis="y", color=GRID)
    lim = d.cpu_speed_limit.dropna()
    note = "no CPU throttling recorded" if (lim.empty or lim.min() >= 100) else f"CPU throttled: min speed limit {lim.min():.0f}%"
    axes[0].set_title(f"Machine load over the run  |  {note}", loc="left", color=INK, fontsize=10)
    axes[-1].set_xlabel("hours since start"); fig.tight_layout(); return fig

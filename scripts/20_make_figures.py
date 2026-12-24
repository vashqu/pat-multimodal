"""Manuscript figures from the frozen TV1 outputs. Plot only; no model fits, nothing recomputed.

Inputs : outputs/temporal_2011_v1_gpu/{TV1_contrasts,TV1_performance}.csv
Outputs: figures/fig_*.{png,pdf}
Label encoding is colour AND marker, so it survives greyscale/CVD:
  evidence of improvement = blue filled circle; uncertain = orange diamond; no demonstrated improvement = grey open square.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs" / "temporal_2011_v1_gpu"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#efefef"
STYLE = {
    "evidence of improvement": dict(color="#257de0", marker="o", mfc="#257de0", short="Evidence of improvement"),
    "uncertain": dict(color="#f47230", marker="D", mfc="#f47230", short="Uncertain"),
    "no demonstrated improvement": dict(color="#8a8a8a", marker="s", mfc="white", short="No demonstrated improvement"),
}
TASKS = ["depression", "ssri", "benzo", "sleep_disorder", "sleep_abnormal"]
TASK_NAME = {"depression": "Depression", "ssri": "SSRI use", "benzo": "Benzodiazepine use",
             "sleep_disorder": "Sleep disorder", "sleep_abnormal": "Abnormal sleep"}
CON_NAME = {"V-C1": "V-C1  activity+tab vs tab", "V-C2": "V-C2  PAT-S+tab vs tab",
            "V-E1": "V-E1  PAT-S vs activity", "V-E2": "V-E2  PAT-L+tab vs tab", "V-E3": "V-E3  PAT-L vs activity"}
CONTAM = {"V-C2", "V-E1", "V-E2", "V-E3"}      # contrasts involving a PAT arm (pretraining contamination)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def legend_handles():
    from matplotlib.lines import Line2D
    return [Line2D([], [], ls="", marker=s["marker"], mfc=s["mfc"], mec=s["color"], color=s["color"], ms=6,
                   label=s["short"]) for s in STYLE.values()]


c = pd.read_csv(RUN / "TV1_contrasts.csv")
p = pd.read_csv(RUN / "TV1_performance.csv")

# ---- Figure 2: forest of validation contrasts --------------------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(10.5, 3.3), sharey=True, sharex=True)
order = list(CON_NAME)
for ax, t in zip(axes, TASKS):
    d = c[c.task == t].set_index("contrast").loc[order]
    for y, (k, r) in enumerate(d.iterrows()):
        s = STYLE[r.label]
        ax.plot([r.d_auroc_lo, r.d_auroc_hi], [y, y], color=s["color"], lw=1.4, solid_capstyle="butt")
        ax.plot(r.d_auroc, y, ls="", marker=s["marker"], mfc=s["mfc"], mec=s["color"], color=s["color"], ms=6)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(TASK_NAME[t], fontsize=8.5, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([CON_NAME[k] + ("*" if k in CONTAM else "") for k in order])
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.065, 0.065)
axes[0].axhspan(-0.5, 1.5, color="#f3f6fb", zorder=0)           # primary family (depression V-C1, V-C2)
axes[0].text(-0.062, -0.38, "primary", fontsize=6.5, color=INK2, va="top")
fig.supxlabel("Δ AUROC in the 2011–12 validation cohort (95 % paired bootstrap CI, 10,000 replicates)", y=-0.02,
              fontsize=8, color=INK2)
fig.legend(handles=legend_handles(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07),
           fontsize=8)
fig.text(0.0, -0.09, "* involves a PAT arm; PAT weights were pretrained on 2011–12 actigraphy (unlabelled), so these "
         "estimates may be optimistic.\nOnly the depression primary family is Holm-adjusted; other panels are "
         "unadjusted. V-E1–V-E3 are exploratory.", fontsize=7, color=INK2, ha="left", va="top")
save(fig, "fig_forest_validation")

# ---- Figure 3: development vs validation Δ AUROC ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.6, 4.4))
lim = (-0.07, 0.075)
ax.plot(lim, lim, color=INK2, lw=0.8, ls=(0, (4, 3)))
ax.axhline(0, color=GRID, lw=0.8, zorder=0)
ax.axvline(0, color=GRID, lw=0.8, zorder=0)
for _, r in c.iterrows():
    s = STYLE[r.label]
    ax.plot([r.dev_lo, r.dev_hi], [r.d_auroc, r.d_auroc], color=s["color"], lw=0.7, alpha=0.45, zorder=1)
    ax.plot([r.dev_d_auroc, r.dev_d_auroc], [r.d_auroc_lo, r.d_auroc_hi], color=s["color"], lw=0.7, alpha=0.45,
            zorder=1)
    ax.plot(r.dev_d_auroc, r.d_auroc, ls="", marker=s["marker"], mfc=s["mfc"], mec=s["color"], color=s["color"],
            ms=5.5, zorder=3)
prim = c[(c.task == "depression") & c.contrast.isin(["V-C1", "V-C2"])]
ax.plot(prim.dev_d_auroc, prim.d_auroc, ls="", marker="o", ms=12, mfc="none", mec=INK, mew=1.0, zorder=4)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_aspect("equal")
ax.set_xlabel("Δ AUROC in development (2013–14, nested CV)")
ax.set_ylabel("Δ AUROC in validation (2011–12)")
from matplotlib.lines import Line2D
ring = Line2D([], [], ls="", marker="o", ms=10, mfc="none", mec=INK, mew=1.0, label="Primary family (depression V-C1, V-C2)")
ax.legend(handles=legend_handles() + [ring], loc="lower right", frameon=False, fontsize=7, title="Validation label",
          title_fontsize=7)
ax.text(0.03, 0.97, "dashed line: same effect in both cycles", transform=ax.transAxes, fontsize=7, color=INK2,
        va="top")
save(fig, "fig_dev_vs_validation")

# ---- Figure 4: AUROC by arm, development CV vs validation ---------------------------------------------------------
ARM_ORDER = ["l0_demo__lr", "l1_ses__lr", "l2_tab__lr", "l2_tab__hgb", "l3_act__lr", "l3_tab_act__lr",
             "l4_probe_S__lr", "l4_probe_tab_S__lr", "l4_probe_L__lr", "l4_probe_tab_L__lr"]
ARM_NAME = {"l0_demo__lr": "L0 demographics", "l1_ses__lr": "L1 + SES", "l2_tab__lr": "L2 tabular (LR)",
            "l2_tab__hgb": "L2 tabular (HGB)", "l3_act__lr": "L3 activity", "l3_tab_act__lr": "L3 tab + activity",
            "l4_probe_S__lr": "PAT-S probe", "l4_probe_tab_S__lr": "PAT-S probe + tab", "l4_probe_L__lr": "PAT-L probe",
            "l4_probe_tab_L__lr": "PAT-L probe + tab"}
fig, axes = plt.subplots(1, 5, figsize=(10.5, 3.6), sharey=True)
for ax, t in zip(axes, TASKS):
    d = p[p.task == t].set_index("arm").loc[ARM_ORDER]
    for y, (k, r) in enumerate(d.iterrows()):
        ax.plot([r.auroc_val_lo, r.auroc_val_hi], [y, y], color="#257de0", lw=1.3, solid_capstyle="butt")
        ax.plot(r.auroc_val, y, ls="", marker="o", color="#257de0", ms=5.5, zorder=3)
        ax.plot(r.auroc_dev_cv, y, ls="", marker="s", mfc="white", mec="#8a8a8a", ms=5, zorder=3)
    ax.set_title(TASK_NAME[t], fontsize=8.5, color=INK)
    ax.set_yticks(range(len(ARM_ORDER)))
    ax.set_yticklabels([ARM_NAME[k] for k in ARM_ORDER])
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0.5, 0.85)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], ls="", marker="o", color="#257de0", ms=6, label="Validation 2011–12 (95 % CI)"),
                    Line2D([], [], ls="", marker="s", mfc="white", mec="#8a8a8a", ms=6,
                           label="Development 2013–14 (nested-CV AUROC)")],
           loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=8)
fig.supxlabel("AUROC", y=-0.02, fontsize=8, color=INK2)
fig.text(0.0, -0.07, "PAT arms: encoder pretrained (unlabelled) on 2011–12 actigraphy, so validation values for PAT "
         "arms may be optimistic.", fontsize=7, color=INK2, ha="left", va="top")
save(fig, "fig_auroc_by_arm")
print("wrote", sorted(x.name for x in OUT.iterdir()))

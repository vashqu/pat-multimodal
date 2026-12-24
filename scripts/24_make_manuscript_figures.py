"""Manuscript figures (TMLR draft). Plot only: no model fits, nothing re-estimated. Every number is read from frozen CSVs.

Inputs
  outputs/scientific_main_v3/report/{ladder,contrasts}__mean-within-fold__common__p_cal.csv   (registered C1/C2, v3 arms)
  outputs/exploratory_a_v1/A1_contrasts.csv                                                  (PAT-L arms, E-A1a/b/d)
  outputs/exploratory_c_v1/{C1_encoding,C1_contrasts,C2_variants,C2_did}.csv                (plan C)
  outputs/temporal_2011_v1_gpu/TV1_contrasts.csv                                             (appendix)
Outputs
  paper/figures/fig{2..5}_*.pdf, figS{1,2}_*.pdf (+ PNG previews)

Encoding
  representation -> colour (fixed order, first three validated categorical slots): Handcrafted blue, PAT-S orange,
  PAT-L aqua; routine tabular (L2) -> ink.
  evidence label -> marker fill in ink, never hue: filled = evidence, half-filled = uncertain, open = none.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
O = ROOT / "outputs"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
REP_COL = {"HAND": "#257de0", "PAT_S": "#f47230", "PAT_L": "#00b894"}
REP_NAME = {"HAND": "Handcrafted", "PAT_S": "PAT-S", "PAT_L": "PAT-L"}
TASKS = ["depression", "ssri", "benzo", "sleep_disorder", "sleep_abnormal"]
TASK_NAME = {"depression": "Depression\n(primary)", "ssri": "SSRI use", "benzo": "Benzodiazepine use",
             "sleep_disorder": "Sleep disorder", "sleep_abnormal": "Sleep abnormality"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0, "pdf.fonttype": 42, "legend.frameon": False})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def label_kind(label: str) -> str:
    l = str(label)
    if l.startswith("evidence"):
        return "evidence"
    if l.startswith("uncertain"):
        return "uncertain"
    return "none"


def mark(ax, x, y, kind, color=INK, ms=5.5):
    """Evidence label as marker fill: filled / half (left) / open."""
    if kind == "evidence":
        ax.plot(x, y, "o", ms=ms, mfc=color, mec=color, zorder=3)
    elif kind == "uncertain":
        ax.plot(x, y, "o", ms=ms, mfc=color, mec=color, fillstyle="left", markerfacecoloralt="white", zorder=3)
    else:
        ax.plot(x, y, "o", ms=ms, mfc="white", mec=color, zorder=3)


def label_legend():
    return [Line2D([], [], ls="", marker="o", ms=5.5, mfc=INK, mec=INK, label="evidence of a difference"),
            Line2D([], [], ls="", marker="o", ms=5.5, mfc=INK, mec=INK, fillstyle="left", markerfacecoloralt="white",
                   label="uncertain"),
            Line2D([], [], ls="", marker="o", ms=5.5, mfc="white", mec=INK, label="no demonstrated difference")]


def secondary_label(lo, hi, p):
    """Frozen rule (FINDINGS §3): CI excludes 0 and p < 0.05 in the same direction -> evidence; one -> uncertain."""
    ci = (lo > 0) or (hi < 0)
    pt = p < 0.05
    return "evidence" if (ci and pt) else ("uncertain" if (ci or pt) else "none")


# ------------------------------------------------------------------ inputs
lad = pd.read_csv(O / "scientific_main_v3/report/ladder__mean-within-fold__common__p_cal.csv")
lad = lad.set_index(["task", "arm"]).auroc
con = pd.read_csv(O / "scientific_main_v3/report/contrasts__mean-within-fold__common__p_cal.csv")
a1 = pd.read_csv(O / "exploratory_a_v1/A1_contrasts.csv")
a1k = a1.set_index(["task", "contrast"])

# ================================================================== Fig 2: AUROC ladder (point estimates)
ROWS = [("Activity only", None),
        ("Handcrafted", ("HAND", lambda t: lad[(t, "l3_act__lr")])),
        ("PAT-S probe", ("PAT_S", lambda t: lad[(t, "l4_probe_S__lr")])),
        ("PAT-L probe", ("PAT_L", lambda t: a1k.loc[(t, "E-A1b")].auroc_a)),
        ("Covariates (L2)", None),
        ("L2 alone", ("L2", lambda t: lad[(t, "l2_tab__lr")])),
        ("L2 + Handcrafted", ("HAND", lambda t: lad[(t, "l3_tab_act__lr")])),
        ("L2 + PAT-S probe", ("PAT_S", lambda t: lad[(t, "l4_probe_tab_S__lr")])),
        ("L2 + PAT-L probe", ("PAT_L", lambda t: a1k.loc[(t, "E-A1a")].auroc_a))]
fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.55), sharey=True)
for ax, t in zip(axes, TASKS):
    for y, (name, spec) in enumerate(ROWS):
        if spec is None:
            continue
        rep, f = spec
        v = float(f(t))
        col = INK if rep == "L2" else REP_COL[rep]
        ax.plot([0.5, v], [y, y], color=GRID, lw=0.8, zorder=1)
        ax.plot(v, y, "o", ms=5, mfc=col, mec="white", mew=0.8, zorder=3)
        ax.text(v + 0.006, y, f"{v:.3f}".lstrip("0"), va="center", fontsize=6, color=INK2)
    l2 = float(lad[(t, "l2_tab__lr")])
    ax.axvline(l2, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_title(TASK_NAME[t], fontsize=7.5)
    ax.set_xlim(0.5, 0.85)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8])
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
axes[0].set_yticks(range(len(ROWS)))
axes[0].set_yticklabels([n for n, _ in ROWS])
for i, (n, s) in enumerate(ROWS):
    if s is None:
        axes[0].get_yticklabels()[i].set_fontweight("bold")
axes[0].invert_yaxis()
fig.supxlabel("AUROC (mean within fold, 5 repeats × 5 folds); dashed line = L2 alone", fontsize=7, color=INK2, y=-0.04)
save(fig, "fig2_auroc_ladder")

# ================================================================== Fig 3: key contrasts by task
c12 = con[con.contrast.isin(["C1", "C2"])].set_index(["task", "contrast"])
FROWS = [  # (label, getter -> (d, lo, hi, kind), colour, group)
    ("PAT-L vs Handcrafted", "alone"),
    ("L2 + Handcrafted vs L2", "C1"),
    ("L2 + PAT-S vs L2", "C2"),
    ("L2 + PAT-L vs L2", "E-A1d"),
    ("L2 + PAT-L vs L2 + Handcrafted", "E-A1a"),
]
ROWCOL = {"alone": REP_COL["PAT_L"], "C1": REP_COL["HAND"], "C2": REP_COL["PAT_S"], "E-A1d": REP_COL["PAT_L"],
          "E-A1a": REP_COL["PAT_L"]}


def contrast_values(t, key):
    if key in ("C1", "C2"):
        r = c12.loc[(t, key)]
        p = r.p_holm_primary if t == "depression" else r.cvt_p_approx    # primary: Holm over the 5 registered
        return r.d_auroc, r.d_auroc_lo, r.d_auroc_hi, secondary_label(r.d_auroc_lo, r.d_auroc_hi, p)
    k = "E-A1b" if key == "alone" else key
    r = a1k.loc[(t, k)]
    return r.d_auroc, r.d_auroc_lo, r.d_auroc_hi, label_kind(r.label)


fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.1), sharey=True, sharex=True)
for ax, t in zip(axes, TASKS):
    for y, (name, key) in enumerate(FROWS):
        d, lo, hi, kind = contrast_values(t, key)
        ax.plot([lo, hi], [y, y], color=ROWCOL[key], lw=1.3, solid_capstyle="butt", zorder=2)
        mark(ax, d, y, kind, color=ROWCOL[key])
    ax.axvline(0, color=INK2, lw=0.6)
    ax.axhline(0.5, color=GRID, lw=0.6)
    ax.set_title(TASK_NAME[t], fontsize=7.5)
    ax.set_xlim(-0.025, 0.075)
    ax.set_xticks([0, 0.025, 0.05])
    ax.set_xticklabels(["0", ".025", ".05"])
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
axes[0].set_yticks(range(len(FROWS)))
axes[0].set_yticklabels([n for n, _ in FROWS])
axes[0].invert_yaxis()
fig.supxlabel("Δ AUROC (95% paired bootstrap CI, 10,000 replicates)", fontsize=7, color=INK2, y=-0.06)
fig.legend(handles=label_legend(), loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.1), fontsize=7)
save(fig, "fig3_contrasts")

# ================================================================== Fig 4: redundancy (plan C)
var = pd.read_csv(O / "exploratory_c_v1/C2_variants.csv").set_index(["rep", "variant"])
did = pd.read_csv(O / "exploratory_c_v1/C2_did.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.0), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.9})
REPS = ["HAND", "PAT_S", "PAT_L"]
for y, rep in enumerate(REPS):
    raw, res = var.loc[(rep, "raw")], var.loc[(rep, "res_all")]
    col = REP_COL[rep]
    ax1.annotate("", xy=(res.auroc, y), xytext=(raw.auroc, y),
                 arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, shrinkA=4, shrinkB=4, mutation_scale=7))
    for r, m, dy in ((raw, "o", -0.18), (res, "s", 0.18)):
        ax1.plot([r.auroc_lo, r.auroc_hi], [y + dy, y + dy], color=col, lw=1.0, alpha=0.8)
        ax1.plot(r.auroc, y + dy, m, ms=4.8, mfc=col, mec="white", mew=0.6, zorder=3)
        ax1.text(r.auroc_hi + 0.004, y + dy, f"{r.auroc:.3f}", va="center", fontsize=6, color=INK2)
ax1.axvline(0.5, color=INK2, lw=0.6, ls=(0, (2, 2)))
ax1.text(0.5, -0.75, "chance", fontsize=6, color=INK2, ha="center")
ax1.set_yticks(range(3))
ax1.set_yticklabels([REP_NAME[r] for r in REPS])
ax1.set_ylim(2.6, -0.8)
ax1.set_xlim(0.45, 0.72)
ax1.set_xlabel("Depression AUROC (95% CI)", color=INK2)
ax1.set_title("a  Removing L2 covariate information (linear residualisation)", loc="left", fontsize=7.5)
ax1.grid(axis="x", color=GRID, lw=0.5)
ax1.set_axisbelow(True)

drows = [("PAT-L − Handcrafted", "DiD PAT_L vs HAND", "PAT_L"), ("PAT-S − Handcrafted", "DiD PAT_S vs HAND", "PAT_S")]
for y, (name, key, rep) in enumerate(drows):
    r = did.set_index("contrast").loc[key]
    col = REP_COL[rep]
    ax2.plot([r.lo, r.hi], [y, y], color=col, lw=1.3, solid_capstyle="butt")
    mark(ax2, r.did, y, label_kind(r.label), color=col)
    ax2.text(0.062, y, f"gap {r.gap_raw:+.3f} → {r.gap_res_all:+.3f}", va="center", fontsize=6, color=INK2)
ax2.axvline(0, color=INK2, lw=0.6)
ax2.set_yticks(range(2))
ax2.set_yticklabels([n for n, _, _ in drows])
ax2.set_ylim(1.6, -0.6)
ax2.set_xlim(-0.05, 0.06)
ax2.set_xticks([-0.04, -0.02, 0, 0.02, 0.04]); ax2.set_xticklabels(["-.04", "-.02", "0", ".02", ".04"])
ax2.set_xlabel("Difference-in-differences of AUROC (95% CI)", color=INK2)
ax2.set_title("b  Change in the gap to Handcrafted", loc="left", fontsize=7.5)
ax2.grid(axis="x", color=GRID, lw=0.5)
ax2.set_axisbelow(True)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, mfc=INK2, mec="white", label="activity only"),
                    Line2D([], [], ls="", marker="s", ms=4.8, mfc=INK2, mec="white", label="L2 information removed")]
           + label_legend()[0:3], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.16), fontsize=6.5)
save(fig, "fig4_redundancy")

# ================================================================== Fig 5: covariate encoding (C1)
enc = pd.read_csv(O / "exploratory_c_v1/C1_encoding.csv")
enc = enc[~enc.permuted_control]
cc = pd.read_csv(O / "exploratory_c_v1/C1_contrasts.csv")
cl = cc[cc.contrast == "PAT_L - HAND"].set_index("target")
TNAME = {"age": "Age", "male": "Male sex", "income_poverty_ratio": "Income-to-poverty ratio",
         "education_college": "Some college or more", "married_partner": "Married / partner",
         "food_secure_full": "Full food security", "bmi": "BMI", "waist": "Waist circumference",
         "grip_kg": "Grip strength", "cotinine": "Serum cotinine", "hypertension_told": "Hypertension (told)",
         "diabetes_told": "Diabetes (told)", "comorbidity_count": "Comorbidity count", "hba1c": "HbA1c"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"wspace": 1.05})
for ax, (metric, xlim, chance) in zip(axes, [("R2", (0, 0.6), 0.0), ("AUROC", (0.5, 0.78), 0.5)]):
    e = enc[enc.metric == metric]
    order = e[e.rep == "PAT_L"].sort_values("value_mwf").target.tolist()[::-1]
    for y, t in enumerate(order):
        vals = e[e.target == t].set_index("rep").value_mwf
        ax.plot([vals.min(), vals.max()], [y, y], color=GRID, lw=1.5, zorder=1)
        for rep in REPS:
            ax.plot(vals[rep], y, "o", ms=5, mfc=REP_COL[rep], mec="white", mew=0.7, zorder=3)
    labels = [TNAME[t] + ("" if cl.loc[t].p_holm_family < 0.05 and label_kind(cl.loc[t].label) == "evidence"
                          else " †") for t in order]
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel(("Out-of-sample R²" if metric == "R2" else "Out-of-sample AUROC") + " (permuted control ≈ "
                  + ("0)" if metric == "R2" else "0.5)"), color=INK2)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
axes[0].set_title("a  Continuous covariates", loc="left", fontsize=7.5)
axes[1].set_title("b  Binary covariates", loc="left", fontsize=7.5)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, mfc=REP_COL[r], mec="white", label=REP_NAME[r])
                    for r in REPS], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=7)
save(fig, "fig5_encoding")

# ================================================================== Fig S1: group variants (descriptive)
GV = [("res_demo", "Demographics"), ("res_ses", "Socioeconomic"), ("res_body", "Body size / strength"),
      ("res_behav", "Tobacco / substance"), ("res_health", "Clinical / labs"), ("res_all", "All L2 blocks"),
      ("res_all_ols", "All L2 blocks (near-OLS)"), ("res_noise", "Noise control")]
fig, ax = plt.subplots(figsize=(4.6, 2.6))
off = {"HAND": -0.22, "PAT_S": 0.0, "PAT_L": 0.22}
for y, (v, name) in enumerate(GV):
    for rep in REPS:
        r = var.loc[(rep, v)]
        ax.plot([r.d_lo, r.d_hi], [y + off[rep]] * 2, color=REP_COL[rep], lw=1.0)
        ax.plot(r.d_vs_raw, y + off[rep], "o", ms=4, mfc=REP_COL[rep], mec="white", mew=0.6, zorder=3)
ax.axvline(0, color=INK2, lw=0.6)
ax.axhline(4.5, color=GRID, lw=0.6)
ax.set_yticks(range(len(GV)))
ax.set_yticklabels([n for _, n in GV])
ax.invert_yaxis()
ax.set_xlabel("Δ depression AUROC vs activity only (95% CI); groups overlap, not additive", color=INK2)
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, mfc=REP_COL[r], mec="white", label=REP_NAME[r])
                    for r in REPS], loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.06), fontsize=6.5)
save(fig, "figS1_group_variants")

# ================================================================== Fig S2: TV1 (2011-12), same encoding
tv = pd.read_csv(O / "temporal_2011_v1_gpu/TV1_contrasts.csv")
CON = [("V-C1", "L2 + Handcrafted vs L2", "HAND", False), ("V-C2", "L2 + PAT-S vs L2 *", "PAT_S", True),
       ("V-E2", "L2 + PAT-L vs L2 *", "PAT_L", True), ("V-E1", "PAT-S vs Handcrafted (alone) *", "PAT_S", True),
       ("V-E3", "PAT-L vs Handcrafted (alone) *", "PAT_L", True)]
fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.0), sharey=True, sharex=True)
for ax, t in zip(axes, TASKS):
    d = tv[tv.task == t].set_index("contrast")
    for y, (k, name, rep, _) in enumerate(CON):
        r = d.loc[k]
        ax.plot([r.d_auroc_lo, r.d_auroc_hi], [y, y], color=REP_COL[rep], lw=1.3, solid_capstyle="butt")
        mark(ax, r.d_auroc, y, label_kind(r.label), color=REP_COL[rep])
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_title(TASK_NAME[t], fontsize=7.5)
    ax.set_xlim(-0.07, 0.07)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
axes[0].set_yticks(range(len(CON)))
axes[0].set_yticklabels([c[1] for c in CON])
axes[0].invert_yaxis()
fig.supxlabel("Δ AUROC in NHANES 2011–12 (95% paired bootstrap CI). * PAT weights saw 2011–12 actigraphy in "
              "pretraining (contaminated).", fontsize=6.5, color=INK2, y=-0.08)
fig.legend(handles=label_legend(), loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.12), fontsize=7)
save(fig, "figS2_temporal_2011")

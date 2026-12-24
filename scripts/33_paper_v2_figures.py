"""Figures of paper version 2 -> paper_v2/figures/ (PDF + PNG preview). Plot only: reads result files, estimates nothing.

  fig2_activity_alone   Q1: PAT minus handcrafted features, and PAT-L minus the controls without pretraining
  fig3_ladder           Q2: gain from activity on top of six growing covariate sets
  fig4_residual         Q3, Q4: AUROC before and after removing covariate information; change in the gap to handcrafted features
  fig5_encoding         Q4: decoding of 14 covariates
  figS1_groups          residualisation on single covariate groups (original penalty grid)
  figS2_cycles          the same contrasts in 2013-14 and 2011-12
  figS3_decision        decision curves

Colour = representation, in fixed order (Handcrafted, PAT-S, PAT-M, PAT-L; checked for colour-vision deficiency, all pairs). L2 = ink.
Marker fill = label: filled = evidence, half = uncertain, open = no demonstrated difference.

    PYTHONPATH=. .venv/bin/python scripts/33_paper_v2_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                                          # noqa: E402
import numpy as np                                                                                       # noqa: E402
import pandas as pd                                                                                      # noqa: E402
from matplotlib.lines import Line2D                                                                      # noqa: E402

from pat_mm.paths import OUTPUTS, ROOT                                                                   # noqa: E402

N, X, PC, TV = (OUTPUTS / d for d in ("paper_v2", "exploratory_e_v3", "exploratory_c_v1", "temporal_2011_v1_gpu"))
OUT = ROOT / "paper_v2" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"HAND": "#257de0", "PAT_S": "#f47230", "PAT_M": "#c2458f", "PAT_L": "#00b894"}
REP = {"HAND": "Handcrafted", "PAT_S": "PAT-S", "PAT_M": "PAT-M", "PAT_L": "PAT-L"}
TASKS = {"depression": "Depression", "ssri": "SSRI use", "benzo": "Benzodiazepine use", "sleep_disorder": "Sleep disorder", "sleep_abnormal": "Sleep abnormality"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "legend.frameon": False})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


kind = lambda label: "evidence" if str(label).startswith("evidence") else "uncertain" if str(label).startswith("uncertain") else "none"


def mark(ax, x, y, label, color, ms=5.2, m="o"):
    """Label as marker fill: filled / left half / open."""
    k = kind(label)
    kw = {"mfc": color} if k == "evidence" else {"mfc": color, "fillstyle": "left", "markerfacecoloralt": "white"} if k == "uncertain" else {"mfc": "white"}
    ax.plot(x, y, m, ms=ms, mec=color, mew=0.9, zorder=4, **kw)


def fills():
    k = dict(ls="", marker="o", ms=5.2, mec=INK, mew=0.9)
    return [Line2D([], [], mfc=INK, label="evidence", **k), Line2D([], [], mfc=INK, fillstyle="left", markerfacecoloralt="white", label="uncertain", **k),
            Line2D([], [], mfc="white", label="no demonstrated difference", **k)]


dots = lambda reps: [Line2D([], [], ls="-", lw=1.2, marker="o", ms=5, color=COL[r], label=REP[r]) for r in reps]


def light_grid(ax, axis):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


con = pd.read_csv(N / "contrasts.csv").set_index(["contrast", "task"])
inc = pd.read_csv(X / "E2_increments.csv").set_index(["task", "step", "a", "b"]).sort_index()
ec = pd.read_csv(X / "E3_contrasts.csv").query("grid == 'wide'").set_index(["contrast", "task"])
ea = pd.read_csv(X / "E3_auroc.csv").query("grid == 'wide'").set_index(["cell", "task"]).auroc

# ================================================================== Fig 2: activity alone (Q1)
fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.25), sharey=True, sharex=True)
ROWS = [("PAT minus handcrafted", None), ("PAT-S", "PAT_S"), ("PAT-M", "PAT_M"), ("PAT-L", "PAT_L"), ("PAT-L minus control", None),
        ("untrained PAT-L", "PAT-L minus untrained PAT-L (mean of 5 seeds)"), ("PCA, variances kept", "PAT-L minus PCA (variances kept)"), ("PCA, standardised", "PAT-L minus PCA (standardised)")]
for ax, t in zip(axes, TASKS):
    for y, (name, key) in enumerate(ROWS):
        if key is None:
            continue
        if key in COL:
            r = con.loc[(f"{name} vs handcrafted", t)]
            d, lo, hi, col = r.d, r.lo, r.hi, COL[key]
        else:
            r = ec.loc[(key, t)]
            d, lo, hi, col = r.d_auroc, r.lo, r.hi, COL["PAT_L"]
        ax.plot([lo, hi], [y, y], color=col, lw=1.3, solid_capstyle="butt", zorder=3)
        if "untrained" in key:                                                                             # each of the five random initialisations
            ax.plot([ea["PAT_L_pretrained", t] - ea[f"PAT_L_untrained_s{s}", t] for s in range(5)], [y + 0.36] * 5, "|", color=INK2, ms=4, mew=0.7, zorder=2)
        mark(ax, d, y, r.label, col)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.axhline(3.5, color=GRID, lw=0.6)
    ax.set_title(TASKS[t], fontsize=7.5)
    ax.set_xlim(-0.06, 0.17)
    ax.set_xticks([0, 0.05, 0.10, 0.15])
    ax.set_xticklabels(["0", ".05", ".10", ".15"])
    ax.tick_params(axis="y", length=0)
    light_grid(ax, "x")
axes[0].set_yticks(range(len(ROWS)))
axes[0].set_yticklabels([n for n, _ in ROWS])
for lab_, (_, k) in zip(axes[0].get_yticklabels(), ROWS):
    lab_.set_fontweight("bold" if k is None else "normal")
axes[0].set_ylim(len(ROWS) - 0.4, -0.6)
fig.supxlabel("Difference in AUROC with activity as the only input (95% CI)", fontsize=7, color=INK2, y=-0.06)
fig.legend(handles=fills(), loc="upper center", ncol=3, bbox_to_anchor=(0.52, 1.07), fontsize=7)
save(fig, "fig2_activity_alone")

# ================================================================== Fig 3: covariate ladder (Q2)
SIZES = [2, 7, 17, 22, 35, 57]
fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.15), sharey=True)
for ax, t in zip(axes, TASKS):
    for rep, dx in (("HAND", -0.24), ("PAT_S", 0.0), ("PAT_L", 0.24)):
        rs = [inc.loc[(t, s, rep, "none")] for s in range(1, 7)]
        xs = np.arange(1, 7) + dx
        ax.plot(xs, [r.d_auroc for r in rs], color=COL[rep], lw=0.7, alpha=0.6, zorder=2)
        for x_, r in zip(xs, rs):
            ax.plot([x_, x_], [r.lo, r.hi], color=COL[rep], lw=1.1, solid_capstyle="butt", zorder=3)
            mark(ax, x_, r.d_auroc, r.label, COL[rep], ms=4.2)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_title(TASKS[t], fontsize=7.5)
    ax.set_xlim(0.45, 6.55)
    ax.set_xticks(range(1, 7))
    ax.set_xticklabels(SIZES, fontsize=6.5)
    ax.set_ylim(-0.02, 0.145)
    ax.set_yticks([0, 0.05, 0.10])
    ax.set_yticklabels(["0", ".05", ".10"])
    light_grid(ax, "y")
axes[0].set_ylabel("Gain in AUROC from\nadding activity (95% CI)", fontsize=7)
fig.supxlabel("Number of covariates already in the model: age and sex (2), + socioeconomic (7), + smoking, substance use, medical history (17),\n"
              "+ body size, blood pressure (22), + core laboratory tests (35), all (57)", fontsize=6.8, color=INK2, y=-0.13)
fig.legend(handles=dots(["HAND", "PAT_S", "PAT_L"]) + fills(), loc="upper center", ncol=6, bbox_to_anchor=(0.52, 1.10), fontsize=7, columnspacing=1.3, handletextpad=0.5)
save(fig, "fig3_ladder")

# ================================================================== Fig 4: residualisation and the change in the gap (Q3, Q4)
rs = pd.read_csv(N / "residual.csv").query("residualiser == 'res_all'").set_index(["rep", "quantity"])
auc6 = pd.read_csv(X / "E6_auroc.csv").query("grid == 'wide' and variant == 'res_all'").set_index("cell")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 1.9), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.55})
for y, rep in enumerate(("HAND", "PAT_S", "PAT_L")):
    c_ = COL[rep]
    raw, res = auc6.loc[f"{rep}|raw"], auc6.loc[f"{rep}|res_all"]
    for r, m, dy in ((raw, "o", -0.16), (res, "s", 0.16)):
        a1.plot([r.lo, r.hi], [y + dy, y + dy], color=c_, lw=1.1, solid_capstyle="butt")
        a1.plot(r.auroc, y + dy, m, ms=4.8, mfc=c_, mec="white", mew=0.6, zorder=3)
        a1.text(r.hi + 0.004, y + dy, f"{r.auroc:.3f}", va="center", fontsize=6.3, color=INK2)
a1.axvline(0.5, color=INK2, lw=0.6)
a1.text(0.5, -0.72, "chance", fontsize=6.3, color=INK2, ha="center")
a1.set_yticks(range(3))
a1.set_yticklabels([REP[r] for r in ("HAND", "PAT_S", "PAT_L")])
a1.set_ylim(2.6, -0.65)
a1.set_xlim(0.48, 0.71)
a1.set_xlabel("Depression AUROC, activity alone (95% CI)", color=INK2)
a1.set_title("a  Removing linear covariate information", loc="left", fontsize=7.5, pad=11)
light_grid(a1, "x")
y, ticks = 0, []
for rep in ("PAT_L", "PAT_S"):
    g0 = con.loc[(f"{REP[rep]} vs handcrafted", "depression")]                                             # same interval as in the text and tables
    g1, dd = rs.loc[(rep, "gap_residual")], rs.loc[(rep, "did")]
    for name, d, lo, hi, m, lab_ in (("gap before", g0.d, g0.lo, g0.hi, "o", g0.label), ("gap after", g1.value, g1.lo, g1.hi, "s", g1.label), ("change", dd.value, dd.lo, dd.hi, "D", dd.label)):
        a2.plot([lo, hi], [y, y], color=COL[rep], lw=1.3, solid_capstyle="butt", zorder=3)
        mark(a2, d, y, lab_, COL[rep], ms=4.6, m=m)
        a2.text(0.092, y, f"{0 if abs(d) < 5e-4 else d:+.3f}".replace("+0.000", "0.000").replace("-", "−"), va="center", ha="right", fontsize=6.3, color=INK2)
        ticks.append((y, f"{REP[rep]}: {name}"))
        y += 1
    y += 0.5
a2.axvline(0, color=INK2, lw=0.6)
a2.set_yticks([q for q, _ in ticks])
a2.set_yticklabels([n for _, n in ticks])
a2.set_ylim(y - 0.9, -0.6)
a2.set_xlim(-0.066, 0.093)
a2.set_xticks([-0.05, 0, 0.05])
a2.set_xticklabels(["−.05", "0", ".05"])
a2.set_xlabel("AUROC difference from handcrafted features (95% CI)", color=INK2)
a2.set_title("b  Gap to handcrafted features", loc="left", fontsize=7.5, pad=11)
light_grid(a2, "x")
for ax in (a1, a2):
    ax.tick_params(axis="y", length=0)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, mfc=INK2, mec="white", label="before"), Line2D([], [], ls="", marker="s", ms=4.8, mfc=INK2, mec="white", label="after")] + fills(),
           loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.15), fontsize=6.8)
save(fig, "fig4_residual")

# ================================================================== Fig 5: covariate decoding (Q4)
enc = pd.read_csv(PC / "C1_encoding.csv").query("not permuted_control")
cl = pd.read_csv(PC / "C1_contrasts.csv").query("contrast == 'PAT_L - HAND'").set_index("target")
TNAME = {"age": "Age", "male": "Male sex", "income_poverty_ratio": "Income-to-poverty ratio", "education_college": "Some college or more", "married_partner": "Married / partner",
         "food_secure_full": "Full food security", "bmi": "BMI", "waist": "Waist circumference", "grip_kg": "Grip strength", "cotinine": "Serum cotinine",
         "hypertension_told": "Hypertension (told)", "diabetes_told": "Diabetes (told)", "comorbidity_count": "Comorbidity count", "hba1c": "HbA1c"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw={"wspace": 0.62})
for ax, (metric, xlim, title) in zip(axes, [("R2", (0, 0.6), "a  Continuous covariates"), ("AUROC", (0.5, 0.78), "b  Binary covariates")]):
    e = enc[enc.metric == metric]
    order = e[e.rep == "PAT_L"].sort_values("value_mwf").target.tolist()[::-1]
    for y, k in enumerate(order):
        v = e[e.target == k].set_index("rep").value_mwf
        for rep, dy in (("HAND", -0.2), ("PAT_S", 0.0), ("PAT_L", 0.2)):
            ax.plot(v[rep], y + dy, "o", ms=4.4, mfc=COL[rep], mec="white", mew=0.6, zorder=3)
        if y:
            ax.axhline(y - 0.5, color=GRID, lw=0.4, zorder=0)
    ok = lambda k: cl.loc[k].p_holm_family < 0.05 and kind(cl.loc[k].label) == "evidence"
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([TNAME[k] + ("" if ok(k) else " †") for k in order])
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel("Out-of-sample R² (permuted control ≈ 0)" if metric == "R2" else "Out-of-sample AUROC (permuted control ≈ 0.5)", color=INK2)
    ax.set_title(title, loc="left", fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    light_grid(ax, "x")
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, mfc=COL[r], mec="white", label=REP[r]) for r in ("HAND", "PAT_S", "PAT_L")], loc="upper center", ncol=3,
           bbox_to_anchor=(0.5, 1.09), fontsize=7)
save(fig, "fig5_encoding")

# ================================================================== Fig S1: residualisation on single covariate groups
var = pd.read_csv(PC / "C2_variants.csv").set_index(["rep", "variant"])
GV = [("res_demo", "Age and sex"), ("res_ses", "Socioeconomic"), ("res_body", "Body size and strength"), ("res_behav", "Tobacco and substance use"), ("res_health", "Clinical and laboratory"), ("res_noise", "Noise control")]
fig, ax = plt.subplots(figsize=(4.8, 2.1))
for y, (v, name) in enumerate(GV):
    for rep, dy in (("HAND", -0.24), ("PAT_S", 0.0), ("PAT_L", 0.24)):
        r = var.loc[(rep, v)]
        ax.plot([r.d_lo, r.d_hi], [y + dy] * 2, color=COL[rep], lw=1.1, solid_capstyle="butt")
        ax.plot(r.d_vs_raw, y + dy, "o", ms=4.2, mfc=COL[rep], mec="white", mew=0.6, zorder=3)
ax.axvline(0, color=INK2, lw=0.6)
ax.axhline(4.5, color=GRID, lw=0.6)
ax.set_yticks(range(len(GV)))
ax.set_yticklabels([n for _, n in GV])
ax.invert_yaxis()
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Change in depression AUROC, activity alone (95% CI)", color=INK2)
light_grid(ax, "x")
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, mfc=COL[r], mec="white", label=REP[r]) for r in ("HAND", "PAT_S", "PAT_L")], loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.04), fontsize=7)
save(fig, "figS1_groups")

# ================================================================== Fig S2: the same contrasts in both survey cycles
tv = pd.read_csv(TV / "TV1_contrasts.csv").set_index(["contrast", "task"])
CON = [("V-C1", "L2 + handcrafted vs L2", "HAND", ""), ("V-C2", "L2 + PAT-S vs L2", "PAT_S", "$^{\\mathrm{c}}$"), ("V-E2", "L2 + PAT-L vs L2", "PAT_L", "$^{\\mathrm{c}}$"), ("V-E1", "PAT-S vs handcrafted", "PAT_S", "$^{\\mathrm{c}}$"),
       ("V-E3", "PAT-L vs handcrafted", "PAT_L", "$^{\\mathrm{c}}$")]
fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.35), sharey=True, sharex=True)
for ax, t in zip(axes, TASKS):
    for y, (k, name, rep, _) in enumerate(CON):
        u, r = con.loc[(name, t)], tv.loc[(k, t)]
        for dy, d, lo, hi, m, lab_ in ((-0.17, u.d, u.lo, u.hi, "o", u.label), (0.17, r.d_auroc, r.d_auroc_lo, r.d_auroc_hi, "D", r.label)):
            ax.plot([lo, hi], [y + dy, y + dy], color=COL[rep], lw=1.2, solid_capstyle="butt")
            mark(ax, d, y + dy, lab_, COL[rep], ms=4.8 if m == "o" else 4.2, m=m)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.axhline(2.5, color=GRID, lw=0.6)
    ax.set_title(TASKS[t], fontsize=7.5)
    ax.set_xlim(-0.07, 0.07)
    ax.set_xticks([-0.05, 0, 0.05])
    ax.set_xticklabels(["−.05", "0", ".05"])
    ax.tick_params(axis="y", length=0)
    light_grid(ax, "x")
axes[0].set_yticks(range(len(CON)))
axes[0].set_yticklabels([c_[1] + c_[3] for c_ in CON])
axes[0].invert_yaxis()
fig.supxlabel("Difference in AUROC (95% CI)", fontsize=7, color=INK2, y=-0.05)
shape = [Line2D([], [], ls="", marker=m, ms=q, mfc=INK2, mec=INK2, label=n) for m, q, n in (("o", 4.8, "2013–14, cross-validation"), ("D", 4.2, "2011–12"))]
fig.legend(handles=shape + fills(), loc="upper center", ncol=5, bbox_to_anchor=(0.45, 1.07), fontsize=7, columnspacing=1.3)
save(fig, "figS2_cycles")

# ================================================================== Fig S3: decision curves
dc = pd.read_csv(N / "decision_curves.csv")
LINES = [("L2", INK, "-", "L2"), ("L2+HAND", COL["HAND"], "-", "L2 + handcrafted"), ("L2+PAT_L", COL["PAT_L"], "-", "L2 + PAT-L"), ("HAND", COL["HAND"], (0, (3, 1.5)), "Handcrafted alone"),
         ("PAT_L", COL["PAT_L"], (0, (3, 1.5)), "PAT-L alone"), ("treat_all", INK2, ":", "everyone positive")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), gridspec_kw={"wspace": 0.25})
for ax, (t, title, top) in zip(axes, (("depression", "Depression", 0.09), ("sleep_abnormal", "Sleep abnormality", 0.21))):
    d = dc[dc.task == t]
    for arm, c_, ls, name in LINES:
        q = d[d.arm == arm]
        ax.plot(q.threshold, q.net_benefit, color=c_, ls=ls, lw=1.2, label=name)
    ax.axhline(0, color=INK2, lw=0.6)
    for h in (0.05, 0.10, 0.20):
        ax.axvline(h, color=GRID, lw=0.8, zorder=0)
    ax.set_xlim(0.02, 0.30)
    ax.set_ylim(-0.012, top)
    ax.set_title(title, fontsize=7.5)
    ax.set_xlabel("Risk threshold", color=INK2)
axes[0].set_ylabel("Net benefit")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.08), fontsize=6.8, columnspacing=1.3)
save(fig, "figS3_decision")

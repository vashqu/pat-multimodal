"""Check every number quoted in the text of paper version 2. Reads files only; fits nothing and writes nothing.

1. `say` rebuilds a sentence fragment from the stored results and requires that exact text in main.tex or appendix.tex.
2. `src` marks numbers that are not results (settings, cited values, audit counts); it names the source, and checks it where a file can be read.
3. Every number in the text that neither covers is listed. The script fails on a missing fragment or on an uncovered number.

    PYTHONPATH=. .venv/bin/python scripts/34_check_paper_v2.py
"""
import json
import re
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

from pat_mm import exploratory as E
from pat_mm.paths import OUTPUTS, ROOT

N, X, C, TV = (OUTPUTS / d for d in ("paper_v2", "exploratory_e_v3", "exploratory_c_v1", "temporal_2011_v1_gpu"))
TASKS = ["depression", "ssri", "benzo", "sleep_disorder", "sleep_abnormal"]
EV, UNC, NONE = (E.LABEL_IMPROVE, E.LABEL_DECREASE), E.LABEL_UNCERTAIN, E.LABEL_NONE
squeeze = lambda s: re.sub(r"\s+", " ", s)


def load(name):
    s = (ROOT / "paper_v2" / name).read_text(encoding="utf-8")
    return squeeze(re.sub(r"(?<!\\)%.*", "", s))


TEXT = {"main": load("main.tex").split("\\begin{abstract}")[1].split("\\bibliography{refs}")[0], "app": load("appendix.tex")}
COVER = {k: np.zeros(len(v), bool) for k, v in TEXT.items()}
errors, n_say, n_src = [], 0, 0


def mark(where, frag, times=None):
    frag, hits = squeeze(frag), 0
    for m in re.finditer(re.escape(frag), TEXT[where]):
        COVER[where][m.start():m.end()] = True
        hits += 1
    if hits == 0 or (times and hits != times):
        errors.append(f"{where}: {'not found' if not hits else f'{hits} hits, expected {times}'}: {frag}")


def say(where, frag, times=None):
    global n_say
    n_say += 1
    mark(where, frag, times)


def src(where, frag, source, ok=True):
    global n_src
    n_src += 1
    mark(where, frag)
    if not ok:
        errors.append(f"{where}: source disagrees ({source}): {frag}")


def need(cond, what):
    if not cond:
        errors.append(f"claim not supported: {what}")


f3 = lambda x: f"{x:.3f}"
s3 = lambda x: f"${x:+.3f}$"
ci = lambda lo, hi, k=3: f"\\ci{{{lo:.{k}f}}}{{{hi:.{k}f}}}"
dci = lambda r: f"{s3(r.d)} {ci(r.lo, r.hi)}"
th = lambda n: f"{n:,}".replace(",", "{,}")
p2 = lambda p: f"{p:.2f}"

# --------------------------------------------------------------------------------------------------------------- results
con = pd.read_csv(N / "contrasts.csv").set_index(["contrast", "task"])
perf = pd.read_csv(N / "performance.csv").set_index(["arm", "task"])
fus = pd.read_csv(N / "fusion.csv").rename(columns=dict(d_auroc="d", d_auroc_lo="lo", d_auroc_hi="hi")).set_index(["arm_a", "arm_b", "task"])
des = pd.read_csv(N / "design.csv").set_index(["arm_a", "arm_b", "weight"])
ant = pd.read_csv(N / "antidep.csv")
nb = pd.read_csv(N / "net_benefit.csv").set_index(["task", "arm_a", "threshold"])
res, res1 = (pd.read_csv(N / f"{k}.csv").set_index(["residualiser", "rep", "quantity"]) for k in ("residual", "residual_first"))
ns = pd.read_csv(N / "normal_scores.csv").set_index("added_signal")
inc = pd.read_csv(X / "E2_increments.csv").rename(columns=dict(d_auroc="d")).set_index(["task", "step", "a", "b"]).sort_index()
auc = pd.read_csv(X / "E2_auroc.csv").set_index(["task", "step", "act"]).auroc
auc1 = pd.read_csv(X / "E1_auroc.csv").set_index(["task", "step", "act"]).auroc
e3 = pd.read_csv(X / "E3_contrasts.csv").rename(columns=dict(d_auroc="d"))
e3w = e3[e3.grid == "wide"].set_index(["contrast", "task"])
e5 = pd.read_csv(X / "E5_contrasts.csv").rename(columns=dict(d_auroc="d")).set_index(["contrast", "task"])
tv = pd.read_csv(TV / "TV1_contrasts.csv").rename(columns=dict(d_auroc="d", d_auroc_lo="lo", d_auroc_hi="hi")).set_index(["contrast", "task"])
tvp = pd.read_csv(TV / "TV1_performance.csv").set_index(["arm", "task"]).auroc_val
did1 = pd.read_csv(X / "E6_did.csv").query("grid == 'published'").set_index(["variant", "contrast"])
flow = pd.read_csv(ROOT / "data_proc/dataset/cohort_flow.csv").query("rule == 'primary_qc'").set_index(["task", "step"])
A = lambda arm, t="depression": perf.loc[(arm, t)].auroc
K = lambda name, t="depression": con.loc[(name, t)]
R = lambda q, rep="PAT_L", z="res_all": res.loc[(z, rep, q)]
lab_ok = lambda r, what: need(r.label in what, f"{r.name}: label is {r.label}")

# ---- cohort and tasks
cnt = {t: (int(flow.loc[(t, "label_ascertained")].n), int(flow.loc[(t, "label_ascertained")].events)) for t in TASKS}
n0, n1, n2, n3 = (int(flow.loc[("depression", s)].n) for s in ("raw_demo", "complete_week_arrays_in_demo", "wear_rule_primary_qc", "age_bounds"))
say("main", f"(PHQ-9 $\\geq$ 10; {cnt['depression'][0]:,} adults, {cnt['depression'][1]} cases)")
say("main", f"Of {th(n0)} NHANES 2013--14 participants")
say("main", f"{th(n1)} had a complete week (days 2--8)")
say("main", f"on at least four days ({th(n2)} participants) and an age of 18 years or more ({th(n3)} adults)")
for t, lead in (("depression", "PHQ-9 $\\geq$ 10 \\citep{kroenke2001phq9} "), ("ssri", "SSRI use "), ("benzo", "benzodiazepine use "), ("sleep_disorder", "by self-report ")):
    say("main", f"{lead}($n={th(cnt[t][0])}$, {cnt[t][1]} events)")
say("main", f"usual sleep of $\\leq$5 or $\\geq$12 hours ($n={th(cnt['sleep_abnormal'][0])}$, {th(cnt['sleep_abnormal'][1])} events)")
say("main", f"the {cnt['sleep_disorder'][1]} sleep-disorder cases are {100 * cnt['sleep_disorder'][1] / cnt['sleep_abnormal'][1]:.0f}\\% of the sleep-abnormality cases")
say("main", f"{100 * cnt['sleep_disorder'][1] / cnt['sleep_abnormal'][1]:.0f}\\% of the cases are lifetime diagnoses")
say("main", f"the {100 * cnt['depression'][1] / cnt['depression'][0]:.0f}\\% prevalence of depression")

# ---- Q1
r = K("PAT-L vs handcrafted")
say("main", f"({f3(A('PAT_L'))} vs {f3(A('HAND'))}; {s3(r.d)}, 95\\% CI {ci(r.lo, r.hi)})")
say("main", f"evidence remains for depression ($p={r.p_holm:.3f}$)")
say("main", f"not for benzodiazepine use ($p={K('PAT-L vs handcrafted', 'benzo').p_holm:.2f}$)")
say("main", f"benzodiazepine use is no longer supported ($p={K('PAT-L vs handcrafted', 'benzo').p_holm:.2f}$)")
for t in TASKS:
    lab_ok(K("PAT-L vs handcrafted", t), (NONE,) if t == "ssri" else EV)
    need((K("PAT-L vs handcrafted", t).p_holm < 0.05) == (t in ("depression", "sleep_disorder", "sleep_abnormal")), f"Holm status of PAT-L vs handcrafted, {t}")
    need(K("PAT-S vs handcrafted", t).label == NONE, f"PAT-S vs handcrafted, {t}")
    need((K("PAT-M vs handcrafted", t).label in EV) == (t == "sleep_abnormal"), f"PAT-M vs handcrafted, {t}")
    s, m, l = (round(A(f"PAT_{z}", t), 3) for z in "SML")
    need(s <= m <= l, f"AUROC rises or stays level with size, {t}")
name = {"u": "PAT-L minus untrained PAT-L (mean of 5 seeds)", "v": "PAT-L minus PCA (variances kept)", "z": "PAT-L minus PCA (standardised)"}
u = e3w.loc[name["u"]]
say("main", f"by {u.d.min():.3f} to {u.d.max():.3f}, and the result held for each of the five initialisations")
need((u.n_seeds_same_label == 5).all() and u.label.isin(EV).all(), "each seed gives evidence in every task")
say("main", f"For depression the difference was {dci(u.loc['depression'])}")
say("main", f"depression by {dci(e3w.loc[(name['v'], 'depression')])} and {dci(e3w.loc[(name['z'], 'depression')])}")
need(all(e3w.loc[(k, t)].label in EV for k in name.values() for t in TASKS), "PAT-L beats every control in every task")
need(all(e3w.loc[(name["v"], t)].d < min(e3w.loc[(name["u"], t)].d, e3w.loc[(name["z"], t)].d) for t in TASKS), "the PCA with its variances kept is the hardest control")
say("main", "The PCA with its variances kept was harder to beat in every task")
say("app", "The PCA with its variances kept was harder to beat in every task")
pmax = max(e3w.loc[(k, t)].p_holm_family for k in name.values() for t in TASKS)
say("app", f"All 15 contrasts of PAT-L have Holm $p\\leq{np.ceil(pmax * 1000) / 1000:.3f}$ (six contrasts per task)")
need(all(r.d < 0 or r.label not in EV for (c, t), r in e3w.iterrows() if c.endswith("minus handcrafted") and not c.startswith("PAT-L")), "no control beats handcrafted features")
r1, r2 = (K("PAT-L, fine-tuned, vs frozen", t) for t in ("ssri", "benzo"))
say("main", f"scored below ridge probing ({s3(r1.d)} and {s3(r2.d)} for the medication tasks, both uncertain)")
need(r1.label == UNC and r2.label == UNC and all(K("PAT-L, fine-tuned, vs frozen", t).d < 0 for t in TASKS), "staged PAT-L below frozen")
ft_counts = {}
for sz in "SML":
    seen_ = {}
    for p_ in sorted(OUTPUTS.glob(f"scientific_gpu_v1*/logs/fits/*/l5_ft_{sz}/*.json")):
        seen_.setdefault((p_.parents[1].name, p_.name), p_)
    logs_ = [json.loads(p_.read_text()) for p_ in seen_.values()]
    assert len(logs_) == 25, f"expected 25 logs for l5_ft_{sz}, got {len(logs_)}"
    ft_counts[sz] = (sum(d["selected"]["strategy"] != "head_only" for d in logs_),
                     sum(d["auc_selection_sensitivity"] != "head_only" for d in logs_))
say("main", f"PAT-S and PAT-M updated the encoder in {ft_counts['S'][0]} and {ft_counts['M'][0]} of 25 folds")
say("main", f"kept the encoder frozen in {25 - ft_counts['L'][0]} of 25 folds (validation AUROC favoured fine-tuning in {ft_counts['L'][1]} of 25)")
say("main", f"kept the encoder frozen in {25 - ft_counts['L'][0]} of 25 folds under log-loss selection")
say("app", f"Encoder fine-tuning was selected in {ft_counts['S'][0]} of 25 folds for PAT-S and {ft_counts['M'][0]} of 25 for PAT-M, but in only {ft_counts['L'][0]} of 25 for PAT-L (1 epoch at $10^{{-6}}$; log loss rose during unfreezing at batch size 4, though validation AUROC favoured fine-tuning in {ft_counts['L'][1]} of 25 folds)")
say("app", f"kept the encoder frozen (head only) in {25 - ft_counts['L'][0]} of 25 folds")
say("app", f"reverted to the frozen encoder (head only) in {25 - ft_counts['L'][0]} of 25 folds")
say("main", "For PAT-L (batch size 4)")
from pat_mm import metrics as _M
_gpu = OUTPUTS / "scientific_gpu_v1_merged"
_ver = json.loads((X / "provenance.json").read_text())["version"][:12]
_sm_diffs = []
for _t in TASKS:
    _df_e = pd.read_parquet(N / f"cache/ladder_wide_{_t}_{_ver}.parquet")
    _fr_s = _df_e[(_df_e.step == 0) & (_df_e.act == "PAT_S")][["repeat", "fold", "seqn", "y", "p_cal"]]
    _da, _db, _ = E.paired_on_common(E.load_checked(_gpu, _t, "l5_ft_S"), _fr_s)
    _sm_diffs.append(_M.aggregate_cv(_da)["auroc"] - _M.aggregate_cv(_db)["auroc"])
    _da, _db, _ = E.paired_on_common(E.load_checked(_gpu, _t, "l5_ft_M"), E.load_checked(_gpu, _t, "l4_probe_M__lr"))
    _sm_diffs.append(_M.aggregate_cv(_da)["auroc"] - _M.aggregate_cv(_db)["auroc"])
say("main", f"({s3(min(_sm_diffs))} to {s3(max(_sm_diffs))} across the five tasks; Tables~\\ref{{tab:perf1}}--\\ref{{tab:perf2}} average five repeats for the frozen rows)")
r = des.loc[("PAT_L", "HAND", "none")]
say("main", f"when primary sampling units were resampled ({ci(r.lo, r.hi)})")
r = des.loc[("PAT_L", "HAND", "MEC")]
say("main", f"included zero ({s3(r.d)} {ci(r.lo, r.hi)}; Appendix")
b = [A(a, "benzo") for a in ("HAND", "PAT_S", "PAT_M", "PAT_L")]
say("main", f"(for benzodiazepine use {min(b):.3f}--{max(b):.3f} vs {f3(A('demo', 'benzo'))})")

# ---- Q2
say("main", f"(57 variables alone: AUROC {f3(A('L2'))})")
say("main", f"L2 alone reached an AUROC of {f3(A('L2'))} for depression")
h, s, l, m = (K(f"L2 + {z} vs L2") for z in ("handcrafted", "PAT-S", "PAT-L", "PAT-M"))
say("main", f"changed it by {dci(h)} and {dci(s)}")
st, fu, fs = K("Stack vs L2, trees"), K("Fusion vs L2, trees"), K("Fusion vs stack")
say("main", f"The stack reached {f3(st.auroc_a)}, against {f3(st.auroc_b)} for boosted trees on L2 in the same repeat ({dci(st)})")
say("main", f"fusion model {f3(fu.auroc_a)} ({dci(fu)}; {dci(fs)} vs the stack)")
prim = con[con.primary == True]  # noqa: E712
need(len(prim) == 5 and (prim.p_holm == 1).all() and (prim.p_holm_t == 1).all(), "five primary contrasts, Holm p = 1.00 for both tests")
rep = [pd.read_csv(OUTPUTS / d / "report/contrasts__mean-within-fold__common__p_cal.csv").query("task == 'depression'").set_index("contrast") for d in ("scientific_main_v3", "scientific_gpu_v1_merged")]
first = pd.concat([rep[0].loc[["C1", "C2"]], rep[1].loc[["C3", "C4", "C5"]]])
need(first.p_centered_approx.min() * 5 >= 1 and first.cvt_p_approx.min() * 5 >= 1, "first grid: Holm p = 1.00 for all five primary contrasts, both tests")
say("main", "All have Holm $p=1.00$, whether bootstrap or $t$-test $p$-values are adjusted, and with either penalty grid")
say("main", "on top of L2 (Holm $p=1.00$)")
ver = json.loads((X / "provenance.json").read_text())["version"][:12]
mainC = json.loads((ROOT / "configs/plan_e_stored_C.json").read_text())["C"]
ARM6 = {"none": "l2_tab__lr", "HAND": "l3_tab_act__lr", "PAT_S": "l4_probe_tab_S__lr"}


def same_penalty(t, act):
    d = pd.read_parquet(N / f"cache/ladder_wide_{t}_{ver}.parquet", columns=["step", "act", "repeat", "fold", "selected_C"])
    c = d[(d.step == 6) & (d.act == act)].groupby(["repeat", "fold"]).selected_C.first().sort_index().to_numpy()
    return len(c) == 25 and np.allclose(c, mainC[t][ARM6[act]])


need(all(same_penalty(t, a) for t in ("depression", "ssri", "sleep_disorder") for a in ARM6), "same penalties with both grids: depression, SSRI use, sleep disorder")
inc1 = pd.read_csv(X / "E1_increments.csv").set_index(["task", "step", "a", "b"]).sort_index()
shift = {(t, a): inc.loc[(t, 6, a, "none")].d - inc1.loc[(t, 6, a, "none")].d_auroc for t in TASKS for a in ("HAND", "PAT_S")}
need(all(shift[t, a] == 0 for t in ("depression", "ssri", "sleep_disorder") for a in ("HAND", "PAT_S")), "identical contrasts with both grids")
need(all(inc.loc[(t, 6, a, "none")].label == inc1.loc[(t, 6, a, "none")].label for t, a in shift), "same labels with both grids")
say("app", f"they changed by at most {max(abs(x) for x in shift.values()):.4f}, with the same labels")
say("app", "adjusting the $p_t$ values instead also gives 1.00 for all five")
say("main", f"PAT-M changed the AUROC of L2 by {s3(m.d)} and PAT-L by {dci(l)}")
say("main", f"(PAT-L {dci(l)})")
r1, r2 = fus.loc[("stack", "L2", "depression")], fus.loc[("fusion", "L2", "depression")]
say("main", f"by {-r1.d:.3f} and {-r2.d:.3f} (both uncertain")
need(r1.label == UNC and r2.label == UNC, "stack and fusion below L2, uncertain")
need((fus.xs(("L2_trees", "L2"), level=(0, 1)).d < 0).all(), "trees below logistic regression in every task")
need(all(fus.loc[(a, b, t)].d < 0 for a in ("stack", "fusion") for b in ("L2+HAND", "L2+PAT_S", "L2+PAT_L") for t in TASKS), "stack and fusion below L2 + activity")
above = [(a, t) for a in ("stack", "fusion") for t in TASKS if fus.loc[(a, "L2", t)].d > 0]
need(above == [("stack", "ssri"), ("stack", "sleep_abnormal"), ("fusion", "sleep_abnormal")] and all(fus.loc[(a, "L2", t)].label == NONE for a, t in above), "stack / fusion above L2")
g = [K(f"L2 + {z} vs L2", t).d for z in ("handcrafted", "PAT-S", "PAT-M", "PAT-L") for t in ("ssri", "sleep_abnormal")]
need(all(K(f"L2 + {z} vs L2", t).label in EV for z in ("handcrafted", "PAT-S", "PAT-M", "PAT-L") for t in ("ssri", "sleep_abnormal")), "gains for SSRI use and sleep abnormality")
need(all(K(f"L2 + {z} vs L2", t).label == NONE for z in ("handcrafted", "PAT-S", "PAT-M", "PAT-L") for t in ("depression", "benzo", "sleep_disorder")), "no other gain on top of L2")
lo, hi = f"{min(g):.2f}", f"{max(g):.2f}"
say("main", f"every representation added {lo} to {hi} to L2")
say("main", f"Gains of {lo} to {hi} remained for SSRI use and sleep abnormality")
say("main", f"Gains of about {lo}--{hi} AUROC remain for SSRI use")
say("main", f"on top of L2 ({dci(K('L2 + PAT-L vs L2 + handcrafted', 'sleep_abnormal'))})")
r, w = K("L2 + handcrafted vs L2", "benzo"), e5.loc[("L2 + HAND (two penalties) minus L2", "benzo")]
say("main", f"Handcrafted features added {dci(r)} when activity and covariates shared one penalty, but {dci(w)} with separate penalties")
say("main", f"not Holm correction ($p={w.p_holm_family:.2f}$)")
need(w.label in EV and w.p_holm_family >= 0.05 and r.label == NONE, "separate penalties, benzodiazepine, handcrafted: borderline")
for a, z in (("HAND", "handcrafted"), ("PAT_S", "PAT-S"), ("PAT_L", "PAT-L")):
    for t in TASKS:
        need((e5.loc[(f"L2 + {a} (two penalties) minus L2", t)].label == K(f"L2 + {z} vs L2", t).label) == ((a, t) != ("HAND", "benzo")), f"label with separate penalties, {a} {t}")

# ---- covariate steps
r = inc.loc[("depression", 1, "PAT_L", "none")]
say("main", f"from {f3(auc['depression', 1, 'none'])} to {f3(auc['depression', 1, 'PAT_L'])} ({dci(r)})")
say("main", f"Its gain fell to {dci(inc.loc[('depression', 2, 'PAT_L', 'none')])} once socioeconomic")
need([k[2:] for k, r in inc.iterrows() if k[1] == 1 and k[3] == "none" and r.label not in EV] == [("PAT_S", "none")] and inc.loc[("benzo", 1, "PAT_S", "none")].label == UNC, "step 1 labels")
need(all(inc.loc[("depression", k, a, "none")].label == NONE for k in (3, 4, 5, 6) for a in ("HAND", "PAT_S", "PAT_L")), "no gain for depression from step 3")
need(all(inc.loc[(t, k, a, "none")].label in EV for t in ("ssri", "sleep_abnormal") for k in range(1, 7) for a in ("HAND", "PAT_S", "PAT_L")), "gain at every step")
g0, g2, g6 = K("PAT-L vs handcrafted"), inc.loc[("depression", 2, "PAT_L", "HAND")], inc.loc[("depression", 6, "PAT_L", "HAND")]
say("main", f"it was {g0.d:.3f} with activity alone, {g2.d:.3f} {ci(g2.lo, g2.hi)} once age, sex and socioeconomic position were known, and {g6.d:.3f} {ci(g6.lo, g6.hi)} on top of all 57")
say("main", f"from {g0.d:.3f} to {g6.d:.3f} (Section~\\ref{{sec:q2}})")
hf = inc[inc.label.isin(EV) & (inc.p_holm_family >= 0.05)]
six = [k for k in hf.index if k[1] > 0]
need(sorted(six) == sorted([("depression", 2, "PAT_L", "none"), ("depression", 2, "PAT_L", "HAND"), ("ssri", 3, "HAND", "none"), ("ssri", 4, "HAND", "none"), ("benzo", 1, "HAND", "none"), ("benzo", 2, "HAND", "none")])
     and [k for k in hf.index if k[1] == 0] == [("benzo", 0, "PAT_L", "HAND")], "labels of the covariate steps that fail Holm")
H = lambda *k: inc.loc[k].p_holm_family
say("app", "Six labels of evidence do not hold after Holm correction")
need(all(inc.loc[(t, 1, "PAT_L", "none")].label in EV and H(t, 1, "PAT_L", "none") < 0.05 for t in TASKS), "the gain from PAT-L over age and sex holds after Holm in every task")
say("main", "PAT-L's gain over age and sex holds in every task, but six other labels of evidence do not hold")
say("main", f"over age and sex for benzodiazepine use ($p={H('benzo', 1, 'HAND', 'none'):.2f}$)")
say("main", f"PAT-L's gain of {inc.loc[('depression', 2, 'PAT_L', 'none')].d:.3f} once socioeconomic position is known ($p={H('depression', 2, 'PAT_L', 'none'):.4f}$)")
say("app", f"are known ($p={H('depression', 2, 'PAT_L', 'none'):.4f}$) and its lead over handcrafted features at that step ($p={H('depression', 2, 'PAT_L', 'HAND'):.3f}$)")
say("app", f"for SSRI use at steps 3 and 4 ($p={H('ssri', 3, 'HAND', 'none'):.2f}$ and {H('ssri', 4, 'HAND', 'none'):.3f})")
say("app", f"for benzodiazepine use at steps 1 and 2 ($p={H('benzo', 1, 'HAND', 'none'):.2f}$ and {H('benzo', 2, 'HAND', 'none'):.2f})")
nt = inc.groupby(level="task").size().unique()
need(list(nt) == [26] and (inc.reset_index().groupby("task").step.apply(lambda x: (x > 0).sum()) == 24).all(), "26 contrasts per task, 24 in the table")
say("app", "over the 26 contrasts of a task (the 24 shown here")
say("main", "These 17 variables come from questionnaires alone")
say("main", "age, sex and 15 further questionnaire variables")
say("main", "17 questionnaire variables were enough")

# ---- further checks
a1, a2 = (ant[ant.population == p].iloc[0] for p in ant.population.unique())
say("main", f"{100 * a1.users_among_cases:.0f}\\% of participants with depression took an SSRI, against {100 * a1.users_among_controls:.0f}\\% of the others")
say("app", f"SSRI users: {100 * a1.users_among_cases:.0f}\\% of cases and {100 * a1.users_among_controls:.0f}\\% of the others; users of any antidepressant: "
           f"{100 * a2.users_among_cases:.0f}\\% and {100 * a2.users_among_controls:.0f}\\%")
allp = {(a, b): x for a, b, x in [("L2+HAND", "L2", K("L2 + handcrafted vs L2").label), ("L2+PAT_S", "L2", K("L2 + PAT-S vs L2").label), ("L2+PAT_L", "L2", K("L2 + PAT-L vs L2").label),
        ("PAT_L", "HAND", K("PAT-L vs handcrafted").label), *[(f"demo+{z}", "demo", inc.loc[("depression", 1, z, "none")].label) for z in ("HAND", "PAT_S", "PAT_L")]]}
need(len(ant) == 14 and all(r.label == allp[(r.arm_a, r.arm_b)] for r in ant.itertuples()), "seven contrasts keep their label without antidepressant users")
need(all(des.loc[k].lo < 0 < des.loc[k].hi for k in des.index if k[1] != "HAND"), "design-based intervals on top of L2 include zero")
dn = nb.loc["depression"]
top = dn.loc[["L2+HAND", "L2+PAT_L"]]
say("main", f"changed net benefit by at most {top.d_net_benefit.abs().max():.3f}")
need(((top.lo < 0) & (top.hi > 0)).all() and (dn.loc[["HAND", "PAT_L"]].hi < 0).all(), "decision curves, depression")
gain = nb[(nb.d_net_benefit > 0) & (nb.p_holm < 0.05)]
need(set(gain.index.get_level_values(0)) == {"sleep_abnormal"}, "net-benefit gains only for sleep abnormality")
r = nb.loc[("sleep_abnormal", "L2+PAT_L", 0.2)]
need(sorted(k[1:] for k in gain.index) == [("L2+HAND", 0.1), ("L2+PAT_L", 0.1), ("L2+PAT_L", 0.2)] and r.d_net_benefit == gain.d_net_benefit.max(), "which net-benefit gains hold after Holm")
say("main", f"PAT-L at thresholds of 0.10 and 0.20, and handcrafted features at 0.10 (largest gain {s3(r.d_net_benefit)}, $p={r.p_holm:.3f}$)")
ea_ = pd.read_csv(X / "E3_auroc.csv").query("grid == 'wide'").set_index(["cell", "task"]).auroc
need(all(ea_[f"PAT_L_untrained_s{i}", t] < ea_["HAND", t] for i in range(5) for t in TASKS), "no random network scores above handcrafted features")
say("app", "None of the five scored above handcrafted features in any task")
fy = yaml.safe_load((ROOT / "configs/features.yaml").read_text())["blocks"]
l2b = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())["block_sets"]["l2_blocks"]
logs_ = {v["name"] for b in l2b for v in fy[b]["vars"] if str(v.get("op", "")).startswith("log")}
need(logs_ == {"cotinine_ng_ml", "alt", "ggt", "insulin", "triglycerides", "blood_cadmium", "blood_lead", "blood_mercury"}, "eight log-transformed L2 variables")
say("main", "Eight skewed laboratory values are log-transformed")
say("app", "Eight skewed laboratory values are log-transformed: serum cotinine, ALT, GGT, insulin, triglycerides, and blood cadmium, lead and mercury")

# ---- Q3
sh = [100 * R("share_removed", z).value for z in ("HAND", "PAT_S", "PAT_L")]
sci = [f"\\ci{{{100 * R('share_removed', z).lo:.0f}}}{{{100 * R('share_removed', z).hi:.0f}}}" for z in ("HAND", "PAT_S", "PAT_L")]
say("main", f"It removed {sh[0]:.0f}\\% {sci[0]} of the above-chance signal of handcrafted features, {sh[1]:.0f}\\% {sci[1]} for PAT-S and {sh[2]:.0f}\\% {sci[2]} for PAT-L")
say("main", f"for depression, {sh[0]:.0f}--{sh[2]:.0f}\\%, was linearly shared")
say("main", f"Most of it: {sh[0]:.0f}--{sh[2]:.0f}\\% of the above-chance signal")
ra = [R("auroc_residual", z) for z in ("HAND", "PAT_S", "PAT_L")]
say("main", f"with AUROCs of {f3(ra[0].value)}, {f3(ra[1].value)} and {f3(ra[2].value)} and intervals that exclude 0.5")
need(all(x.lo > 0.5 for x in ra) and all(R("change", z).label in EV for z in ("HAND", "PAT_S", "PAT_L")), "residual signal and decreases")
so = [100 * R("share_removed", z, "res_all_ols").value for z in ("HAND", "PAT_S", "PAT_L")]
say("main", f"gave the same picture ({min(so):.0f}--{max(so):.0f}\\%")
cv = pd.read_csv(C / "C2_variants.csv").set_index(["rep", "variant"])
say("main", f"changed AUROC by at most {cv.xs('res_noise', level=1).d_vs_raw.abs().max():.3f}$^{{a}}$")
need((cv.xs("res_demo", level=1).d_vs_raw > 0).all(), "removing age and sex does not lower AUROC")
need(all((cv.xs(v, level=1).loc[["HAND", "PAT_L"]].d_hi < 0).all() for v in ("res_ses", "res_behav", "res_health")), "each group lowers AUROC for handcrafted features and PAT-L, intervals below zero")
sg = pd.read_csv(C / "C2_residualiser_diagnostics.csv").query("variant in ['res_demo', 'res_ses', 'res_body', 'res_behav', 'res_health']")
edge = sg.assign(e=sg.selected_C <= 0.003).groupby(["rep", "variant"]).e.sum()
say("app", f"chose the smallest $C$ on offer in {edge['HAND'].min()} to {edge['HAND'].max()} of 25 folds, and PAT-L in {edge['PAT_L'].min()} to {edge['PAT_L'].max()}")
# equal-variance normal scores: independent signals add as d'^2
dp = lambda x: np.sqrt(2) * norm.ppf(x)
comb = lambda x, y: norm.cdf(np.hypot(dp(x), dp(y)) / np.sqrt(2))
e1, e2 = comb(A("L2"), ra[2].value), comb(A("L2"), A("PAT_L"))
need(abs(e1 - ns.loc["PAT-L residual"].expected_auroc) < 1e-6 and abs(e2 - ns.loc["PAT-L raw, if independent"].expected_auroc) < 1e-6, "normal-score calculation")
say("main", f"an independent signal with AUROC {f3(ra[2].value)} would raise a baseline of {f3(A('L2'))} to about {e1:.3f}, close to the {f3(A('L2+PAT_L'))} observed with PAT-L. "
            f"If all of PAT-L's standalone signal ({f3(A('PAT_L'))}) were independent of the covariates, the expected value would be about {e2:.2f}")

# ---- Q4
c1 = pd.read_csv(C / "C1_contrasts.csv")
cl = c1[c1.contrast == "PAT_L - HAND"].set_index("target")
need(len(cl) == 14 and cl.label.isin(EV).sum() == 13 and ((cl.p_holm_family < 0.05) & cl.label.isin(EV)).sum() == 12, "13 of 14 covariates, 12 after Holm")
say("main", "PAT-L predicted 13 of 14 covariates better than handcrafted features did, 12 after Holm correction")
say("main", f"for age (out-of-sample $R^2$ {cl.loc['age'].a:.2f} vs {cl.loc['age'].b:.2f})")
ga, dd = R("gap_residual"), R("did")
say("main", f"The gap fell from {R('gap_raw').value:.3f} to {ga.value:.3f} {ci(ga.lo, ga.hi)}, a difference-in-differences of {s3(dd.value)} {ci(dd.lo, dd.hi)} (corrected-$t$ $p={dd.p_t:.3f}$)")
say("main", f"no advantage of PAT-L over handcrafted features was demonstrated ({ga.value:.3f} {ci(ga.lo, ga.hi)}). The drop in its lead ({s3(dd.value)} {ci(dd.lo, dd.hi)}) was only demonstrated after")
need(ga.label == NONE and f3(ra[0].value) == f3(ra[2].value), "no advantage demonstrated after the removal; equal AUROC to three decimals")
say("main", f"PAT-L and handcrafted features both had an AUROC of {f3(ra[2].value)}")
need(res1.loc[("res_all", "PAT_L", "did")].label == NONE, "the drop in the lead needs the extended grid")
need(ga.lo < 0 < ga.hi, "no advantage of PAT-L after the removal")
do = R("did", z="res_all_ols")
say("main", f"The near-least-squares residualiser gave {s3(do.value)} {ci(do.lo, do.hi)}")
dz = R("did_dprime")
say("main", f"on the $d'$ scale the whole gap of {R('gap_raw_dprime').value:.3f} was lost ({s3(dz.value)} {ci(dz.lo, dz.hi)})")
need(dd.label in EV and do.label in EV and R("did", "PAT_S").label == NONE and R("gap_raw", "PAT_S").label == NONE, "labels of the difference-in-differences")
ge = pd.read_csv(X / "E6_grid_edge.csv").set_index(["grid", "step", "act"]).at_lower_edge
need(ge["published", "res_all", "HAND"] == 1.0, "residualised handcrafted features at the edge in all folds")
say("main", "chose the smallest value in all 25 folds")
d1 = did1.loc[("res_all", "DiD PAT_L vs HAND")]
say("main", f"({s3(d1['did'])} {ci(d1.lo, d1.hi)}; Table~\\ref{{tab:resid}})")
q = pd.read_csv(OUTPUTS / "review_contrasts_v1" / "Q_decoded_gap.csv").query("pat == 'PAT_L' and quantity == 'decoded-covariate gap'").iloc[0]
c3 = pd.read_csv(C / "C3_proxy.csv").set_index("rep").auroc_proxy
say("main", f"({f3(c3['PAT_L'])} vs {f3(c3['HAND'])}; {s3(q.value)} {ci(q.lo, q.hi)})$^{{a}}$, although this difference is uncertain (corrected-$t$ $p={q.cvt_p_approx:.2f}$)")
need(round(ga.hi, 2) == 0.02, "upper limit of the remaining gap")
say("main", "a smaller independent advantage of up to about 0.02 cannot be excluded")

# ---- second survey cycle
T1 = lambda c, t="depression": tv.loc[(c, t)]
say("main", f"{dci(T1('V-C1'))} for handcrafted features and {dci(T1('V-C2'))} for PAT-S (Holm $p={T1('V-C1').p_holm_primary:.3f}$ and ${T1('V-C2').p_holm_primary:.3f}$)")
say("main", f"PAT-L added {dci(T1('V-E2'))}")
say("main", f"NHANES 2011--12, handcrafted features added {T1('V-C1').d:.3f} {ci(T1('V-C1').lo, T1('V-C1').hi)}")
V = lambda arm: tvp[(arm, "depression")]
say("main", f"in cross-validation ({f3(V('l2_tab__lr'))} vs {f3(A('L2'))}), but boosted trees on L2 did not ({f3(V('l2_tab__hgb'))} vs {f3(A('L2_trees'))}), and handcrafted features alone "
            f"scored higher ({f3(V('l3_act__lr'))} vs {f3(auc1['depression', 0, 'HAND'])} on the same penalty grid)".replace("in cross-validation", "than in cross-validation"))
r = T1("V-E3")
say("main", f"was half as large and uncertain ({dci(r)})")
need(r.label == UNC and 0.45 < r.d / g0.d < 0.55, "PAT-L's lead in 2011-12")
z = [T1(c, "sleep_abnormal") for c in ("V-C1", "V-C2", "V-E2")]
say("main", f"abnormality were repeated ({s3(min(x.d for x in z))} to {s3(max(x.d for x in z))})")
need(all(x.label in EV for x in z), "sleep abnormality repeated")
say("main", f"the gain from handcrafted features was repeated ({dci(T1('V-C1', 'ssri'))}) but not that from PAT-L ({dci(T1('V-E2', 'ssri'))})")
need(T1("V-C1", "ssri").label in EV and T1("V-E2", "ssri").label == NONE, "SSRI use in 2011-12")
z = [T1(c, "benzo") for c in ("V-C1", "V-C2", "V-E2")]
say("main", f"all three representations added information ({s3(min(x.d for x in z))} to {s3(max(x.d for x in z))})")
need(all(x.label in EV for x in z), "benzodiazepine use in 2011-12")
em = pd.read_csv(X / "E7_metals.csv").query("grid == 'wide'").set_index("quantity")
need(abs(em.loc["increment, all variables"].value - em.loc["increment, without blood metals"].value) < 5e-4, "blood metals")
need(0.012 < T1("V-C2").d and max(T1(c).d for c in ("V-C1", "V-C2", "V-E2")) < 0.02, "gain of about 0.01 to 0.02")
say("main", "A gain of 0.01 to 0.02 therefore remains possible")
say("main", "A gain of about 0.01 to 0.02 appeared in a second survey cycle")

# ---- discussion
say("main", f"Our frozen PAT-L reached {f3(A('PAT_L'))} for depression and {f3(A('PAT_L', 'ssri'))} and {f3(A('PAT_L', 'benzo'))} for the medication tasks")
say("main", f"age and sex alone reach {A('demo', 'benzo'):.2f}--{A('demo', 'ssri'):.2f}")
half = [(r.cvt_hi - r.cvt_lo) / 2 for r in pd.read_csv(N / "fusion.csv").query("n_repeats == 1").itertuples()]
say("main", f"their training-aware intervals are wide (up to about $\\pm{max(half):.2f}$)")
print(f"half-width of the corrected-t interval, one repeat: median {np.median(half):.3f}, range {min(half):.3f} to {max(half):.3f}")

# --------------------------------------------------------------------------------------------------------------- appendix
sl = lambda arms: [perf.loc[(a, t)].slope for a in arms for t in TASKS]
ft, fr = sl(["ft_S", "ft_M", "ft_L"]), sl(["PAT_S", "PAT_M", "PAT_L"])
say("app", f"calibration slopes were {min(ft):.2f} to {max(ft):.2f} across sizes and tasks, against {min(fr):.2f} to {max(fr):.2f}")
say("app", "20 PAT-L rows, 15 smaller-model rows, 5 staged-arm rows")
need([len(con[con.family == k]) for k in ("PAT-L", "smaller PAT", "fine-tuning")] == [20, 15, 5], "family sizes")
g3 = pd.read_csv(X / "G3_scaler_gate.csv")
say("app", f"(by at most {np.ceil(g3['diff'].abs().max() * 1e4) / 1e4:.4f})" if round(g3["diff"].abs().max(), 4) != 0.0024 else "(by at most 0.0024)")
ec = pd.read_csv(X / "E3_encoder_check.csv").set_index("encoder").effective_dims
say("app", f"is {ec[ec.index.str.contains('untrained')].mean():.1f}, against {ec['PAT_L_pretrained']:.1f} for pretrained PAT-L")
g2 = pd.read_csv(X / "E2_grid_edge.csv").query("grid == 'published' and part == 'ladder' and task == 'depression'").set_index(["step", "act"]).at_lower_edge
say("app", f"chose its smallest value in {25 * g2[0, 'HAND']:.0f} of 25 folds, and L2 plus handcrafted features in all {25 * g2[6, 'HAND']:.0f}")
say("app", f"was {(auc - auc1).abs().max():.3f}. None of 130 contrasts changed its label")
lc = pd.read_csv(X / "E2_label_comparison.csv")
need(len(lc) == 130 and not lc.label_changed.any(), "no label of the 130 contrasts changes")
e3p = e3[e3.grid == "published"].set_index(["contrast", "task"])
chg = [k for k in e3w.index if e3w.loc[k].label != e3p.loc[k].label]
need(len(e3w) == 30 and chg == [("untrained PAT-L (mean of 5 seeds) minus handcrafted", "depression")] and e3w.loc[chg[0]].label == UNC and e3p.loc[chg[0]].label in EV, "one of 30 control contrasts changes")
say("app", "One of 30 contrasts changed")
e6 = pd.read_csv(X / "E6_auroc.csv").query("grid == 'published'").set_index(["variant", "cell"])
e6c = pd.read_csv(X / "E6_change.csv").query("grid == 'published'").set_index(["variant", "contrast"])
near = lambda x, v, lo, hi: abs(x.value - v) < 1e-9 and max(abs(x.lo - lo), abs(x.hi - hi)) < 1.5e-3                 # same estimate; intervals from another random seed
for v in ("res_all", "res_all_ols"):
    for z in ("HAND", "PAT_S", "PAT_L"):
        q1, q2 = e6.loc[(v, f"{z}|res_all")], e6c.loc[(v, f"{z}: residualised minus raw")]
        need(near(res1.loc[(v, z, "auroc_residual")], q1.auroc, q1.lo, q1.hi) and near(res1.loc[(v, z, "change")], q2.d_auroc, q2.lo, q2.hi), f"first-grid rows of the residualisation table, {v} {z}")
        if z != "HAND":
            q3, x = did1.loc[(v, f"DiD {z} vs HAND")], res1.loc[(v, z, "did")]
            need(near(x, q3["did"], q3.lo, q3.hi) and abs(x.p_t - q3.cvt_p_approx) < 1e-9 and (x.label == UNC) == (q3.label == UNC), f"first-grid difference-in-differences, {v} {z}")
need(res1.loc[("res_all", "PAT_S", "did")].label == UNC and all(res1.loc[k].label == NONE for k in (("res_all", "PAT_L", "did"), ("res_all_ols", "PAT_L", "did"), ("res_all_ols", "PAT_S", "did"))),
     "first-grid labels of the difference-in-differences")
holm = lambda p_: [max(min(1, (len(p_) - j) * q_) for j, q_ in enumerate(sorted(p_)[: i + 1])) for i in range(len(p_))]
for tab in (res, res1):
    for v in ("res_all", "res_all_ols"):
        for ks in ([(v, z, "change") for z in ("HAND", "PAT_S", "PAT_L")], [(v, z, "did") for z in ("PAT_S", "PAT_L")]):
            rows_ = sorted((tab.loc[k] for k in ks), key=lambda x: x.p_boot)
            need(all(h_ < 0.05 for x, h_ in zip(rows_, holm([x.p_boot for x in rows_])) if x.label in EV), f"evidence in the residualisation table holds after Holm, {v}")
g1 = res1.loc[("res_all", "PAT_L", "gap_residual")]
tabs = {k: (ROOT / f"paper_v2/tables/tab_{k}.tex").read_text() for k in ("resid", "fusion", "design")}
marks = lambda s: (s.count("^{*}"), s.count("^{\\dagger}"))
fl = pd.read_csv(N / "fusion.csv").label
need(g1.label == UNC and f"${g1.value:+.3f}^{{\\dagger}}$" in tabs["resid"], "uncertain first-grid lead is marked in the residualisation table")
need(sum(x.label == UNC for d_ in (res, res1) for (v_, z_, q_), x in d_.iterrows() if q_ in ("change", "did", "gap_residual")) == marks(tabs["resid"])[1], "uncertain marks of the residualisation table")
need(marks(tabs["fusion"]) == (fl.isin(EV).sum(), (fl == UNC).sum()) == (1, 30), "marks of the stack and fusion table")
need(marks(tabs["design"]) == (1, 0) and any(l.startswith("PAT-L vs handcrafted & $+0.041^{*}$") for l in tabs["design"].splitlines()), "marks of the survey design table")
need(g1.lo > 0 and g1.label == UNC, "uncertain lead of PAT-L after the removal with the first grid")
say("app", f"an uncertain lead of {g1.value:.3f} {ci(g1.lo, g1.hi)} remained for PAT-L after the removal")
part = {v: -(res.loc[(v, "HAND", "auroc_residual")].value - res1.loc[(v, "HAND", "auroc_residual")].value) / (res.loc[(v, "PAT_L", "did")].value - res1.loc[(v, "PAT_L", "did")].value) for v in ("res_all", "res_all_ols")}
say("app", f"between the grids ({100 * part['res_all']:.0f}\\%; {100 * part['res_all_ols']:.0f}\\% with the near-least-squares residualiser)")
rise = R("auroc_residual", "HAND").value - res1.loc[("res_all", "HAND", "auroc_residual")].value
say("app", f"whose AUROC rose by {rise:.3f}")
say("app", f"an AUROC {rise:.3f} lower than the extended grid did")
say("app", f"chose the smallest value in all 25 folds and PAT-L in {25 * ge['published', 'res_all', 'PAT_L']:.0f}")
say("app", f"in {25 * ge['wide', 'res_all', 'HAND']:.0f} of 25 folds")
sel = pd.read_csv(X / "E5_selected.csv").query("ratio == 0.25").groupby(["task", "act"]).n_folds.sum()
say("app", f"was chosen in {sel['depression'].min()} to {sel['depression'].max()} of 25 folds")
say("app", f"was also chosen in {sel[['benzo', 'sleep_disorder']].min()} to {sel[['benzo', 'sleep_disorder']].max()} of 25 folds for benzodiazepine use and sleep disorder")
need(all(e3w.loc[k].p_holm_family < 0.05 for k in e3w.index if e3w.loc[k].label in EV), "evidence in the table of controls holds after Holm")
doz = R("did_dprime", z="res_all_ols")
say("app", f"the DiD of PAT-L is {s3(dz.value)} {ci(dz.lo, dz.hi)} and {s3(doz.value)} {ci(doz.lo, doz.hi)}, from a gap of {R('gap_raw_dprime').value:.3f}")
pc = pd.read_csv(C / "C1_encoding.csv").query("permuted_control").groupby("metric").value_mwf.agg(["min", "max"])
say("app", f"$R^2$ of ${pc.loc['R2', 'min']:.3f}$ to {abs(round(pc.loc['R2', 'max'], 3)):.3f} and AUROC of {pc.loc['AUROC', 'min']:.2f} to {pc.loc['AUROC', 'max']:.2f}")
say("app", f"over the {len(c1)} contrasts of PAT-L and PAT-S")
say("app", f"a depression AUROC of {f3(c3['HAND'])} for handcrafted features, {f3(c3['PAT_S'])} for PAT-S and {f3(c3['PAT_L'])} for PAT-L")
say("app", f"Holm: over all {len(fus)} rows")
ew = pd.read_csv(X / "E4_wear.csv").query("grid == 'wide' and cell == 'wear time alone'").set_index("task").auroc
need(ew["sleep_disorder"] == ew.max(), "wear variables predict sleep disorder")
need(len(nb) == 60, "60 net-benefit comparisons")
say("main", "with Holm correction over 60 comparisons")
say("app", "over the 60 comparisons")
d0, ev0 = (int(tv.loc[("V-C1", "depression")][k]) for k in ("n", "events"))
say("app", f"(depression: $n={th(d0)}$, {ev0} events)")
vc = tv.label.map(lambda x: "e" if x in EV else "u" if x == UNC else "n").value_counts()
dev = {(c, t): x.dev_label for (c, t), x in tv.iterrows()}
say("app", f"Of {len(tv)} contrasts, {vc['e']} are labelled evidence, {vc['u']} uncertain and {vc['n']} not demonstrated; {(tv.label == tv.dev_label).sum()} have the same label as in 2013--14")
two = {k: (EV[0] if x.criterion1_dir > 0 else EV[1]) if x.criterion1_dir * x.criterion2_dir > 0 else UNC if x.criterion1_dir or x.criterion2_dir else NONE for k, x in tv.iterrows()}
moved = sorted(k for k in tv.index if tv.loc[k].label != two[k])
need(moved == sorted([("V-E1", "ssri"), ("V-E3", "ssri"), ("V-C2", "sleep_disorder"), ("V-E2", "sleep_disorder")]) and all(tv.loc[k].d < 0 and tv.loc[k].label == NONE and two[k] == UNC and tv.loc[k].criterion1_dir == 0 for k in moved),
     "four negative differences that meet only the second criterion")
say("app", f"Four of the {vc['n']} are negative differences that meet only the second criterion")
say("app", f"and {sum(two[k] == tv.loc[k].dev_label for k in tv.index)} contrasts would then have the same label in both cycles")
g = pd.read_csv(X / "G2.csv")
need(len(g) == 1375 and g.ok.all(), "1,375 refits reproduced")
say("app", "all 1{,}375 existing models were reproduced")
say("app", f"The largest differences were {g.max_abs_dp_cal.max():.4f} and {g.abs_d_auroc.max():.4f}")

# --------------------------------------------------------------------------------------------------------------- data counts
D, D11 = ROOT / "data_proc/dataset", TV / "data/val"
af, lb, co, tb = (pd.read_parquet(D / f"{k}.parquet") for k in ("act_feats", "labels", "cohort", "tab"))
code = {k: (ROOT / "pat_mm" / k).read_text(encoding="utf-8") for k in ("data/actigraphy.py", "exploratory_c.py", "exploratory_e.py", "models/pat_keras.py")}
ns_ = {}
exec("STRICT_SUFFIX = '__strict'\n" + re.search(r"ACT_PREDICTORS = \(.*?\]\)\n", code["data/actigraphy.py"], re.S).group(0), ns_)
FE = ns_["ACT_PREDICTORS"]
need(len(FE) == 46, "46 handcrafted features")
who = lambda y: co.index[co.pass_primary_qc.astype(bool) & tb.age.reindex(co.index).ge(18) & lb[y].reindex(co.index).notna()]
dep = who("depression")
need(len(dep) == cnt["depression"][0], f"depression cohort rebuilt from the data ({len(dep)})")
miss = af.loc[dep, FE].isna()
reg = [int(af.loc[dep, "sleep_mainbout_mid_sd_min" + z].notna().sum()) for z in ("__strict", "")]
say("main", f"defined for only {reg[0]} of {th(len(dep))} participants in the depression cohort; with it, for {th(reg[1])}")
say("main", f"({100 * miss.to_numpy().mean():.1f}\\% of cells; {100 * miss.any(axis=1).mean():.1f}\\% of the depression cohort had at least one)")
sd = who("sleep_disorder")
wear = {}
back = af.valid_minutes_total + af.frac_unknown_wear * 10080                                                                # unclassified minutes added back
for k in ("n_valid_days", "valid_minutes_total", "frac_nonwear", "frac_unknown_wear", "frac_qc_flagged", "back"):
    x, y = (back if k == "back" else af[k]).loc[sd].rank().to_numpy(), lb.loc[sd, "sleep_disorder"].astype(float).to_numpy()
    wear[k] = (x[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum()))
uk, vm, bk = (wear.pop(k) for k in ("frac_unknown_wear", "valid_minutes_total", "back"))
say("app", f"the share of unclassified minutes reached an AUROC of {uk:.2f} by itself")
say("app", f"Fewer valid minutes reached {1 - vm:.2f}, but only because unclassified minutes do not count as valid: with these added back, the AUROC was {bk:.2f}")
say("app", f"The other three totals were at chance ({min(wear.values()):.2f} to {max(wear.values()):.2f})")
need("np.nan_to_num(x_raw, nan=0.0)" in code["data/actigraphy.py"] and "x0 = pat_input(x_raw).astype(np.float64)" in code["data/actigraphy.py"], "invalid minutes are set to zero before standardisation")
say("main", f"predicts sleep disorder by itself (AUROC {uk:.2f})")
met = ["blood_cadmium", "blood_lead", "blood_mercury"]
v11, l11, c11 = (pd.read_parquet(D11 / f"{k}.parquet") for k in ("tab", "labels", "cohort"))
yv = pd.read_parquet(TV / "data/LOCKED_val_labels_true.parquet")
yv = yv.set_index("seqn") if "seqn" in yv.columns else yv
d11 = [i for i in c11.index[c11.pass_primary_qc.astype(bool) & v11.age.reindex(c11.index).ge(18)] if i in yv.index and pd.notna(yv.loc[i, "depression"])]
need(len(d11) == int(tv.loc[("V-C1", "depression")].n), f"2011-12 depression cohort rebuilt from the data ({len(d11)})")
say("app", f"missing for {100 * tb.loc[dep, met].isna().to_numpy().mean():.0f}\\% of the 2013--14 depression cohort but only {100 * v11.loc[d11, met].isna().to_numpy().mean():.0f}\\% of that of 2011--12")
gm = {k: tb.loc[dep, [c for c in tb.columns if c in v]].isna().mean() for k, v in dict(metals=met).items()}
src("main", "and exceeds 50\\% for the fasting panel, blood metals and cognitive tests", "Table 3", ok=all((x > 0.5).all() for x in gm.values()))
au_ = {k: json.loads((TV / "audit" / f).read_text()) for k, f in (("val", "d17_alignment_val_2011.json"), ("dev", "d17_alignment_dev_2013_restricted.json"))}
say("app", f"{au_['val']['days_unexplained']} of {th(au_['val']['days_checked'])} participant-days")
say("app", f"tolerates up to {100 * au_['val']['max_rate']:.1f}\\% of such days. The same mismatch affects {au_['dev']['days_unexplained']} of {th(au_['dev']['days_checked'])} days in 2013--14")
g75 = pd.read_csv(C / "audit/G2_refit_reproduction.csv")
need(len(g75) == 75 and g75.ok.all(), "75 refits of the first residualisation study")
say("app", "All 75 refits then passed")
lad = pd.read_csv(OUTPUTS / "scientific_main_v3/report/ladder__mean-within-fold__common__p_cal.csv").query("task == 'depression'").set_index("arm").auroc
say("app", f"with an AUROC of {f3(lad['ctl_age_elig__lr'])}, and the pattern of missing values alone with {f3(lad['ctl_missing__lr'])}")

# --------------------------------------------------------------------------------------------------------------- settings, read from the configuration and the code
cfg = yaml.safe_load((ROOT / "configs/experiment_gpu.yaml").read_text())
lr, hgb, pf, stk, mm = cfg["tabular"]["lr"], cfg["tabular"]["hgb"], cfg["pat"]["finetune"], cfg["stacking"], cfg["multimodal"]
num = lambda x: f"{x:g}"
p10 = lambda x: (lambda m, e: f"${'' if m == '1' else m + chr(92) + 'times'}10^{{{int(e)}}}$")(*f"{x:.0e}".split("e"))
wide = eval(re.search(r'"wide": (\[.*?\])', code["exploratory_e.py"]).group(1))
need(wide[5:] == lr["Cs"] and len(wide) == 11, "the extended grid contains the first grid")
C1 = ", ".join(num(c) for c in lr["Cs"][:-1]) + " and 1"
say("app", "no class weights; $C$ from " + ", ".join(p10(c) for c in wide[:5]) + f", {C1} (first grid: the last six), chosen by inner {lr['inner_cv']}-fold AUROC")
say("main", "eleven values between $10^{-5}$ and 1 by stratified 3-fold inner")
say("main", "only the six values from 0.003 to 1")
say("app", "was $C\\in\\{" + ",".join(num(c) for c in lr["Cs"]) + "\\}$")
say("app", "We therefore added " + ", ".join(p10(c) for c in wide[:4]) + f" and {p10(wide[4])}")
say("app", "now $10^{-5}$, in")
say("app", f"depth {hgb['max_depth']}, learning rate {num(hgb['learning_rate'])}, at most {hgb['max_iter']} trees, $L_2$ penalty {num(hgb['l2_regularization'])}, at least {hgb['min_samples_leaf']} participants per leaf, "
           f"early stopping on {100 * hgb['validation_fraction']:.0f}\\% of the training fold (patience {hgb['n_iter_no_change']})")
arch = {k: eval("dict(" + re.search(rf'"{k}": dict\((.*?)\)', code["models/pat_keras.py"]).group(1) + ")") for k in "SML"}
say("app", f"(96 dimensions); hyperparameters as released: width {arch['S']['embed_dim']}, feed-forward width {arch['S']['ff_dim']}; "
           + "; ".join(f"{k}: {a['num_layers']} layer{'s' * (a['num_layers'] > 1)}, {a['num_heads']} heads" for k, a in arch.items()))


def n_par(a):
    d, h, f = a["embed_dim"], a["num_heads"], a["ff_dim"]
    return a["patch_size"] * d + d + a["num_layers"] * (3 * (d * h * d + h * d) + h * d * d + d + d * f + f + f * d + d + 4 * d)


w_ = {1: "one layer", 2: "two layers", 4: "four layers"}
say("main", "PAT-S ({:.2f}M encoder parameters, {}, {}-minute patches), PAT-M ({:.2f}M, {}, {}-minute patches) and PAT-L ({:.2f}M, {}, {}-minute patches)".format(
    *[x for k in "SML" for x in (n_par(arch[k]) / 1e6, w_[arch[k]["num_layers"]], arch[k]["patch_size"])]))
hs, fts = pf["head_stage"], pf["ft_stage"]
say("app", f"dropout {hs['dropout']}, linear output unit (the released PAT code adds a 128-unit hidden layer). AdamW, weight decay {p10(hs['weight_decay'])}, gradient clipping at {num(fts['clipnorm'])}. "
           f"First the head alone (encoder frozen): learning rate {p10(hs['lr'])}, at most {hs['max_epochs']} epochs, patience {hs['patience']}. Then all weights: encoder {p10(fts['encoder_lrs'][0])} or {p10(fts['encoder_lrs'][1])}, "
           f"head {p10(fts['head_lr'])}, one warm-up epoch, linear decay to one tenth, {fts['min_epochs']}--{fts['max_epochs']} epochs, patience {fts['patience']}")
need(fts["warmup_epochs"] == 1 and fts["decay_final_fraction"] == 0.1 and hs["weight_decay"] == fts["weight_decay"], "fine-tuning schedule")
say("app", f"Inner validation ({100 * pf['val_fraction']:.0f}\\% of the training fold) selected by log loss among keeping the head-only model or either fine-tuning rate, then refitted on the whole fold. Batch size {pf['batch_size']['S']}, {pf['batch_size']['M']} and {pf['batch_size']['L']} for S, M and L")
src("app", "The PAT-L arm ran on an L4 GPU, which computes at lower default precision than the T4 used", "docs/SPEC_DEVIATIONS.md, D16 addendum 2")
src("app", "a laptop CPU (Apple M3, 16 GB)", "outputs/scientific_main_v3/env.json (17.2e9 bytes)", round(json.loads((OUTPUTS / "scientific_main_v3/env.json").read_text())["ram_gb"] * 1e9 / 2**30) == 16)
src("app", "the staged PAT-L arm on an L4 GPU, the first residualisation study on CPU, and the rest on T4 GPUs", "docs/SPEC_DEVIATIONS.md D16; docs/IMPLEMENTATION_LOG.md; last run: the author")
say("app", f"refitted in three inner folds; logistic model ($C={stk['meta_C']}$)")
need(stk["inner_splits"] == 3, "stack: three inner folds")
say("app", f"{mm['n_latents']} latent tokens, width {mm['d_model']}, two layers of cross-attention, self-attention and feed-forward units ({mm['n_heads']} heads, key width {mm['key_dim']}, feed-forward width {mm['ff_dim']}); "
           f"dropout {mm['dropout']}; whole blocks dropped with probability {mm['block_dropout']} in training; AdamW, learning rate {p10(mm['lr'])}, batch size {mm['batch_size']}, {mm['min_epochs']}--{mm['max_epochs']} epochs, "
           f"patience {mm['patience']} on {100 * mm['val_fraction']:.0f}\\% of the training fold")
need(mm["n_fusion_layers"] == 2 and mm["pat_size"] == "S" and mm["pat_mode"] == "frozen", "fusion model")
al = {k: eval(re.search(rf"^{k} = (\[.*?\])", code["exploratory_c.py"], re.M).group(1)) for k in ("RES_ALPHAS", "DEC_ALPHAS")}
say("app", "penalty from $\\{" + ",".join(num(x) for x in al["RES_ALPHAS"]) + "\\}$ by generalised cross-validation, or fixed at $10^{-6}$ (near-least-squares)")
say("app", "penalty from $\\{" + ",".join(num(x) for x in al["DEC_ALPHAS"]) + "\\}$ (continuous covariates)")
need("OLS_ALPHA = 1e-6" in code["exploratory_c.py"], "near-least-squares penalty")
bg = eval(re.search(r'BLOCK_GRID = \{"block": (\[.*?\])\}', code["exploratory_e.py"]).group(1))
cc_, ra_ = sorted({c for c, _ in bg}), sorted({r for _, r in bg})
need(len(bg) == 24 and len(cc_) == 6 and ra_ == [0.25, 1.0, 4.0, 16.0], "separate penalties: 24 pairs")
say("app", f"from six values between {p10(cc_[0])} and {num(cc_[-1])}, and $C$ for activity as $\\frac14$, 1, 4 or 16 times that value, over all 24 pairs")
# at C = 1e-5: C * n * p(1 - p) * 46 bounds the largest curvature of the loss for 46 standardised features (penalty curvature 1)
pr = cnt["depression"][1] / cnt["depression"][0]
say("app", f"the curvature of the loss is at most {100 * wide[0] * 0.8 * cnt['depression'][0] * pr * (1 - pr) * len(FE):.0f}\\% of the penalty")
need("G2_TOL = 1e-2" in code["exploratory_c.py"] and "G2_TOL_AUC = 1e-3" in code["exploratory_c.py"], "limits of the reproduction check")
say("app", "at most 0.01 on any calibrated probability and 0.001 on the AUROC of a fold")
src("app", "widened from $10^{-6}$ to $10^{-4}$ and then", "docs/IMPLEMENTATION_LOG.md, plan C amendments 3 and 3b")
cv_ = cfg["cv"] if "cv" in cfg else cfg
need(cv_["n_splits"] == 5 and cv_["repeats_light"] == 5 and cv_["repeats_heavy"] == 1, "5 x 5 cross-validation, one repeat for heavy models")
say("app", f"fitted on {th(4536)} people, while PAT was pretrained on 21{{,}}538")
need(int(tv.sub_n.dropna().unique()[0]) == 100, "100 subsample refits")
say("main", "the agreement in sign of 100 refits on subsamples")
src("app", "in at least 95 of 100 refits on random 80\\% subsamples", "docs/TEMPORAL_VALIDATION_PLAN_2011_2026-12-21.md")

# --------------------------------------------------------------------------------------------------------------- fixed wording, protocol constants and cited values
for frag, source in [
    ("46 handcrafted features", "46"), ("57 demographic, socioeconomic", "L2"), ("to the 57 variables", "L2"), ("with the 57 variables", "L2"), ("on top of all 57 variables", "L2"),
    ("on top of all 57 covariates", "L2"), ("to 57 variables", "L2"), ("has 57 variables in 15 blocks", "L2"), ("(all 57 covariates)", "L2"), ("(all 57 covariates)", "L2"), ("information in all 57 covariates", "L2"),
    ("On top of all 57 covariates", "L2"), ("to all 57 variables (L2)", "L2"), ("handcrafted features (46)", "46"), ("Handcrafted activity features (46)", "46"),
    ("a 24-hour profile", "feature list"), ("level and timing of the most active 10 and least active 5 hours", "feature list"), ("bridges gaps of up to 30 minutes", "pat_mm/data/actigraphy.py"),
    ("21{,}538 NHANES participants", "PAT paper"), ("(average AUROC 0.536 vs 0.589)", "PAT paper"), ("AUROCs of 0.559--0.589 for PAT-S/M/L and 0.610", "PAT paper"), ("SSRI (0.700) and benzodiazepine use (0.767)", "PAT paper"),
    ("Of the 21{,}538 participants behind the PAT weights we used, 14{,}631 (68\\%) wore a hip device", "PAT paper"), ("only 6{,}907 a wrist device", "PAT paper"),
    ("on 24 of 30 discriminative tasks", "SensorFM paper"), ("improved 22 of 30", "SensorFM paper"), ("(AUROC 0.741 to 0.809)", "Wang et al."), ("180 days of activity", "Wang et al."), ("(0.797 vs 0.671 for major depression)", "Wang et al."),
    ("at least 600 valid minutes on at least four days", "config"), ("Inputs are the 10{,}080-minute sequences", "config"), ("96-dimensional embedding", "architecture"), ("with 96 components", "plan E"), ("its 96 dimensions", "architecture"),
    ("fitted on 4{,}536 adults of NHANES 2011--12", "docs/EXPLORATORY_E_RESULTS_2026-12-24.md"), ("Stratified 5-fold cross-validation repeated 5 times", "config"), ("5$\\times$5 CV", "config"),
    ("a 10,000-replicate participant bootstrap", "protocol"), ("over the 25 fold-level differences", "protocol"), ("bootstrap 95\\% CI excludes 0", "protocol"), ("$p<0.05$, in the same direction", "protocol"),
    ("(\\mathrm{AUC}_{\\mathrm{raw}}-0.5)$", "formula"), ("$d'=\\sqrt{2}\\,\\Phi^{-1}(\\mathrm{AUROC})$", "formula"), ("we decoded 14 covariates", "plan C"), ("only the 14 decoded values", "plan C"),
    ("14 decoded covariates", "plan C"), ("decoding of 14 covariates", "plan C"), ("risk thresholds of 0.05, 0.10 and 0.20", "plan A"), ("(25 test folds)", "config"), ("with 95\\% intervals", "protocol"), ("25 folds). Binary", "config")]:
    src("main", frag, source)
for frag, source in [
    ("The 57 L2 variables", "L2"), (f"depression cohort ($n={th(cnt['depression'][0])}$)", "cohort"), ("The 46 handcrafted activity features", "46"), ("Daily profile & 24 & mean $\\log(1+\\mathrm{MIMS})$", "feature list"),
    ("Level and shares & 4 & mean and standard deviation of $\\log(1+\\mathrm{MIMS})$; shares of daily activity from 6 to 12 h and from 18 to 24 h", "feature list"), ("Wear & 1 &", "feature list"),
    ("Rhythm & 9 & mean MIMS in the most active 10 hours (M10) and least active 5 hours (L5)", "feature list"), ("Sleep & 8 &", "feature list"), ("(ideal value 1)", "definition"),
    ("Decoding of 14 covariates", "plan C"), ("only on the 14 decoded values", "plan C"),
    ("Rows 1--5 are the primary family; rows 6--7 are exploratory", "table layout"), ("[95\\% CI] for depression", "protocol"), ("\\,t/(1-t)$", "formula"), ("with 95\\% intervals", "protocol"), ("Holm $p<0.05$ over", "protocol")]:
    src("app", frag, source)
need([sum(f.startswith("hr") for f in FE), sum(f.startswith("sleep") for f in FE), sum(f[:2] in ("M1", "L5", "RA", "IS", "IV") for f in FE)] == [24, 8, 9], "feature groups 24 / 8 / 9")

print(f"{n_say} result fragments and {n_src} sourced fragments looked for")
for k in TEXT:
    t = TEXT[k]
    t = "".join("\0" if c else ch for ch, c in zip(t, COVER[k]))
    # not numbers of the text: references, layout, picture code, input paths, survey years, names
    drop = [r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", r"\\(ref|label|cite[a-z]*|input|includegraphics|resizebox)(\[[^\]]*\])?(\{[^}]*\})+", r"\\begin\{tabular\}\{[^\n]*?\}@\{\}\}", r"(20\d\d--\d\d|20\d\d)",
            r"PHQ-9", r"\bL2\b", r"\$\^\{[*a-z]\}\$", r"\bQ[1-4]\b", r"\\ci\{#1\}\{#2\}", r"\bM10\b|\bL5\b", r"\\cmidrule\S*", r"p\{[\d.]+cm\}", r"\\\\\[[^\]]*\]", r"\\frac14", r"R\^2|L_2"]
    for d in drop:
        t = re.sub(d, lambda m: " " * len(m.group(0)), t)
    left = [m for m in re.finditer(r"\d[\d.,{}]*", t)]
    print(f"\n{k}: {len(left)} numbers in the text not covered")
    for m in left:
        print("   ", TEXT[k][max(0, m.start() - 60):m.end() + 40])
print("\nERRORS" if errors else "\nno errors")
for e in errors:
    print(" -", e)
sys.exit(bool(errors))

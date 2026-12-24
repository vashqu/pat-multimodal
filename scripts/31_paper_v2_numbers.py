"""Numbers for version 2 of the paper (paper_v2/). Reads stored predictions only: fits no model, encodes nothing.

Ridge models use the predictions selected from the extended penalty grid (plan E, outputs/exploratory_e_v3). Arms that were not part of
plan E come from the main runs: PAT-M (original grid), fine-tuned PAT, boosted trees, stack and fusion.
PAT-M contrasts use comparators fitted with the same (original) grid, so that only the representation differs.

  contrasts     pre-specified, PAT-L, smaller-PAT and fine-tuning contrasts with labels and Holm p-values
  performance   AUROC, AUPRC, Brier score, calibration slope of every arm
  fusion        stack / fusion vs logistic regression, on the shared repeat
  design        survey-design intervals (Rao-Wu) for depression
  antidep       depression contrasts scored without antidepressant users
  net_benefit   decision curves and changes in net benefit
  residual      share of signal removed, residual gaps, DiD on the AUROC and d' scales
  residual_first  the same with the first (original) penalty grid, for the appendix table

    PYTHONPATH=. .venv/bin/python scripts/31_paper_v2_numbers.py [--n-boot 10000] [--jobs 6] [--sections ...]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np                                                                                       # noqa: E402
import pandas as pd                                                                                      # noqa: E402
from scipy.stats import norm                                                                             # noqa: E402

from pat_mm import exploratory as E                                                                      # noqa: E402
from pat_mm import exploratory_c as C                                                                    # noqa: E402
from pat_mm import metrics as M                                                                          # noqa: E402
from pat_mm.paths import DATA_PROC, OUTPUTS, ROOT                                                        # noqa: E402
from pat_mm.provenance import atomic_write_text                                                          # noqa: E402

V3, GPU, PLAN_E = OUTPUTS / "scientific_main_v3", OUTPUTS / "scientific_gpu_v1_merged", OUTPUTS / "exploratory_e_v3"
OUT = OUTPUTS / "paper_v2"
TASKS = ["depression", "ssri", "benzo", "sleep_disorder", "sleep_abnormal"]
# arm -> (ladder step, activity) in the plan E folds; step 0 = activity alone, 1 = age + sex, 2 = + socioeconomic, 6 = all 57 (L2)
LADDER = {"HAND": (0, "HAND"), "PAT_S": (0, "PAT_S"), "PAT_L": (0, "PAT_L"), "demo": (1, "none"), "demo+HAND": (1, "HAND"),
          "demo+PAT_S": (1, "PAT_S"), "demo+PAT_L": (1, "PAT_L"), "ses": (2, "none"), "L2": (6, "none"), "L2+HAND": (6, "HAND"),
          "L2+PAT_S": (6, "PAT_S"), "L2+PAT_L": (6, "PAT_L")}
MAIN = {"PAT_M": (GPU, "l4_probe_M__lr"), "L2+PAT_M": (GPU, "l4_probe_tab_M__lr"), "ft_S": (GPU, "l5_ft_S"), "ft_M": (GPU, "l5_ft_M"),
        "ft_L": (GPU, "l5_ft_L"), "L2_trees": (GPU, "l2_tab__hgb"), "stack": (GPU, "l6_stack_S"), "fusion": (GPU, "l7_mm_S"),
        "HAND_original": (V3, "l3_act__lr"), "L2_original": (V3, "l2_tab__lr")}
SINGLE = {"ft_S", "ft_M", "ft_L", "stack", "fusion"}                                                      # one repeat
THRESHOLDS = (0.05, 0.10, 0.20)


VERSION = json.loads((PLAN_E / "provenance.json").read_text())["version"]
cache_file = lambda task: OUT / "cache" / f"ladder_wide_{task}_{VERSION[:12]}.parquet"


def build_cache(task):
    """Extended-grid ladder predictions of one task in a single file, so that every worker does not read 25 folds."""
    if not cache_file(task).exists():
        parts = [pickle.loads((PLAN_E / "folds" / f"ladder_{task}_r{r}_f{f}.pkl").read_bytes()) for r in range(5) for f in range(5)]
        assert {p["version"] for p in parts} == {VERSION}
        d = pd.concat([p["preds"] for p in parts], ignore_index=True)
        tmp = cache_file(task).with_suffix(f".tmp{os.getpid()}")
        d[d.grid == "wide"].drop(columns=["grid"]).reset_index(drop=True).to_parquet(tmp)
        os.replace(tmp, cache_file(task))


@lru_cache(maxsize=None)
def ladder(task):
    return pd.read_parquet(cache_file(task))


@lru_cache(maxsize=None)
def frame(task, arm):
    """Predictions of one arm: repeat, fold, seqn, y, p_cal."""
    if arm in LADDER:
        s, a = LADDER[arm]
        d = ladder(task)
        d = d[(d.step == s) & (d.act == a)][["repeat", "fold", "seqn", "y", "p_cal"]].assign(p_raw=np.nan).reset_index(drop=True)
    else:
        d = E.load_checked(*(MAIN[arm][0], task, MAIN[arm][1]))
    n = d.groupby("repeat").size()
    assert d.repeat.nunique() == (1 if arm in SINGLE else 5) and n.nunique() == 1, (task, arm)
    return d


# ---------------------------------------------------------------------------------------------------------------- jobs (one row each)
def job_contrast(task, a, b, n_boot):
    return {"task": task, "arm_a": a, "arm_b": b, **E.contrast(frame(task, a), frame(task, b), n_boot=n_boot, seed=0)}


def job_performance(task, arm, n_boot):
    d = frame(task, arm)
    fm, y, p = M.fold_metrics(d), d.y.to_numpy(), d.p_cal.to_numpy()
    return {"task": task, "arm": arm, "n_repeats": d.repeat.nunique(), "n": d.seqn.nunique(), "events": int(d.drop_duplicates("seqn").y.sum()),
            "auroc": M.aggregate_cv(d)["auroc"], "auprc": np.average(fm.auprc, weights=fm.n), "brier": M.brier(y, p),
            "slope": M.calibration_summary(y, p)["calibration_slope"]}


def job_design(status, a, b, col, n_boot):
    d = pd.read_parquet(DATA_PROC / "dataset" / "survey_design_full.parquet")
    d = (d if d.index.name == "SEQN" else d.set_index("SEQN")).assign(ONE=1.0)
    da, db, _ = E.paired_on_common(frame("depression", a), frame("depression", b))
    draw, w = M.rao_wu_replicates(d, np.unique(da.seqn), col, 0)
    c = M.compare_cv(da, db, n_boot=n_boot, seed=0, weights=w, replicate_weights=draw)
    return {"status": status, "arm_a": a, "arm_b": b, "weight": "none" if col == "ONE" else "MEC", "d": c["d_auroc"], "lo": c["d_auroc_lo"], "hi": c["d_auroc_hi"]}


def job_antidep(population, col, a, b, n_boot):
    da, db = frame("depression", a), frame("depression", b)
    lab = pd.read_parquet(DATA_PROC / "dataset" / "labels.parquet").loc[np.unique(da.seqn), [col, "depression"]]
    keep = lab.index[lab[col] == 0]
    share = lab.groupby("depression")[col].mean()                                                         # users among those with known use
    return {"population": population, "arm_a": a, "arm_b": b, "users_among_cases": share[1], "users_among_controls": share[0],
            **E.contrast(da[da.seqn.isin(keep)], db[db.seqn.isin(keep)], n_boot=n_boot, seed=0)}


def job_net_benefit(task, a, n_boot):
    return [{"task": task, "arm_a": a, "arm_b": "L2", **r} for r in E.delta_net_benefit(frame(task, a), frame(task, "L2"), THRESHOLDS, n_boot, seed=0)]


def raw_frames(grid):
    """Depression, activity alone, features as they are: predictions by representation, for one penalty grid."""
    if grid == "wide":
        return {k: frame("depression", k) for k in ("HAND", "PAT_S", "PAT_L")}
    d = pd.concat([pickle.loads((PLAN_E / "folds" / f"ladder_depression_r{r}_f{f}.pkl").read_bytes())["preds"] for r in range(5) for f in range(5)], ignore_index=True)
    d = d[(d.grid == grid) & (d.step == 0)]
    return {k: d[d.act == k][["repeat", "fold", "seqn", "y", "p_cal"]].assign(p_raw=np.nan).reset_index(drop=True) for k in ("HAND", "PAT_S", "PAT_L")}


def job_residual(variant, n_boot, grid="wide"):
    """Depression, activity alone: raw vs residual features. One shared bootstrap for the three representations (seed of plan E)."""
    parts = [pickle.loads((PLAN_E / "folds" / f"resid_depression_r{r}_f{f}.pkl").read_bytes())["preds"] for r in range(5) for f in range(5)]
    d = pd.concat(parts, ignore_index=True)
    d = d[(d.grid == grid) & (d.step == variant)]
    reps = ["HAND", "PAT_S", "PAT_L"]
    fr = {f"{k}|raw": x for k, x in raw_frames(grid).items()} | {
        f"{k}|res": d[d.act == k][["repeat", "fold", "seqn", "y", "p_cal"]].assign(p_raw=np.nan).reset_index(drop=True) for k in reps}
    obs, bt = C.joint_auroc_boot(fr, n_boot, 43)
    folds = {k: C.fold_aurocs(v) for k, v in fr.items()}
    dp = lambda x: np.sqrt(2) * norm.ppf(x)
    q = {}
    for k in reps:
        q[k, "auroc_raw"] = lambda v, k=k: v[f"{k}|raw"]
        q[k, "auroc_residual"] = lambda v, k=k: v[f"{k}|res"]
        q[k, "change"] = lambda v, k=k: v[f"{k}|res"] - v[f"{k}|raw"]
        q[k, "share_removed"] = lambda v, k=k: (v[f"{k}|raw"] - v[f"{k}|res"]) / (v[f"{k}|raw"] - .5)
        if k != "HAND":
            for scale, g in (("", lambda x: x), ("_dprime", dp)):
                q[k, "gap_raw" + scale] = lambda v, k=k, g=g: g(v[f"{k}|raw"]) - g(v["HAND|raw"])
                q[k, "gap_residual" + scale] = lambda v, k=k, g=g: g(v[f"{k}|res"]) - g(v["HAND|res"])
                q[k, "did" + scale] = lambda v, k=k, g=g: (g(v[f"{k}|res"]) - g(v["HAND|res"])) - (g(v[f"{k}|raw"]) - g(v["HAND|raw"]))
    n_test = float(M.fold_metrics(fr["HAND|raw"]).n.mean())
    n = float(fr["HAND|raw"].seqn.nunique())
    rows = []
    for (k, name), f in q.items():
        v = f(bt)
        row = {"residualiser": variant, "rep": k, "quantity": name, "value": f(obs), "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5)}
        if name in ("change", "gap_raw", "gap_residual", "did"):                                           # quantities with a fold-level version
            t = M.corrected_repeated_cv_t(f(folds).to_numpy(), n - n_test, n_test)
            row |= {"p_boot": M.centered_bootstrap_p(v, f(obs)), "p_t": t["p_approx"], "label": E.label(row["lo"], row["hi"], t["p_approx"], 5, t["mean"])}
        rows.append(row)
    return rows


def run(spec):
    name, args = spec
    return name, globals()[f"job_{name}"](*args)


# ---------------------------------------------------------------------------------------------------------------- job lists
NEW_CONTRASTS = ([("ft_L", "HAND"), ("ft_L", "PAT_L"), ("PAT_M", "HAND_original"), ("L2+PAT_M", "L2_original")]
                 + [(x, y) for x in ("stack", "fusion") for y in ("L2", "L2+HAND", "L2+PAT_S", "L2+PAT_L")] + [("L2_trees", "L2")])
ARMS = ["demo", "ses", "HAND", "PAT_S", "PAT_M", "PAT_L", "ft_S", "ft_M", "ft_L", "demo+HAND", "demo+PAT_S", "demo+PAT_L", "L2", "L2_trees",
        "L2+HAND", "L2+PAT_S", "L2+PAT_M", "L2+PAT_L", "stack", "fusion", "HAND_original", "L2_original"]
DESIGN = [("pre-specified", "L2+HAND", "L2"), ("pre-specified", "L2+PAT_S", "L2"), ("pre-specified", "stack", "L2_trees"),
          ("pre-specified", "fusion", "L2_trees"), ("pre-specified", "fusion", "stack"), ("exploratory", "L2+PAT_L", "L2"), ("exploratory", "PAT_L", "HAND")]
ANTIDEP = [("L2+HAND", "L2"), ("L2+PAT_S", "L2"), ("L2+PAT_L", "L2"), ("PAT_L", "HAND"), ("demo+HAND", "demo"), ("demo+PAT_S", "demo"), ("demo+PAT_L", "demo")]


def jobs_for(section, B):
    if section == "contrasts":
        return [("contrast", (t, a, b, B)) for t in TASKS for a, b in NEW_CONTRASTS]
    if section == "performance":
        return [("performance", (t, a, B)) for t in TASKS for a in ARMS]
    if section == "design":
        return [("design", (s, a, b, w, B)) for s, a, b in DESIGN for w in ("ONE", "WTMEC2YR")]
    if section == "antidep":
        return [("antidep", (p, c, a, b, B)) for p, c in (("no SSRI", "ssri_use"), ("no antidepressant", "antidep_use")) for a, b in ANTIDEP]
    if section == "net_benefit":
        return [("net_benefit", (t, a, B)) for t in TASKS for a in ("HAND", "PAT_L", "L2+HAND", "L2+PAT_L")]
    if section == "residual":
        return [("residual", (v, B)) for v in ("res_all", "res_all_ols")]
    if section == "residual_first":
        return [("residual", (v, B, "published")) for v in ("res_all", "res_all_ols")]
    raise ValueError(section)


def contrast_table(new):
    """All labelled contrasts of the paper. Bootstrap results that plan E already holds are read, not drawn again."""
    inc = pd.read_csv(PLAN_E / "E2_increments.csv").set_index(["task", "step", "a", "b"])
    gpu = pd.read_csv(GPU / "report/contrasts__mean-within-fold__common__p_cal.csv")
    gpu = gpu[(gpu.status == "ok") & gpu.contrast.isin(["C3", "C4", "C5"])].set_index(["task", "contrast"])
    new = new.set_index(["task", "arm_a", "arm_b"])

    def from_inc(t, step, a, b="none"):
        r = inc.loc[(t, step, a, b)]
        return {"d": r.d_auroc, "lo": r.lo, "hi": r.hi, "p_boot": r.p_centered_approx, "p_t": r.cvt_p_approx, "n_repeats": 5, "auroc_a": r.auroc_a, "auroc_b": r.auroc_b}

    def from_new(t, a, b):
        r = new.loc[(t, a, b)]
        return {"d": r.d_auroc, "lo": r.d_auroc_lo, "hi": r.d_auroc_hi, "p_boot": r.p_centered_approx, "p_t": r.cvt_p_approx, "n_repeats": r.n_repeats, "auroc_a": r.auroc_a, "auroc_b": r.auroc_b}

    def from_gpu(t, c):
        r = gpu.loc[(t, c)]
        return {"d": r.d_auroc, "lo": r.d_auroc_lo, "hi": r.d_auroc_hi, "p_boot": r.p_centered_approx, "p_t": r.cvt_p_approx, "n_repeats": 1, "auroc_a": r.auroc_a, "auroc_b": r.auroc_b}
    spec = [("pre-specified", "L2 + handcrafted vs L2", lambda t: from_inc(t, 6, "HAND")), ("pre-specified", "L2 + PAT-S vs L2", lambda t: from_inc(t, 6, "PAT_S")),
            ("pre-specified", "Stack vs L2, trees", lambda t: from_gpu(t, "C3")), ("pre-specified", "Fusion vs L2, trees", lambda t: from_gpu(t, "C4")),
            ("pre-specified", "Fusion vs stack", lambda t: from_gpu(t, "C5")),
            ("PAT-L", "PAT-L vs handcrafted", lambda t: from_inc(t, 0, "PAT_L", "HAND")), ("PAT-L", "PAT-L, fine-tuned, vs handcrafted", lambda t: from_new(t, "ft_L", "HAND")),
            ("PAT-L", "L2 + PAT-L vs L2", lambda t: from_inc(t, 6, "PAT_L")), ("PAT-L", "L2 + PAT-L vs L2 + handcrafted", lambda t: from_inc(t, 6, "PAT_L", "HAND")),
            ("smaller PAT", "PAT-S vs handcrafted", lambda t: from_inc(t, 0, "PAT_S", "HAND")), ("smaller PAT", "PAT-M vs handcrafted", lambda t: from_new(t, "PAT_M", "HAND_original")),
            ("smaller PAT", "L2 + PAT-M vs L2", lambda t: from_new(t, "L2+PAT_M", "L2_original")),
            ("fine-tuning", "PAT-L, fine-tuned, vs frozen", lambda t: from_new(t, "ft_L", "PAT_L"))]
    df = pd.DataFrame([{"family": fam, "contrast": name, "task": t, **f(t)} for fam, name, f in spec for t in TASKS])
    df["primary"] = (df.family == "pre-specified") & (df.task == "depression")
    df["p_holm"] = np.nan
    for idx in [df.index[df.primary], *(df.index[df.family == k] for k in ("PAT-L", "smaller PAT", "fine-tuning"))]:
        df.loc[idx, "p_holm"] = M.holm(df.loc[idx, "p_boot"])
    df.loc[df.primary, "p_holm_t"] = M.holm(df.loc[df.primary, "p_t"])
    second = df.p_holm.where(df.primary, df.p_t)                                                           # primary family: the Holm p replaces the t-criterion
    df["label"] = [E.label(r.lo, r.hi, p, r.n_repeats) for r, p in zip(df.itertuples(), second)]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--sections", nargs="*", default=["contrasts", "performance", "design", "antidep", "net_benefit", "residual", "residual_first"])
    a = ap.parse_args()
    B, tag = a.n_boot, "" if a.n_boot >= 10000 else f"__PROVISIONAL_boot{a.n_boot}"
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s = E.splits_identical(V3, GPU)
    assert s["ok"], s

    def save(df, name):
        atomic_write_text(OUT / f"{name}{tag}.csv", df.to_csv(index=False))
        print(f"{time.time() - t0:5.0f}s wrote {name}{tag}.csv ({len(df)} rows)", flush=True)

    specs = [(sec, j) for sec in a.sections for j in jobs_for(sec, B)]
    (OUT / "cache").mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as ex:
        list(ex.map(build_cache, TASKS))
        res = list(ex.map(run, [j for _, j in specs], chunksize=1))
    got = {sec: [r for (s_, _), (_, r) in zip(specs, res) if s_ == sec] for sec in a.sections}
    flat = lambda rows: pd.DataFrame([x for r in rows for x in (r if isinstance(r, list) else [r])])
    if "contrasts" in got:
        new = flat(got["contrasts"])
        save(contrast_table(new), "contrasts")
        f = new[new.arm_a.isin(["stack", "fusion", "L2_trees"])].reset_index(drop=True)
        f["p_holm"] = M.holm(f.p_centered_approx)
        save(f, "fusion")
    if "performance" in got:
        save(flat(got["performance"]), "performance")
    if "design" in got:
        save(flat(got["design"]), "design")
    if "antidep" in got:
        save(flat(got["antidep"]), "antidep")
    if "net_benefit" in got:
        nb = flat(got["net_benefit"])
        nb["p_holm"] = M.holm(nb.p_centered_approx)
        save(nb, "net_benefit")
        grid = np.round(np.arange(0.02, 0.3001, 0.01), 2)
        save(pd.concat([E.decision_curves({k: frame(t, k) for k in ("L2", "L2+HAND", "L2+PAT_L", "HAND", "PAT_L")}, grid).assign(task=t) for t in TASKS]), "decision_curves")
    if "residual" in got:
        r = flat(got["residual"])
        save(r, "residual")
        g = lambda a1, a2: float(norm.cdf(np.sqrt(norm.ppf(a1) ** 2 + norm.ppf(a2) ** 2)))                  # equal-variance normal scores, independent signals
        L2 = pd.read_csv(PLAN_E / "E2_auroc.csv").query("task == 'depression' and step == 6 and act == 'none'").auroc.item()
        v = r[(r.residualiser == "res_all") & (r.rep == "PAT_L")].set_index("quantity").value
        save(pd.DataFrame([{"baseline": L2, "added_signal": n, "auroc_alone": v[k], "expected_auroc": g(L2, v[k])}
                           for n, k in (("PAT-L residual", "auroc_residual"), ("PAT-L raw, if independent", "auroc_raw"))]), "normal_scores")
    if "residual_first" in got:
        save(flat(got["residual_first"]), "residual_first")
    sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
    atomic_write_text(OUT / f"provenance_{'_'.join(a.sections)}{tag}.json", json.dumps({
        "script_sha256": sha("scripts/31_paper_v2_numbers.py"), **{p: sha(p) for p in ("pat_mm/metrics.py", "pat_mm/exploratory.py", "pat_mm/exploratory_c.py")},
        "plan_e_version": json.loads((PLAN_E / "provenance.json").read_text())["version"], "n_boot": B, "status": "stored predictions only; no fits",
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))


if __name__ == "__main__":
    main()

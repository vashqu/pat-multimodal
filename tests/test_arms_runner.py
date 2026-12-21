import numpy as np
import pandas as pd
from pat_mm import arms as A, report
from pat_mm.config import load_config
from pat_mm.data.dataset import TaskView
from pat_mm.runner import plan_jobs, run_experiment
from pat_mm.cv import make_folds, split
from tests.conftest import make_synthetic_dataset


def _cfg():
    cfg = load_config("smoke.yaml")
    cfg["run"]["subsample"] = None
    cfg["cv"] = {"n_splits": 3, "repeats_light": 2, "repeats_heavy": 1, "stratify": True}
    cfg["tasks"] = {"depression": {"label": "depression", "min_age": 18, "forbidden_blocks": ["forbidden_blk"]},
                    "benzo": {"label": "benzo_use", "min_age": 18, "forbidden_blocks": []}}
    cfg["block_sets"] = {"l2_blocks": ["demo", "ses", "labs"]}
    cfg["arms"] = [{"name": "l0_demo__lr", "blocks": ["demo"], "model": "lr"},
                   {"name": "l1_ses__hgb", "blocks": ["demo", "ses"], "model": "hgb"},
                   {"name": "l2_tab__lr", "blocks": "@l2_blocks", "model": "lr"},
                   {"name": "l3_act__hgb", "blocks": [], "act": "hand", "model": "hgb"},
                   {"name": "l2x_forbidden__hgb", "blocks": ["demo", "forbidden_blk"], "model": "hgb"}]
    cfg["schedule"] = [{"group": "light", "arms_matching": ["l"]}]
    cfg["ensembles"] = [{"name": "ens_a", "members": ["l1_ses__hgb", "l2_tab__lr"]}]
    return cfg


def test_resolve_arms_flattens_block_sets():
    arms = A.resolve_arms(_cfg())
    assert arms[2].blocks == ["demo", "ses", "labs"] and not arms[2].heavy


def test_plan_jobs_skips_forbidden_blocks_and_counts():
    cfg = _cfg(); ds = make_synthetic_dataset()
    tv = {n: TaskView(ds, n, t) for n, t in cfg["tasks"].items()}
    jobs = plan_jobs(cfg, tv, A.resolve_arms(cfg), print)
    names = {(j.task, j.arm.name) for j in jobs}
    assert ("depression", "l2x_forbidden__hgb") not in names and ("benzo", "l2x_forbidden__hgb") in names
    assert len([j for j in jobs if j.task == "depression" and j.arm.name == "l0_demo__lr"]) == 2 * 3


def test_fit_predict_categorical_and_missing_handled():
    cfg = _cfg(); ds = make_synthetic_dataset(); tv = TaskView(ds, "benzo", cfg["tasks"]["benzo"])
    ctx = A.Context(ds, cfg)
    folds = make_folds(tv.y, 3, 1, 0); tr, te = split(folds, 0, 0)
    for arm in A.resolve_arms(cfg)[:4]:
        p, _ = A.fit_predict(arm, tv, ctx, tr, te, 0)
        assert p.shape == (len(te),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_runner_end_to_end_resume_and_report(tmp_path):
    cfg = _cfg(); ds = make_synthetic_dataset()
    run = run_experiment(cfg, "t", ds=ds, out_root=tmp_path, max_hours=0.2)
    n_files = len(list((run / "preds").rglob("*.parquet")))
    assert n_files > 0 and (run / "logs" / "jobs.jsonl").exists() and (run / "logs" / "resource.csv").exists()
    run_experiment(cfg, "t", ds=ds, out_root=tmp_path, max_hours=0.2)        # resume: nothing new to do
    assert len(list((run / "preds").rglob("*.parquet"))) == n_files
    made = report.make_ensembles(run, cfg)
    assert "benzo/ens_a" in made
    tab = report.ladder_table(run, ["benzo"], ref_arm="l1_ses__hgb", repeats=[0], n_boot=50, n_splits=3)
    assert {"l0_demo__lr", "l1_ses__hgb", "ens_a"} <= set(tab.arm) and tab.auroc.between(0, 1).all()
    ts = report.timing_summary(run)
    assert "sec_mean" in ts.columns and (ts.sec_mean > 0).all()
    f = pd.read_parquet(next((run / "preds").rglob("*.parquet")))
    from pat_mm.runner import PRED_COLS                 # v2 prediction schema (raw + calibrated, scope digest)
    assert list(f.columns) == PRED_COLS

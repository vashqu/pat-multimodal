"""Measured L7 resource benchmark (WP6 gate): PAT-S frozen tokens (560 x 96), full L2 token schema, batch 8.

Times training/inference steps for the frozen fusion model and (optionally) the LoRA variant and checks the gates:
process peak RSS < 10 GB, available system memory > 2 GB, swap growth < 1 GB (unknown telemetry is reported as such).
  .venv/bin/python scripts/09_bench_l7.py --n 512 --batch 8 --steps 40 --lora
"""
import argparse
import json
import time

import numpy as np

from pat_mm import provenance as pv
from pat_mm.config import load_config
from pat_mm.data.dataset import TaskView, build_dataset
from pat_mm.models import multimodal as mm
from pat_mm.paths import OUTPUTS
from pat_mm.utils.resources import ResourceMonitor

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--lora", action="store_true")
a = ap.parse_args()

cfg = load_config()
ds = build_dataset(cfg, log=lambda *x: None)
tv = TaskView(ds, "depression", cfg["tasks"]["depression"])
blocks = cfg["block_sets"]["l2_blocks"]
cols = tv.columns(blocks)
col_block = {c: b for b in blocks for c in ds.blocks[b]}
tab = tv.tab_matrix(cols)[: a.n]
rng = np.random.default_rng(0)
sch = mm.fit_token_schema(tab, cols, ds.kinds, col_block, np.arange(a.n), tv.seqn[: a.n], n_patches=560)
mcfg = mm.MultimodalConfig.from_cfg(cfg["multimodal"])
data = mm.tokenize_tabular(sch, tab, cols)
data["pat"] = rng.normal(size=(a.n, 560, 96)).astype("float32")
data["pat_mask"] = np.ones(a.n, "float32")
y = (rng.random(a.n) < .1).astype("float32")
res = {"n": a.n, "batch": a.batch, "tokens": 1 + 560 + len(sch.numeric) + len(sch.categorical), "l2_variables": len(cols)}
out = OUTPUTS / "bench"
out.mkdir(parents=True, exist_ok=True)
with ResourceMonitor(out / "l7_resource.csv", interval=1) as mon:
    model = mm.build_fusion_model(sch, mcfg)
    model(mm._take(data, np.arange(2)), training=False)
    res["trainable_params"] = mm.count_trainable(model)
    with mon.span("frozen_train") as st:
        info = mm.train_supervised(model, data, y, mm._take(data, np.arange(64)), y[:64],
                                   {**cfg["multimodal"], "batch_size": a.batch, "max_epochs": 1, "min_epochs": 1}, 0)
    res["frozen_train_epoch_seconds"] = info["history"][0]["seconds"]
    res["frozen_train_s_per_step"] = info["history"][0]["seconds"] / int(np.ceil(a.n / a.batch))
    res["frozen_span"] = st.as_dict()
    with mon.span("frozen_infer") as st:
        t0 = time.perf_counter(); mm.predict_logits(model, data); res["infer_s_per_sample"] = (time.perf_counter() - t0) / a.n
    res["infer_span"] = st.as_dict()
    if a.lora:
        lm, enc, lv = mm.build_lora_model(model, sch, mcfg, "S", cfg["pat"]["weight_set"], cfg["pat"]["input_size"])
        res["lora_params"] = int(sum(np.prod(v.shape) for v in lv))
        n = min(a.n, a.steps * a.batch)
        dl = {k: v[:n] for k, v in data.items() if k != "pat"}
        dl["minutes"] = rng.normal(size=(n, 10080)).astype("float32")
        with mon.span("lora_train") as st:
            inf = mm.train_supervised(lm, dl, y[:n], {k: v[:16] for k, v in dl.items()}, y[:16],
                                      {**cfg["multimodal"], "batch_size": a.batch, "max_epochs": 1, "min_epochs": 1}, 0,
                                      var_groups=[(lv, 1e-5), (model.trainable_variables, 1e-4)])
        res["lora_s_per_step"] = inf["history"][0]["seconds"] / int(np.ceil(n / a.batch))
        res["lora_span"] = st.as_dict()
spans = [res[k] for k in ("frozen_span", "infer_span", "lora_span") if k in res]
peak = max((s["peak_tree_rss_mb"] or 0) for s in spans)
avail = [s["min_sys_avail_gb"] for s in spans if s["min_sys_avail_gb"] is not None]
swap = [s["swap_growth_gb"] for s in spans if s["swap_growth_gb"] is not None]
res["gates"] = {"peak_rss_gb": round(peak / 1000, 2), "peak_rss_lt_10gb": peak / 1000 < 10,
                "min_available_gb": min(avail) if avail else None, "available_gt_2gb": (min(avail) > 2) if avail else "unknown",
                "max_swap_growth_gb": max(swap) if swap else None, "swap_growth_lt_1gb": (max(swap) < 1) if swap else "unknown"}
pv.atomic_write_json(out / "l7_bench.json", res)
print(json.dumps(res, indent=1, default=str))

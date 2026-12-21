"""Declarative comparison arms, fit scopes, and fit/predict dispatch (WP1/WP5/WP6).

An arm = (feature blocks) x (actigraphy representation) x (model):
  act: none | hand | pat_probe | pat_ft | stack | multimodal | controls
  model: lr | hgb (tabular-type arms), staged (L5), meta_lr (L6), l7 (L7/L8)
There is NO global preprocessing: every learned transform (PAT column scaler, embeddings computed from it, imputers,
encoders, calibrators) is fitted inside an explicit `FitScope` whose training ids are recorded. Frozen embeddings are
cached per (fit ids, output ids, input content, scaler, weights, implementation, representation) and shared between
arms whose scopes agree.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import provenance as pv
from .data import actigraphy as act
from .data.dataset import Dataset, TaskView
from .models.tabular import fit_predict_tabular

HEAVY_ACTS = ("pat_ft", "stack", "multimodal")


@dataclass
class ArmSpec:
    name: str
    blocks: list[str]
    model: str
    act: str = "none"
    pat_size: str | None = None
    overlap: bool = False
    options: dict = field(default_factory=dict)
    bases: list[str] = field(default_factory=list)
    controls: str | None = None
    tasks: list[str] | None = None       # restrict an arm to these tasks (None = all)

    @property
    def heavy(self) -> bool:
        return self.act in HEAVY_ACTS

    def spec_dict(self) -> dict:
        return {"name": self.name, "blocks": list(self.blocks), "model": self.model, "act": self.act,
                "pat_size": self.pat_size, "overlap": self.overlap, "options": dict(self.options),
                "bases": list(self.bases), "controls": self.controls, "tasks": self.tasks}


def _flatten_blocks(blocks, block_sets: dict) -> list[str]:
    out: list[str] = []
    items = [blocks] if isinstance(blocks, str) else list(blocks)
    for b in items:
        if isinstance(b, str) and b.startswith("@"):
            out += _flatten_blocks(block_sets[b[1:]], block_sets)
        elif isinstance(b, list):
            out += _flatten_blocks(b, block_sets)
        else:
            out.append(b)
    seen, uniq = set(), []
    for b in out:
        if b not in seen:
            seen.add(b); uniq.append(b)
    return uniq


def resolve_arms(cfg: dict, include_disabled: bool = False) -> list[ArmSpec]:
    arms = []
    for a in cfg["arms"]:
        if a.get("enabled", True) is False and not include_disabled:
            continue
        arms.append(ArmSpec(name=a["name"], blocks=_flatten_blocks(a.get("blocks", []), cfg.get("block_sets", {})),
                            model=a["model"], act=a.get("act", "none"), pat_size=a.get("pat_size"),
                            overlap=bool(a.get("overlap", False)), options=dict(a.get("options") or {}),
                            bases=list(a.get("bases", [])), controls=a.get("controls"),
                            tasks=list(a["tasks"]) if a.get("tasks") else None))
    names = [a.name for a in arms]
    assert len(names) == len(set(names)), "duplicate arm names"
    return arms


# ------------------------------------------------------------------ fit scopes
@dataclass(frozen=True)
class FitScope:
    task: str
    repeat: int
    outer_fold: int
    stage: str                 # outer_fit / inner_fit / head_fit / calibration / stack_inner
    train_seqn: tuple
    parent_scope_digest: str | None = None

    @property
    def fit_ids_digest(self) -> str:
        return pv.ids_digest(self.train_seqn)

    @property
    def digest(self) -> str:
        return pv.digest({"task": self.task, "repeat": self.repeat, "fold": self.outer_fold, "stage": self.stage,
                          "fit": self.fit_ids_digest, "parent": self.parent_scope_digest})

    def meta(self) -> dict:
        return {"task": self.task, "repeat": self.repeat, "outer_fold": self.outer_fold, "stage": self.stage,
                "n_fit": len(self.train_seqn), "fit_ids_digest": self.fit_ids_digest, "scope_digest": self.digest,
                "parent_scope_digest": self.parent_scope_digest}


def make_scope(task: TaskView, rows_task: np.ndarray, *, repeat=-1, fold=-1, stage="outer_fit", parent=None,
               exclude_task_rows: np.ndarray | None = None) -> FitScope:
    """Scope from task-relative row indices. Asserts unique ids, task eligibility and disjointness from `exclude`."""
    rows_task = np.asarray(rows_task)
    ids = task.seqn[rows_task]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("duplicate ids in fit scope")
    if exclude_task_rows is not None and len(np.intersect1d(rows_task, exclude_task_rows)):
        raise ValueError("fit scope overlaps the rows it will be evaluated on")
    return FitScope(task.name, int(repeat), int(fold), stage, tuple(int(i) for i in ids), parent)


class Context:
    """Run-level shared state: scoped PAT preprocessors and content-keyed embedding caches (memory LRU + disk)."""

    def __init__(self, ds: Dataset, cfg: dict, embed_cache_dir=None, log=print, max_mem_items: int = 6):
        self.ds, self.cfg, self.log = ds, cfg, log
        self.embed_cache_dir = Path(embed_cache_dir) if embed_cache_dir else None
        self._row_index = {int(s): i for i, s in enumerate(ds.seqn)}
        self._preps: OrderedDict = OrderedDict()
        self._mem: OrderedDict = OrderedDict()
        self._row_dig = None
        self.max_mem_items = max_mem_items
        self.fit_cache: dict = {}          # base-model predictions shared between L5/L2 arms and L6 refits
        self.stats = {"embed_computed": 0, "embed_mem_hits": 0, "embed_disk_hits": 0}

    @property
    def scaled(self):
        raise AttributeError("global PAT scaling was removed (SV01); use Context.scaled_for(scope, rows)")

    # ---- ids and digests
    def rows_of(self, seqn) -> np.ndarray:
        try:
            return np.array([self._row_index[int(s)] for s in seqn], dtype=np.int64)
        except KeyError as e:
            raise ValueError(f"participant {e} not in dataset") from None

    def row_digests(self) -> np.ndarray:
        if self._row_dig is None:
            self._row_dig = self.ds.act_row_digests()
        return self._row_dig

    def input_rule(self) -> str:
        return self.cfg["pat"].get("input_rule", "primary_qc")

    def _masked(self, rows: np.ndarray) -> np.ndarray:
        rule = self.input_rule()
        if rule == "legacy":
            if self.ds.legacy_x is None:
                raise ValueError("legacy PAT input requested but Dataset.legacy_x is not loaded")
            return self.ds.legacy_x[rows]
        qc = self.ds.act_qc
        if rule == "primary_qc" and qc is None:
            return act.pat_masked_rows(self.ds.act_x, None, rows, "known_wear")   # no QC supplied (synthetic data)
        return act.pat_masked_rows(self.ds.act_x, qc, rows, rule)

    # ---- preprocessing
    def preprocessor(self, scope: FitScope) -> act.PatPreprocessor:
        key = scope.fit_ids_digest + "|" + self.input_rule()
        if key in self._preps:
            self._preps.move_to_end(key)
            return self._preps[key]
        rows = self.rows_of(scope.train_seqn)
        prep = act.fit_pat_preprocessor(self._masked(rows), np.arange(len(rows)), seqn=np.asarray(scope.train_seqn),
                                        input_rule=self.input_rule())
        self._preps[key] = prep
        while len(self._preps) > 4:
            self._preps.popitem(last=False)
        return prep

    def scaled_for(self, scope: FitScope, rows: np.ndarray) -> np.ndarray:
        """Dataset-global `rows` transformed by the scaler fitted on the scope's training ids only."""
        return self.preprocessor(scope).transform(self._masked(np.asarray(rows)))

    # ---- embeddings
    def _weights_digest(self, size: str) -> str:
        from .models import pat_keras
        return pat_keras.weights_digest(size, self.cfg["pat"]["weight_set"])

    def embedding_key(self, size: str, scope: FitScope, rows: np.ndarray, tokens: bool = False) -> tuple[str, dict]:
        from .models import pat_keras
        prep = self.preprocessor(scope)
        pc = self.cfg["pat"]
        meta = {"size": size, "weight_set": pc["weight_set"], "weights_sha256": self._weights_digest(size),
                "impl": pat_keras.IMPL_VERSION, "input_size": int(pc["input_size"]), "input_rule": self.input_rule(),
                "qc_supplied": self.ds.act_qc is not None, "representation": "tokens" if tokens else "mean_pool",
                "dtype": "float32", "fit_ids_digest": scope.fit_ids_digest, "scaler_params_digest": prep.params_digest,
                "scaler_schema": prep.schema_version, "output_ids_digest": pv.ids_digest(self.ds.seqn[rows]),
                "output_content_digest": pv.sha256_bytes("".join(self.row_digests()[rows]).encode())}
        return pv.digest(meta)[:32], meta

    def embedding_for(self, size: str, scope: FitScope, rows: np.ndarray, *, tokens: bool = False) -> np.ndarray:
        """Frozen-encoder representation of dataset-global `rows` under the scope's scaler (mean-pooled 96-d, or
        patch tokens). Each sample is encoded independently (inference mode, no cross-sample statistics)."""
        from .models import pat_keras
        rows = np.asarray(rows)
        key, meta = self.embedding_key(size, scope, rows, tokens)
        if tokens and self.embed_cache_dir is not None:      # ~1 GB per full-cohort scope: disk-backed, never in RAM LRU
            return self._tokens_on_disk(size, scope, rows, key, meta)
        if key in self._mem:
            self._mem.move_to_end(key)
            self.stats["embed_mem_hits"] += 1
            return self._mem[key]
        e = self._disk_get(key, meta, len(rows))
        if e is None:
            pc = self.cfg["pat"]
            X = self.scaled_for(scope, rows)
            if tokens:
                e = pat_keras.embed_tokens(X, size, pc["weight_set"], pc["embed_batch_size"], pc["input_size"])
            else:
                e = pat_keras.embed(X, size, pc["weight_set"], pc["embed_batch_size"], pc["input_size"])
            e = np.asarray(e, dtype=np.float32)
            if not np.isfinite(e).all():
                raise ValueError("non-finite PAT embedding")
            self.stats["embed_computed"] += 1
            self._disk_put(key, meta, e)
        else:
            self.stats["embed_disk_hits"] += 1
        self._mem[key] = e
        while len(self._mem) > self.max_mem_items:
            self._mem.popitem(last=False)
        return e

    def _tokens_on_disk(self, size, scope, rows, key, meta):
        import os
        from .models import pat_keras
        e = self._disk_get(key, meta, len(rows))
        if e is not None:
            self.stats["embed_disk_hits"] += 1
            return e
        pc = self.cfg["pat"]
        self.embed_cache_dir.mkdir(parents=True, exist_ok=True)
        dest = self.embed_cache_dir / f"emb_{key}.npy"
        tmp = self.embed_cache_dir / f".emb_{key}.npy.tmp"
        n_p = pc["input_size"] // pat_keras.PAT_SIZES[size]["patch_size"]
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(rows), n_p, 96))
        bs = 256                                             # scale + encode in chunks: bounded memory
        enc_rows = np.asarray(rows)
        for i in range(0, len(enc_rows), bs):
            X = self.scaled_for(scope, enc_rows[i:i + bs])
            pat_keras.embed_tokens(X, size, pc["weight_set"], pc["embed_batch_size"], pc["input_size"], out=mm[i:i + bs])
        if not np.isfinite(mm).all():
            raise ValueError("non-finite PAT tokens")
        mm.flush(); del mm
        os.replace(tmp, dest)
        pv.atomic_write_json(self.embed_cache_dir / f"emb_{key}.json",
                             {"meta": meta, "sha256": pv.sha256_file(dest), "shape": [len(rows), n_p, 96], "tokens": True})
        self.stats["embed_computed"] += 1
        return np.load(dest, mmap_mode="r")

    def _disk_get(self, key, meta, n):
        if self.embed_cache_dir is None:
            return None
        p, m = self.embed_cache_dir / f"emb_{key}.npy", self.embed_cache_dir / f"emb_{key}.json"
        if not (p.exists() and m.exists()):
            return None
        side = pv.read_json(m)
        if side.get("meta") != pv.jsonable(meta) or pv.sha256_file(p) != side.get("sha256"):
            return None
        e = np.load(p, mmap_mode="r" if side.get("tokens") else None)
        if e.shape[0] != n or (not side.get("tokens") and not np.isfinite(e).all()):
            return None
        return e

    def _disk_put(self, key, meta, e):
        if self.embed_cache_dir is None:
            return
        self.embed_cache_dir.mkdir(parents=True, exist_ok=True)
        p = pv.atomic_save_npy(self.embed_cache_dir / f"emb_{key}.npy", e)
        pv.atomic_write_json(self.embed_cache_dir / f"emb_{key}.json",
                             {"meta": meta, "sha256": pv.sha256_file(p), "shape": list(e.shape),
                              "tokens": meta["representation"] == "tokens"})


# ------------------------------------------------------------------ feature matrices
def control_features(arm: ArmSpec, task: TaskView, ctx: Context) -> np.ndarray:
    """Design-only control features (explicit control arms only)."""
    l2 = ctx.cfg.get("block_sets", {}).get("l2_blocks", list(task.ds.blocks))
    blocks = [b for b in l2 if b in task.ds.blocks]
    if arm.controls == "age_eligibility":
        r = task.ds.availability_reasons
        el = [(r[b].astype(str) != "not_eligible_by_design").to_numpy(float) for b in blocks] if r is not None else []
        X = np.column_stack([task.ds.tab["age"].to_numpy(float)] + el)
    elif arm.controls == "missingness":
        X = np.column_stack([task.ds.avail[b].to_numpy(float) for b in blocks])
    else:
        raise ValueError(f"unknown controls {arm.controls}")
    return X[task.rows]


def tabular_part(arm: ArmSpec, task: TaskView) -> tuple[np.ndarray | None, list[int], list[str]]:
    if not arm.blocks:
        return None, [], []
    cols = task.columns(arm.blocks)
    cat = [i for i, c in enumerate(cols) if task.ds.kinds.get(c) == "categorical"]
    return task.tab_matrix(cols), cat, cols


def build_matrix(arm: ArmSpec, task: TaskView, ctx: Context) -> tuple[np.ndarray, list[int]]:
    """Scope-free feature matrix (task rows) for none/hand/controls arms. PAT arms are built per scope."""
    if arm.act in ("pat_probe",) + HEAVY_ACTS:
        raise ValueError("PAT-derived features must be built per fit scope")
    X, cat, _ = tabular_part(arm, task)
    parts = [] if X is None else [X]
    if arm.act == "hand":
        parts.append(task.act_feature_matrix(arm.options.get("act_feature_set", "primary"))[0])
    elif arm.act == "controls":
        parts.append(control_features(arm, task, ctx))
    if not parts:
        raise ValueError(f"arm {arm.name} has no features")
    return np.concatenate(parts, axis=1), cat


def _guard(arm: ArmSpec, task: TaskView, tr: np.ndarray, te: np.ndarray) -> None:
    task.check(arm.blocks, arm.overlap, arm.name)
    tr, te = np.asarray(tr), np.asarray(te)
    if len(np.intersect1d(tr, te)):
        raise ValueError("training and test rows overlap")
    if len(np.unique(task.seqn[tr])) != len(tr) or len(np.unique(task.seqn[te])) != len(te):
        raise ValueError("duplicate participants in fit/predict rows")


def fit_predict(arm: ArmSpec, task: TaskView, ctx: Context, tr: np.ndarray, te: np.ndarray, seed: int, *,
                repeat: int = -1, fold: int = -1) -> tuple[np.ndarray, dict]:
    """Fit on task rows `tr`, return calibrated probabilities for task rows `te` and an info dict (p_raw, scope,
    selected hyperparameters, diagnostics). Leakage guards run first, whatever the caller."""
    _guard(arm, task, tr, te)
    y = task.y
    scope = make_scope(task, tr, repeat=repeat, fold=fold, stage="outer_fit", exclude_task_rows=te)
    if arm.act == "pat_ft":
        from .models import pat_keras
        return pat_keras.fit_predict_l5(arm, task, ctx, tr, te, seed, scope)
    if arm.act == "stack":
        from .models import stacking
        return stacking.fit_predict_stack(arm, task, ctx, tr, te, seed, scope)
    if arm.act == "multimodal":
        from .models import multimodal
        return multimodal.fit_predict_multimodal(arm, task, ctx, tr, te, seed, scope)
    info: dict = {"scope": scope.meta()}
    if arm.act == "pat_probe":
        X_tab, cat, _ = tabular_part(arm, task)
        rows_g = task.rows

        def feats(fit_task_rows, out_task_rows, stage):
            sc = make_scope(task, fit_task_rows, repeat=repeat, fold=fold, stage=stage, parent=scope.digest)
            E = ctx.embedding_for(arm.pat_size, sc, rows_g[out_task_rows])
            return E if X_tab is None else np.concatenate([X_tab[out_task_rows], E], axis=1)

        def inner(itr, iva):
            a, b = tr[itr], tr[iva]
            both = np.concatenate([a, b])
            F = feats(a, both, "inner_fit")
            return F[:len(a)], F[len(a):]

        F = feats(tr, np.concatenate([tr, te]), "outer_fit")
        p = fit_predict_tabular(arm.model, F[:len(tr)], y[tr], F[len(tr):], ctx.cfg, cat, seed, info=info,
                                inner_features=inner, options=arm.options)
        info["pat_scope_note"] = "PAT scaler/embeddings refit for every inner fit and for the outer fit"
        return p, info
    X, cat = build_matrix(arm, task, ctx)
    if arm.options.get("matched_l7_protocol"):
        return _fit_predict_l7_matched(arm, task, ctx, tr, te, seed, scope, X, cat, info)
    p = fit_predict_tabular(arm.model, X[tr], y[tr], X[te], ctx.cfg, cat, seed, info=info, options=arm.options)
    return p, info


def _fit_predict_l7_matched(arm, task, ctx, tr, te, seed, scope, X, cat, info):
    """Matched-training-size baseline for L7 (sensitivity, not a replacement of the primary protocol): the tabular
    model is fitted on exactly L7's inner-fit rows (same stratified split, seed and val_fraction), its preprocessing and
    any inner tuning use those rows only, and its sigmoid calibrator is fitted on L7's inner-validation rows; the
    test fold is predicted once. No refit on the full outer-training fold, exactly like L7."""
    from .models.multimodal import l7_inner_split
    from .models.tabular import apply_calibrator, fit_sigmoid_calibrator
    y = task.y
    vf = float(ctx.cfg["multimodal"]["val_fraction"])
    itr, iva = l7_inner_split(y[tr], seed, vf)
    a, b = tr[itr], tr[iva]
    sc = make_scope(task, a, repeat=scope.repeat, fold=scope.outer_fold, stage="inner_fit", parent=scope.digest,
                    exclude_task_rows=np.concatenate([b, te]))
    opts = {k: v for k, v in arm.options.items() if k != "matched_l7_protocol"}
    sub: dict = {}
    fit_predict_tabular(arm.model, X[a], y[a], X[np.concatenate([b, te])], ctx.cfg, cat, seed, info=sub, options=opts)
    raw = np.asarray(sub["p_raw"], float)
    p_val, p_raw = raw[:len(b)], raw[len(b):]
    cal = fit_sigmoid_calibrator(p_val, y[b])
    p_cal = apply_calibrator(p_raw, cal)
    info.update({"p_raw": p_raw, "calibrator": cal, "inner_scope": sc.meta(),
                 "protocol": "matched to L7: fit on L7 inner-fit rows, calibrate on L7 inner-validation rows; no refit",
                 "n_fit": int(len(a)), "n_val": int(len(b)), "val_events": int(y[b].sum()), "fit_events": int(y[a].sum()),
                 "n_outer_train": int(len(tr)), "n_test": int(len(te)),
                 "inner_split": {"val_fraction": vf, "random_state": int(seed), "stratified": True,
                                 "fit_ids_digest": sc.fit_ids_digest, "val_ids_digest": pv.ids_digest(task.seqn[b])},
                 "selected_C": sub.get("selected_C"), "n_iter_hgb": sub.get("n_iter_hgb"),
                 "fit_internal_calibrator_discarded": sub.get("calibrator")})
    return p_cal, info

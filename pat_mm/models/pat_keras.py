"""PAT (Pretrained Actigraphy Transformer) encoder in Keras 3, weight-compatible with the released .h5 files.

The architecture mirrors the authors' notebooks exactly (layer order matters: the legacy .h5 weights are loaded
topologically): Reshape -> Dense(patch embedding) -> + fixed sin/cos positional embeddings -> N x post-LN
transformer blocks (MultiHeadAttention with key_dim = embed_dim). The only deviation is that attention scores are
not materialised unless `return_attention=True` (saves a lot of memory/time; weights are identical).

Sizes (from the PAT README): S = 1 layer/6 heads/patch 18, M = 2 layers/12 heads/patch 18, L = 4 layers/12 heads/patch 9.
"""
from __future__ import annotations
import gc
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import keras
from keras import layers, models

from ..paths import WEIGHTS
from ..utils.seed import set_seed

IMPL_VERSION = "patkeras-v2"   # encoder topology identical to the authors' (parity test); v2 = staged L5 + tokens
_WEIGHT_DIGESTS: dict = {}

PAT_SIZES = {
    "S": dict(patch_size=18, embed_dim=96, num_heads=6, ff_dim=256, num_layers=1, rate=0.1),
    "M": dict(patch_size=18, embed_dim=96, num_heads=12, ff_dim=256, num_layers=2, rate=0.1),
    "L": dict(patch_size=9, embed_dim=96, num_heads=12, ff_dim=256, num_layers=4, rate=0.1),
}


def weights_path(size: str, weight_set: str = "21k") -> Path:
    return WEIGHTS / f"PAT-{size}_{weight_set}_weights.h5"


def weights_digest(size: str, weight_set: str = "21k") -> str:
    """SHA256 of the released weight file (memoized by path, size and mtime)."""
    from ..provenance import sha256_file
    p = weights_path(size, weight_set)
    if not p.exists():
        return "absent"
    k = (str(p), p.stat().st_size, p.stat().st_mtime)
    if k not in _WEIGHT_DIGESTS:
        _WEIGHT_DIGESTS[k] = sha256_file(p)
    return _WEIGHT_DIGESTS[k]


def sincos_positional_embeddings(num_patches: int, embed_dim: int) -> np.ndarray:
    """Fixed sin/cos embeddings evaluated with the SAME TensorFlow float32 ops as the authors' code. NumPy's float32
    exp/sin/cos round differently for large arguments (up to 4e-5 at patch ~540), which the pretrained weights never saw."""
    import tensorflow as tf
    position = tf.range(num_patches, dtype=tf.float32)[:, tf.newaxis]
    div_term = tf.exp(tf.range(0, embed_dim, 2, dtype=tf.float32) * (-tf.math.log(10000.0) / embed_dim))
    return np.asarray(tf.concat([tf.sin(position * div_term), tf.cos(position * div_term)], axis=-1), dtype=np.float32)


@keras.saving.register_keras_serializable(package="pat_mm")
class AddPositionalEmbedding(layers.Layer):
    """Adds the fixed (non-trainable, weightless) sin/cos embeddings used by PAT."""

    def __init__(self, num_patches: int, embed_dim: int, **kw):
        super().__init__(**kw)
        self.num_patches, self.embed_dim = num_patches, embed_dim
        self._pe = sincos_positional_embeddings(num_patches, embed_dim)

    def call(self, x):
        return x + keras.ops.cast(self._pe, x.dtype)

    def get_config(self):
        return {**super().get_config(), "num_patches": self.num_patches, "embed_dim": self.embed_dim}


def transformer_block(embed_dim, num_heads, ff_dim, rate=0.1, name_prefix="encoder", return_attention=False):
    inp = layers.Input(shape=(None, embed_dim), name=f"{name_prefix}_input")
    attn_layer = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim, name=f"{name_prefix}_attention")
    if return_attention:
        attn_out, attn_w = attn_layer(inp, inp, return_attention_scores=True)
    else:
        attn_out, attn_w = attn_layer(inp, inp), None
    attn_out = layers.Dropout(rate, name=f"{name_prefix}_dropout")(attn_out)
    out1 = layers.LayerNormalization(epsilon=1e-6, name=f"{name_prefix}_norm1")(inp + attn_out)
    ff = layers.Dense(ff_dim, activation="relu", name=f"{name_prefix}_ff1")(out1)
    ff = layers.Dense(embed_dim, name=f"{name_prefix}_ff2")(ff)
    ff = layers.Dropout(rate, name=f"{name_prefix}_dropout2")(ff)
    out = layers.LayerNormalization(epsilon=1e-6, name=f"{name_prefix}_norm2")(out1 + ff)
    return models.Model(inputs=inp, outputs=[out, attn_w] if return_attention else out, name=f"{name_prefix}_transformer")


def build_encoder(size: str, input_size: int = 10080, return_attention: bool = False):
    c = PAT_SIZES[size]
    if input_size % c["patch_size"]:
        raise ValueError(f"input_size {input_size} not divisible by patch_size {c['patch_size']} (pad the sequence)")
    n_patches = input_size // c["patch_size"]
    inputs = layers.Input(shape=(input_size,), name="inputs")
    x = layers.Reshape((n_patches, c["patch_size"]), name="reshape")(inputs)
    x = layers.Dense(c["embed_dim"], name="dense")(x)
    x = AddPositionalEmbedding(n_patches, c["embed_dim"], name="pos_embed")(x)
    attn = []
    for i in range(c["num_layers"]):
        blk = transformer_block(c["embed_dim"], c["num_heads"], c["ff_dim"], c["rate"], f"encoder_layer_{i+1}", return_attention)
        if return_attention:
            x, w = blk(x)
            attn.append(w)
        else:
            x = blk(x)
    return models.Model(inputs, [x] + attn if return_attention else x, name="encoder_model")


def load_encoder(size: str, weight_set: str = "21k", input_size: int = 10080, path: Path | None = None,
                 return_attention: bool = False):
    enc = build_encoder(size, input_size, return_attention)
    p = Path(path) if path else weights_path(size, weight_set)
    enc.load_weights(str(p))
    return enc


def build_classifier(size: str, weight_set: str = "21k", input_size: int = 10080, head: str = "mlp", hidden: int = 128,
                     dropout: float = 0.1, pretrained: bool = True, freeze_encoder: bool = False):
    """Encoder -> GlobalAveragePooling -> Dropout -> [Dense(hidden, relu)] -> Dense(1, sigmoid) (the tutorial head)."""
    enc = load_encoder(size, weight_set, input_size) if pretrained else build_encoder(size, input_size)
    enc.trainable = not freeze_encoder
    inputs = layers.Input(shape=(input_size,), name="finetuning_inputs")
    x = enc(inputs)
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    if head == "mlp":
        x = layers.Dense(hidden, activation="relu", name=f"dense_{hidden}")(x)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)
    return models.Model(inputs, out, name="finetuning_model")


def embed(X: np.ndarray, size: str, weight_set: str = "21k", batch_size: int = 32, input_size: int = 10080) -> np.ndarray:
    """Frozen-encoder embeddings: mean over patch tokens of the last layer -> (n, 96)."""
    enc = load_encoder(size, weight_set, input_size)
    inp = layers.Input(shape=(input_size,))
    out = layers.GlobalAveragePooling1D()(enc(inp))
    m = models.Model(inp, out)
    emb = m.predict(X, batch_size=batch_size, verbose=0)
    del m, enc
    keras.backend.clear_session()
    gc.collect()
    return emb.astype(np.float32)


def embed_tokens(X: np.ndarray, size: str, weight_set: str = "21k", batch_size: int = 32, input_size: int = 10080,
                 out: np.ndarray | None = None) -> np.ndarray:
    """Frozen-encoder patch tokens (n, n_patches, 96), inference mode, batch by batch (each sample independent)."""
    enc = load_encoder(size, weight_set, input_size)
    n = len(X)
    n_p = input_size // PAT_SIZES[size]["patch_size"]
    out = np.empty((n, n_p, PAT_SIZES[size]["embed_dim"]), np.float32) if out is None else out
    for i in range(0, n, batch_size):
        out[i:i + batch_size] = np.asarray(enc(X[i:i + batch_size], training=False))
    del enc
    keras.backend.clear_session()
    gc.collect()
    return out


class _EpochTimer(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.times, self._t = [], None

    def on_epoch_begin(self, epoch, logs=None):
        self._t = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.perf_counter() - self._t)


def finetune_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, size: str, ft_cfg: dict, seed: int = 0,
                     weight_set: str = "21k", input_size: int = 10080, pretrained: bool = True) -> tuple[np.ndarray, dict]:
    """End-to-end fine-tune on one training fold (inner stratified validation split for early stopping), predict test.

    Returns (probabilities, info) where info has epochs run, best val AUC and per-epoch seconds.
    """
    from sklearn.model_selection import train_test_split
    set_seed(seed)
    y_tr = np.asarray(y_tr).astype(np.float32)
    tr_i, va_i = train_test_split(np.arange(len(y_tr)), test_size=ft_cfg["val_fraction"], stratify=y_tr, random_state=seed)
    bs = ft_cfg["batch_size"][size] if isinstance(ft_cfg["batch_size"], dict) else ft_cfg["batch_size"]
    model = build_classifier(size, weight_set, input_size, head=ft_cfg["head"], pretrained=pretrained)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=ft_cfg["lr"]), loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc")])
    cw = None
    if ft_cfg.get("class_weight") == "balanced":
        n1 = float(y_tr[tr_i].sum()); n0 = len(tr_i) - n1
        cw = {0: len(tr_i) / (2 * n0), 1: len(tr_i) / (2 * n1)}
    timer = _EpochTimer()
    es = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=ft_cfg["early_stop_patience"],
                                       restore_best_weights=True)
    hist = model.fit(X_tr[tr_i], y_tr[tr_i], validation_data=(X_tr[va_i], y_tr[va_i]), epochs=ft_cfg["max_epochs"],
                     batch_size=bs, shuffle=True, class_weight=cw, callbacks=[es, timer], verbose=0)
    p = model.predict(X_te, batch_size=max(bs, 16), verbose=0).ravel()
    val_auc = hist.history.get("val_auc", [float("nan")])
    info = {"epochs_run": len(val_auc), "best_val_auc": float(np.nanmax(val_auc)), "epoch_seconds": [round(t, 2) for t in timer.times],
            "n_params": int(model.count_params()), "history_val_auc": [round(float(v), 4) for v in val_auc]}
    del model
    keras.backend.clear_session()
    gc.collect()
    return p, info


# ====================================================================== staged L5 (WP5)
def _bce_logits(y, z):
    z = np.asarray(z, float)
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def _auc(y, z):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, z)) if 0 < np.sum(y) < len(y) else float("nan")


def lr_factor(t: float, warmup_epochs: float, max_epochs: int, final_fraction: float) -> float:
    """Learning-rate multiplier at continuous epoch time t: linear warmup, then linear decay to `final_fraction`
    at `max_epochs`. Defined in epoch units so a refit on more data follows the same per-epoch schedule."""
    if warmup_epochs > 0 and t < warmup_epochs:
        return max(t / warmup_epochs, 1e-3)
    span = max(max_epochs - warmup_epochs, 1e-9)
    frac = min(max((t - warmup_epochs) / span, 0.0), 1.0)
    return 1.0 - (1.0 - final_fraction) * frac


class StagedClassifier:
    """PAT encoder -> GlobalAveragePooling -> Dropout -> Dense(1) LOGIT, trained in two stages.

    head stage: encoder frozen; pooled embeddings computed once in inference mode; only Dropout+Dense trained
                (bias initialised at the training logit prevalence). Encoder weights cannot change.
    ft stage:   encoder (dropout active) + head trained with separate AdamW optimizers (encoder lr, head lr),
                global gradient-norm clipping, warmup + linear decay. Proper (unweighted) log loss."""

    def __init__(self, size: str, cfg: dict, weight_set: str = "21k", input_size: int = 10080, seed: int = 0,
                 pretrained: bool = True):
        import tensorflow as tf  # noqa: F401  (backend)
        self.size, self.cfg, self.seed = size, cfg, seed
        self.bs = cfg["batch_size"][size] if isinstance(cfg["batch_size"], dict) else int(cfg["batch_size"])
        self.encoder = load_encoder(size, weight_set, input_size) if pretrained else build_encoder(size, input_size)
        inp = layers.Input(shape=(input_size,), name="minutes")
        pooled = layers.GlobalAveragePooling1D(name="gap")(self.encoder(inp))
        self.drop = layers.Dropout(cfg["head_stage"].get("dropout", 0.1), name="head_dropout")
        self.dense = layers.Dense(1, name="head_logit")
        self.model = models.Model(inp, self.dense(self.drop(pooled)), name="pat_staged")
        self.pool_model = models.Model(inp, pooled, name="pat_pool")
        e_in = layers.Input(shape=(PAT_SIZES[size]["embed_dim"],), name="pooled")
        self.head_model = models.Model(e_in, self.dense(self.drop(e_in)), name="pat_head")
        self.encoder_vars = list(self.encoder.trainable_variables)
        self.head_vars = list(self.dense.trainable_variables)

    # ---- helpers
    def pooled(self, X):
        return np.concatenate([np.asarray(self.pool_model(X[i:i + 64], training=False)) for i in range(0, len(X), 64)])

    def logits(self, X):
        return np.concatenate([np.asarray(self.model(X[i:i + 64], training=False)).ravel() for i in range(0, len(X), 64)])

    def encoder_weights(self):
        return [w.copy() for w in self.encoder.get_weights()]

    def param_counts(self) -> dict:
        n_enc = int(sum(np.prod(v.shape) for v in self.encoder_vars))
        n_head = int(sum(np.prod(v.shape) for v in self.head_vars))
        return {"encoder": n_enc, "head": n_head, "head_stage_trainable": n_head, "ft_stage_trainable": n_enc + n_head}

    def _init_bias(self, y):
        p = float(np.clip(np.mean(y), 1e-4, 1 - 1e-4))
        k, b = self.dense.get_weights()
        self.dense.set_weights([k, np.full_like(b, np.log(p / (1 - p)))])

    # ---- stages
    def train_head(self, E_fit, y_fit, E_val=None, y_val=None, epochs=None, log=None) -> dict:
        import tensorflow as tf
        hc = self.cfg["head_stage"]
        self._init_bias(y_fit)
        opt = keras.optimizers.AdamW(learning_rate=hc["lr"], weight_decay=hc.get("weight_decay", 1e-4))
        rng = np.random.default_rng(self.seed)
        yf = y_fit.astype("float32")
        max_ep = int(epochs if epochs is not None else hc["max_epochs"])
        hist, best, best_w, bad = [], (np.inf, -1), None, 0

        @tf.function(reduce_retracing=True, autograph=False)
        def step(eb, yb):
            with tf.GradientTape() as tape:
                z = tf.squeeze(self.head_model(eb, training=True), -1)
                loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=z))
            g = tape.gradient(loss, self.head_vars)
            opt.apply_gradients(zip(g, self.head_vars))
            return loss, tf.linalg.global_norm(g)

        for ep in range(max_ep):
            t0 = time.perf_counter()
            order = rng.permutation(len(yf))
            losses, gn = [], []
            for i in range(0, len(order), self.bs):
                b = order[i:i + self.bs]
                l, g = step(tf.constant(E_fit[b]), tf.constant(yf[b]))
                losses.append(float(l)); gn.append(float(g))
            rec = {"stage": "head", "epoch": ep + 1, "train_loss": float(np.mean(losses)), "grad_norm_mean": float(np.mean(gn)),
                   "grad_norm_max": float(np.max(gn)), "seconds": round(time.perf_counter() - t0, 3)}
            if E_val is not None:
                zv = np.asarray(self.head_model(E_val, training=False)).ravel()
                rec.update(val_loss=_bce_logits(y_val, zv), val_auc=_auc(y_val, zv), val_pred_sd=float(np.std(zv)))
                if rec["val_loss"] < best[0] - 1e-6:
                    best, best_w, bad = (rec["val_loss"], ep + 1), [w.copy() for w in self.dense.get_weights()], 0
                else:
                    bad += 1
            hist.append(rec)
            if E_val is not None and bad >= hc["patience"]:
                break
        if best_w is not None:
            self.dense.set_weights(best_w)
        return {"history": hist, "best_epoch": best[1] if E_val is not None else max_ep,
                "best_val_loss": best[0] if E_val is not None else None}

    def train_ft(self, X_fit, y_fit, X_val=None, y_val=None, enc_lr=1e-5, epochs=None, log=None) -> dict:
        import tensorflow as tf
        fc = self.cfg["ft_stage"]
        wd = fc.get("weight_decay", 1e-4)
        opt_e = keras.optimizers.AdamW(learning_rate=enc_lr, weight_decay=wd)
        opt_h = keras.optimizers.AdamW(learning_rate=fc["head_lr"], weight_decay=wd)
        ne, max_ep = len(self.encoder_vars), int(fc["max_epochs"])
        run_ep = int(epochs if epochs is not None else max_ep)
        all_vars = self.encoder_vars + self.head_vars
        clip = float(fc.get("clipnorm", 1.0))
        rng = np.random.default_rng(self.seed + 7)
        yf = y_fit.astype("float32")

        @tf.function(reduce_retracing=True, autograph=False)
        def step(xb, yb):
            with tf.GradientTape() as tape:
                z = tf.squeeze(self.model(xb, training=True), -1)
                loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=z))
            g = tape.gradient(loss, all_vars)
            gc_, gnorm = tf.clip_by_global_norm(g, clip)
            opt_e.apply_gradients(zip(gc_[:ne], self.encoder_vars))
            opt_h.apply_gradients(zip(gc_[ne:], self.head_vars))
            return loss, gnorm

        hist, best, best_w, bad = [], (np.inf, 0), None, 0
        steps = max(1, int(np.ceil(len(yf) / self.bs)))
        for ep in range(run_ep):
            t0 = time.perf_counter()
            order = rng.permutation(len(yf))
            losses, gn = [], []
            for k, i in enumerate(range(0, len(order), self.bs)):
                f = lr_factor(ep + k / steps, fc.get("warmup_epochs", 1), max_ep, fc.get("decay_final_fraction", 0.1))
                opt_e.learning_rate.assign(enc_lr * f)
                opt_h.learning_rate.assign(fc["head_lr"] * f)
                b = order[i:i + self.bs]
                l, g = step(tf.constant(X_fit[b]), tf.constant(yf[b]))
                losses.append(float(l)); gn.append(float(g))
            if not np.isfinite(losses).all() or not np.isfinite(gn).all():
                raise FloatingPointError("non-finite loss/gradient in fine-tuning")
            rec = {"stage": "ft", "epoch": ep + 1, "enc_lr": enc_lr, "train_loss": float(np.mean(losses)),
                   "grad_norm_mean": float(np.mean(gn)), "grad_norm_max": float(np.max(gn)),
                   "lr_factor_end": f, "seconds": round(time.perf_counter() - t0, 3)}
            if X_val is not None:
                zv = self.logits(X_val)
                rec.update(val_loss=_bce_logits(y_val, zv), val_auc=_auc(y_val, zv), val_pred_sd=float(np.std(zv)))
                if rec["val_loss"] < best[0] - 1e-6:
                    best, best_w, bad = (rec["val_loss"], ep + 1), self.model.get_weights(), 0
                else:
                    bad += 1
            hist.append(rec)
            if X_val is not None and ep + 1 >= fc["min_epochs"] and bad >= fc["patience"]:
                break
        if best_w is not None:
            self.model.set_weights(best_w)
        return {"history": hist, "best_epoch": best[1] if X_val is not None else run_ep,
                "best_val_loss": best[0] if X_val is not None else None}


def select_l5_schedule(X_fit, y_fit, X_val, y_val, size, ft_cfg, seed, weight_set="21k", input_size=10080,
                       pretrained=True) -> dict:
    """Inner-only selection among {head_only, ft@lr for lr in encoder_lrs}; returns schedule + diagnostics."""
    set_seed(seed)
    clf = StagedClassifier(size, ft_cfg, weight_set, input_size, seed, pretrained)
    enc0 = clf.encoder_weights()
    t0 = time.perf_counter()
    E_fit, E_val = clf.pooled(X_fit), clf.pooled(X_val)
    head = clf.train_head(E_fit, y_fit, E_val, y_val)
    enc_changed_head = max(float(np.max(np.abs(a - b))) for a, b in zip(enc0, clf.encoder_weights()))
    after_head = clf.model.get_weights()
    z_head = clf.logits(X_val)
    cands = [{"strategy": "head_only", "enc_lr": None, "val_loss": _bce_logits(y_val, z_head), "val_auc": _auc(y_val, z_head),
              "head_epochs": head["best_epoch"], "ft_epochs": 0, "val_logits": z_head}]
    hists = {"head": head["history"]}
    for lr in ft_cfg["ft_stage"]["encoder_lrs"]:
        clf.model.set_weights(after_head)
        ft = clf.train_ft(X_fit, y_fit, X_val, y_val, enc_lr=float(lr))
        z = clf.logits(X_val)
        enc_delta = max(float(np.max(np.abs(a - b))) for a, b in zip(enc0, clf.encoder_weights()))
        cands.append({"strategy": f"ft_{lr:g}", "enc_lr": float(lr), "val_loss": _bce_logits(y_val, z), "val_auc": _auc(y_val, z),
                      "head_epochs": head["best_epoch"], "ft_epochs": ft["best_epoch"], "val_logits": z,
                      "encoder_max_abs_change": enc_delta})
        hists[f"ft_{lr:g}"] = ft["history"]
    metric = ft_cfg.get("selection_metric", "val_log_loss")
    key = (lambda c: c["val_loss"]) if metric == "val_log_loss" else (lambda c: -np.nan_to_num(c["val_auc"], nan=-1))
    best = min(cands, key=key)
    alt = max(cands, key=lambda c: np.nan_to_num(c["val_auc"], nan=-1))
    out = {"selected": {k: v for k, v in best.items() if k != "val_logits"}, "val_logits": best["val_logits"],
           "candidates": [{k: v for k, v in c.items() if k != "val_logits"} for c in cands],
           "auc_selection_sensitivity": alt["strategy"], "histories": hists, "param_counts": clf.param_counts(),
           "encoder_change_during_head_stage": enc_changed_head, "selection_seconds": round(time.perf_counter() - t0, 1),
           "n_fit": int(len(y_fit)), "n_val": int(len(y_val)), "val_events": int(np.sum(y_val)),
           "fit_events": int(np.sum(y_fit)), "unstable_selection": bool(np.sum(y_val) < 20)}
    del clf
    keras.backend.clear_session(); gc.collect()
    return out


def refit_l5(X_tr, y_tr, X_te, selected: dict, size, ft_cfg, seed, weight_set="21k", input_size=10080,
             pretrained=True) -> tuple[np.ndarray, dict]:
    """Fresh pretrained weights, outer-train data, the inner-selected schedule (fixed epochs, no test access)."""
    set_seed(seed)
    clf = StagedClassifier(size, ft_cfg, weight_set, input_size, seed, pretrained)
    t0 = time.perf_counter()
    head = clf.train_head(clf.pooled(X_tr), y_tr, epochs=max(int(selected["head_epochs"]), 1))
    ft = None
    if selected["strategy"] != "head_only":
        ft = clf.train_ft(X_tr, y_tr, enc_lr=selected["enc_lr"], epochs=max(int(selected["ft_epochs"]), 1))
    t1 = time.perf_counter()
    z = clf.logits(X_te)
    info = {"refit_head_history": head["history"], "refit_ft_history": None if ft is None else ft["history"],
            "refit_seconds": round(t1 - t0, 1), "infer_seconds_per_sample": round((time.perf_counter() - t1) / max(len(X_te), 1), 5),
            "test_logit_sd": float(np.std(z))}
    del clf
    keras.backend.clear_session(); gc.collect()
    return 1 / (1 + np.exp(-z)), info


def fit_predict_l5(arm, task, ctx, tr, te, seed, scope):
    """Outer fit of the staged L5 arm. The outer-training fold is split BEFORE any scaler is fitted; the inner
    scaler sees only inner-training rows; schedule selection uses only inner validation; a fresh outer-training
    scaler and fresh pretrained weights are used for the refit; the test fold is predicted once."""
    from sklearn.model_selection import train_test_split
    from ..arms import make_scope
    from .tabular import apply_calibrator, fit_sigmoid_calibrator
    pc = ctx.cfg["pat"]
    ft_cfg = pc["finetune"]
    y = task.y
    rows_g = task.rows
    itr, iva = train_test_split(np.arange(len(tr)), test_size=ft_cfg["val_fraction"], stratify=y[tr], random_state=seed)
    a, b = tr[itr], tr[iva]
    sc_in = make_scope(task, a, repeat=scope.repeat, fold=scope.outer_fold, stage="inner_fit", parent=scope.digest,
                       exclude_task_rows=np.concatenate([b, te]))
    X_fit, X_val = ctx.scaled_for(sc_in, rows_g[a]), ctx.scaled_for(sc_in, rows_g[b])
    sel = select_l5_schedule(X_fit, y[a], X_val, y[b], arm.pat_size, ft_cfg, seed, pc["weight_set"], pc["input_size"])
    del X_fit, X_val
    X_tr, X_te = ctx.scaled_for(scope, rows_g[tr]), ctx.scaled_for(scope, rows_g[te])
    p_raw, rinfo = refit_l5(X_tr, y[tr], X_te, sel["selected"], arm.pat_size, ft_cfg, seed, pc["weight_set"], pc["input_size"])
    cal = fit_sigmoid_calibrator(1 / (1 + np.exp(-sel["val_logits"])), y[b])
    p_cal = apply_calibrator(p_raw, cal)
    info = {"p_raw": p_raw, "scope": scope.meta(), "inner_scope": sc_in.meta(), "calibrator": cal,
            "calibration_source": "inner validation predictions of the selected schedule (refit-vs-inner shift noted)",
            "inner_val_ids_digest": pv_ids(task.seqn[b]), **{k: v for k, v in sel.items() if k != "val_logits"}, **rinfo,
            "scaler_outer": ctx.preprocessor(scope).meta(), "scaler_inner": ctx.preprocessor(sc_in).meta()}
    return p_cal, info


def pv_ids(ids):
    from ..provenance import ids_digest
    return ids_digest(ids)

"""L7: parameter-efficient multimodal token encoder (Keras/TF), WP6.

Tokens
  PAT      frozen PAT-S patch tokens (560 x 96 for a full week; pretrained positional encoding preserved), computed per
           sample in inference mode under the fit scope's scaler -> Dense(d) + modality + type embedding.
  numeric  one token per variable: a_j * x_std + b_j + block + type embedding; x_std uses the median / IQR-scale of
           the FIT rows only.
  category one token per variable: variable-specific embedding lookup (id 0 = unknown/unseen category, reserved)
           + variable identity + block + type embedding; vocabularies come from the fit rows only.
  null     one learned, always-available token: an all-missing sample never produces an all-masked softmax.
  wear / design: optional ablation tokens (wear-summary vector; design-eligibility indicators).
Absent values are zero-filled with `where` (NaN-safe) and removed from attention by key masks, so perturbing a masked
value has exactly zero effect on outputs and gradients. LayerNorm is per token. Block (modality) dropout removes whole
blocks per sample with probability p during training only (independent of the outcome), using the same key mask.

Fusion: 16 learned latents; n_fusion_layers x [latent->token cross-attention (4 heads, key_dim 16), latent
self-attention, FFN 128], pre-LN residual blocks; mean-pooled latents -> LayerNorm -> Dense(1) logit.
This attention width is unrelated to the pretrained PAT encoder, whose key_dim=96 per head is left untouched.

Protocol (`fit_predict_multimodal`): the outer-training fold is split (stratified) into fit / validation BEFORE any
scaler, tokenizer or vocabulary is fitted; PAT scaler + tokens and the tabular tokenizer are fitted on the fit rows;
optional masked pretraining uses only fit rows; early stopping uses validation log loss; the test fold is predicted
once by the selected weights. A sigmoid calibrator is fitted on the validation predictions. (No refit on the full
outer-training fold; this halves cost and is recorded in the info as `protocol`, with the actual fit/validation sizes.)

Checkpoints (`save_l7` / `load_l7`, format l7-ckpt-v2): fusion weights after ALL training stages, the trained LoRA
adapter (pat_mode=lora), the fit-scope PAT scaler, token schema, config, calibrator, base-weight SHA256 and per-file
checksums. Checkpoints written before v2 contain the fusion network only; legacy LoRA checkpoints therefore cannot
reproduce the trained LoRA predictor and are refused by `load_l7` (IncompleteCheckpointError).
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .. import provenance as pv

TYPE_IDS = {"null": 0, "pat": 1, "numeric": 2, "categorical": 3, "wear": 4, "design": 5}


@dataclass
class MultimodalConfig:
    d_model: int = 64
    n_latents: int = 16
    n_fusion_layers: int = 2
    n_heads: int = 4
    key_dim: int = 16
    ff_dim: int = 128
    dropout: float = 0.1
    block_dropout: float = 0.15
    pat_mode: str = "frozen"          # frozen | lora
    lora_rank: int = 4
    wear_token: bool = False
    design_token: bool = False

    @classmethod
    def from_cfg(cls, mm: dict, options: dict | None = None) -> "MultimodalConfig":
        o = {**mm, **(options or {})}
        keys = cls.__dataclass_fields__
        c = cls(**{k: o[k] for k in keys if k in o})
        if "lora" in mm:
            c.lora_rank = int(mm["lora"].get("rank", c.lora_rank))
        return c


# ------------------------------------------------------------------ tabular tokenizer (fit on training rows only)
@dataclass
class TokenSchema:
    numeric: list[str]
    categorical: list[str]
    blocks: list[str]                                  # modality/block names; index 0 = "act"
    num_block: list[int]
    cat_block: list[int]
    median: list[float] = field(default_factory=list)
    scale: list[float] = field(default_factory=list)
    vocab: dict = field(default_factory=dict)          # var -> sorted list of category codes (id = position + 1)
    cat_offsets: list[int] = field(default_factory=list)
    n_cat_total: int = 1
    fit_ids_digest: str = ""
    n_patches: int = 0
    pat_dim: int = 96
    n_design: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "TokenSchema":
        return cls(**json.loads(s))


def fit_token_schema(tab: np.ndarray, columns: list[str], kinds: dict, col_block: dict, fit_rows: np.ndarray,
                     fit_ids, n_patches: int, pat_dim: int = 96, n_design: int = 0) -> TokenSchema:
    """Per-variable numeric median/IQR scale and categorical vocabularies from `fit_rows` only."""
    blocks = ["act"] + sorted({col_block[c] for c in columns})
    bidx = {b: i for i, b in enumerate(blocks)}
    num = [c for c in columns if kinds.get(c, "numeric") != "categorical"]
    cat = [c for c in columns if kinds.get(c) == "categorical"]
    ci = {c: i for i, c in enumerate(columns)}
    med, scl = [], []
    for c in num:
        v = tab[fit_rows, ci[c]]
        v = v[np.isfinite(v)]
        if len(v) == 0:
            med.append(0.0); scl.append(1.0); continue
        m = float(np.median(v))
        q = float(np.subtract(*np.percentile(v, [75, 25]))) / 1.349
        s = q if q > 1e-9 else float(np.std(v))
        med.append(m); scl.append(s if s > 1e-9 else 1.0)
    vocab, offsets, off = {}, [], 1                    # global id 0 reserved (padding / unknown fallback)
    for c in cat:
        v = tab[fit_rows, ci[c]]
        codes = sorted({float(x) for x in v[np.isfinite(v)]})
        vocab[c] = codes
        offsets.append(off)
        off += len(codes) + 1                          # +1: this variable's own unknown/unseen entry
    return TokenSchema(num, cat, blocks, [bidx[col_block[c]] for c in num], [bidx[col_block[c]] for c in cat],
                       med, scl, vocab, offsets, off, pv.ids_digest(fit_ids), n_patches, pat_dim, n_design)


def tokenize_tabular(schema: TokenSchema, tab: np.ndarray, columns: list[str]) -> dict:
    """Per-sample transform (no cross-sample statistics). Unseen categories map to the variable's unknown id."""
    ci = {c: i for i, c in enumerate(columns)}
    n = len(tab)
    num = np.zeros((n, len(schema.numeric)), np.float32)
    num_m = np.zeros_like(num)
    for j, c in enumerate(schema.numeric):
        v = tab[:, ci[c]]
        ok = np.isfinite(v)
        num[ok, j] = np.clip((v[ok] - schema.median[j]) / schema.scale[j], -10, 10)
        num_m[ok, j] = 1
    cat = np.zeros((n, len(schema.categorical)), np.int32)
    cat_m = np.zeros((n, len(schema.categorical)), np.float32)
    for j, c in enumerate(schema.categorical):
        v = tab[:, ci[c]]
        ok = np.isfinite(v)
        lut = {code: k + 1 for k, code in enumerate(schema.vocab[c])}
        ids = np.array([lut.get(float(x), 0) if o else 0 for x, o in zip(v, ok)], np.int32)
        cat[:, j] = schema.cat_offsets[j] + ids        # unknown -> offset + 0 (the variable's own unknown entry)
        cat_m[ok, j] = 1
    return {"num": num, "num_mask": num_m, "cat": cat, "cat_mask": cat_m}


# ------------------------------------------------------------------ Keras model
def _layers():
    import keras
    import tensorflow as tf
    return keras, tf


def build_fusion_model(schema: TokenSchema, cfg: MultimodalConfig, seed: int = 0):
    """Token-level fusion network. Inputs: dict(pat, pat_mask, num, num_mask, cat, cat_mask[, wear][, design])."""
    keras, tf = _layers()
    from keras import layers

    d, P = cfg.d_model, schema.n_patches
    n_blocks = len(schema.blocks)

    class FusionModel(keras.Model):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.pat_proj = layers.Dense(d, name="pat_proj")
            self.num_a = self.add_weight(name="num_a", shape=(max(len(schema.numeric), 1), d), initializer="glorot_uniform")
            self.num_b = self.add_weight(name="num_b", shape=(max(len(schema.numeric), 1), d), initializer="random_normal")
            self.cat_emb = layers.Embedding(max(schema.n_cat_total, 2), d, name="cat_emb")
            self.cat_var = self.add_weight(name="cat_var", shape=(max(len(schema.categorical), 1), d), initializer="random_normal")
            self.block_emb = layers.Embedding(n_blocks + 2, d, name="block_emb")
            self.type_emb = layers.Embedding(len(TYPE_IDS), d, name="type_emb")
            self.null_tok = self.add_weight(name="null_token", shape=(1, d), initializer="random_normal")
            self.latents = self.add_weight(name="latents", shape=(cfg.n_latents, d), initializer="random_normal")
            self.wear_proj = layers.Dense(d, name="wear_proj") if cfg.wear_token else None
            self.design_proj = layers.Dense(d, name="design_proj") if cfg.design_token else None
            self.tok_norm = layers.LayerNormalization(epsilon=1e-6, name="tok_norm")
            self.blocks_ = []
            for i in range(cfg.n_fusion_layers):
                self.blocks_.append({
                    "ln_q": layers.LayerNormalization(epsilon=1e-6, name=f"l{i}_ln_q"),
                    "cross": layers.MultiHeadAttention(cfg.n_heads, cfg.key_dim, dropout=cfg.dropout, name=f"l{i}_cross"),
                    "ln_s": layers.LayerNormalization(epsilon=1e-6, name=f"l{i}_ln_s"),
                    "self": layers.MultiHeadAttention(cfg.n_heads, cfg.key_dim, dropout=cfg.dropout, name=f"l{i}_self"),
                    "ln_f": layers.LayerNormalization(epsilon=1e-6, name=f"l{i}_ln_f"),
                    "ff1": layers.Dense(cfg.ff_dim, activation="gelu", name=f"l{i}_ff1"),
                    "ff2": layers.Dense(d, name=f"l{i}_ff2"),
                    "drop": layers.Dropout(cfg.dropout, name=f"l{i}_drop")})
            self.out_norm = layers.LayerNormalization(epsilon=1e-6, name="out_norm")
            self.head = layers.Dense(1, name="logit")
            self.seed_gen = keras.random.SeedGenerator(seed)
            self.num_block = tf.constant(schema.num_block or [0], tf.int32)
            self.cat_block = tf.constant(schema.cat_block or [0], tf.int32)
            self.cat_varidx = tf.constant(list(range(len(schema.categorical))) or [0], tf.int32)

        # -- token construction (shared with the pretraining decoder)
        def tokens(self, inp, training=False, drop_blocks=None):
            B = tf.shape(inp["num"])[0]
            toks, masks, kinds = [], [], []
            null = tf.tile(self.null_tok[None], [B, 1, 1]) + self.type_emb(tf.constant([TYPE_IDS["null"]]))[None]
            toks.append(null); masks.append(tf.ones([B, 1]))
            keep = self._block_keep(B, training) if drop_blocks is None else drop_blocks
            if P:
                pt = self.pat_proj(inp["pat"]) + self.block_emb(tf.constant([0]))[None] + self.type_emb(tf.constant([TYPE_IDS["pat"]]))[None]
                pm = tf.tile(inp["pat_mask"][:, None], [1, P]) * keep[:, 0:1]
                toks.append(tf.where(pm[..., None] > 0, pt, 0.0)); masks.append(pm)
            if schema.numeric:
                x = tf.where(inp["num_mask"] > 0, inp["num"], 0.0)
                nt = x[..., None] * self.num_a[None] + self.num_b[None] + self.block_emb(self.num_block)[None] + \
                    self.type_emb(tf.constant([TYPE_IDS["numeric"]]))[None]
                nm = inp["num_mask"] * tf.gather(keep, self.num_block, axis=1)
                toks.append(tf.where(nm[..., None] > 0, nt, 0.0)); masks.append(nm)
            if schema.categorical:
                ids = tf.where(inp["cat_mask"] > 0, inp["cat"], 0)
                ct = self.cat_emb(ids) + self.cat_var[None] + self.block_emb(self.cat_block)[None] + \
                    self.type_emb(tf.constant([TYPE_IDS["categorical"]]))[None]
                cm = inp["cat_mask"] * tf.gather(keep, self.cat_block, axis=1)
                toks.append(tf.where(cm[..., None] > 0, ct, 0.0)); masks.append(cm)
            if self.wear_proj is not None:
                toks.append((self.wear_proj(inp["wear"]) + self.type_emb(tf.constant([TYPE_IDS["wear"]])))[:, None])
                masks.append(keep[:, 0:1])
            if self.design_proj is not None:
                toks.append((self.design_proj(inp["design"]) + self.type_emb(tf.constant([TYPE_IDS["design"]])))[:, None])
                masks.append(tf.ones([B, 1]))
            T = tf.concat(toks, axis=1)
            M = tf.concat(masks, axis=1)
            return self.tok_norm(T), M

        def _block_keep(self, B, training):
            if not training or cfg.block_dropout <= 0:
                return tf.ones([B, n_blocks])
            u = keras.random.uniform((B, n_blocks), seed=self.seed_gen)
            return tf.cast(u >= cfg.block_dropout, tf.float32)

        def encode(self, T, M, training=False):
            B = tf.shape(T)[0]
            lat = tf.tile(self.latents[None], [B, 1, 1])
            amask = tf.tile(M[:, None, :] > 0, [1, cfg.n_latents, 1])
            for blk in self.blocks_:
                q = blk["ln_q"](lat)
                lat = lat + blk["drop"](blk["cross"](q, T, T, attention_mask=amask, training=training), training=training)
                s = blk["ln_s"](lat)
                lat = lat + blk["drop"](blk["self"](s, s, training=training), training=training)
                f = blk["ln_f"](lat)
                lat = lat + blk["drop"](blk["ff2"](blk["ff1"](f)), training=training)
            return lat

        def call(self, inp, training=False):
            T, M = self.tokens(inp, training=training)
            lat = self.encode(T, M, training=training)
            return self.head(self.out_norm(tf.reduce_mean(lat, axis=1)))

    model = FusionModel(name="l7_fusion")
    return model


def example_inputs(schema: TokenSchema, n: int = 2, cfg: MultimodalConfig | None = None) -> dict:
    inp = {"pat": np.zeros((n, schema.n_patches, schema.pat_dim), np.float32), "pat_mask": np.ones(n, np.float32),
           "num": np.zeros((n, max(len(schema.numeric), 1)), np.float32)[:, :len(schema.numeric)],
           "num_mask": np.zeros((n, len(schema.numeric)), np.float32),
           "cat": np.zeros((n, len(schema.categorical)), np.int32), "cat_mask": np.zeros((n, len(schema.categorical)), np.float32)}
    if cfg is not None and cfg.wear_token:
        inp["wear"] = np.zeros((n, 5), np.float32)
    if cfg is not None and cfg.design_token:
        inp["design"] = np.zeros((n, max(schema.n_design, 1)), np.float32)
    return inp


def count_trainable(model) -> int:
    return int(sum(np.prod(v.shape) for v in model.trainable_variables))


# ------------------------------------------------------------------ masked pretraining helpers (training rows only)
def expand_patch_mask(patch_mask: np.ndarray, patch_size: int) -> np.ndarray:
    """(B, P) patch mask -> (B, P*patch_size) minute mask: each selected patch selects ALL its minutes in its own row
    (the batch offset is implicit in the row). This is the correct counterpart of the tutorial's flat-index bug."""
    return np.repeat(np.asarray(patch_mask, bool), patch_size, axis=1)


def masked_token_gather(values, mask):
    """Gather (batch, token) entries where mask is True with explicit (b, t) indices -> (K, ...) and the indices."""
    _, tf = _layers()
    idx = tf.where(mask > 0)
    return tf.gather_nd(values, idx), idx


def _pretrain(model, data: dict, schema: TokenSchema, cfg: MultimodalConfig, pcfg: dict, seed: int, log=None) -> dict:
    """Short denoising pretraining on FIT rows only. Masks ~15% observed tabular tokens and ~15% available PAT tokens
    (hidden from the encoder, reconstructed through a small latent->token decoder). Loss = mean over modality blocks
    of (sum of block target losses / number of masked targets in the block). Decoder discarded afterwards."""
    keras, tf = _layers()
    from keras import layers
    d = cfg.d_model
    rng = np.random.default_rng(seed)
    dec_q = layers.Dense(d, name="dec_query")
    dec_att = layers.MultiHeadAttention(cfg.n_heads, cfg.key_dim, name="dec_cross")
    out_num = layers.Dense(1, name="dec_num")
    out_cat = layers.Dense(max(schema.n_cat_total, 2), name="dec_cat")
    out_pat = layers.Dense(schema.pat_dim, name="dec_pat")
    pat = data["pat"]
    pmu = np.asarray(pat[:min(len(pat), 512)]).reshape(-1, schema.pat_dim).mean(0)
    psd = np.asarray(pat[:min(len(pat), 512)]).reshape(-1, schema.pat_dim).std(0) + 1e-6
    opt = keras.optimizers.AdamW(learning_rate=pcfg.get("lr", 3e-4), weight_decay=1e-4)
    frac = float(pcfg.get("mask_frac", 0.15))
    n = len(data["num"])
    bs = 8
    hist = []
    var_list = None
    num_block = np.asarray(schema.num_block or [0]); cat_block = np.asarray(schema.cat_block or [0])
    cat_lo = np.asarray(schema.cat_offsets or [0]); cat_hi = cat_lo + np.asarray([len(schema.vocab[c]) + 1 for c in schema.categorical] or [1])
    from .pat_keras import sincos_positional_embeddings
    pos_q = sincos_positional_embeddings(max(schema.n_patches, 1), d)[None]
    for ep in range(int(pcfg.get("epochs", 5))):
        losses = []
        for b in _batches(n, bs, rng):
            batch = {k: np.asarray(v[b]) for k, v in data.items()}
            Bn = len(b)
            m_num = (rng.random(batch["num_mask"].shape) < frac) & (batch["num_mask"] > 0)
            m_cat = (rng.random(batch["cat_mask"].shape) < frac) & (batch["cat_mask"] > 0)
            m_pat = (rng.random((Bn, schema.n_patches)) < frac) & (batch["pat_mask"][:, None] > 0)
            enc_in = dict(batch)
            enc_in["num_mask"] = (batch["num_mask"] * ~m_num).astype(np.float32)
            enc_in["cat_mask"] = (batch["cat_mask"] * ~m_cat).astype(np.float32)
            with tf.GradientTape() as tape:
                T, M = model.tokens(enc_in, training=True, drop_blocks=tf.ones([Bn, len(schema.blocks)]))
                pat_keep = tf.concat([tf.ones([Bn, 1]), tf.cast(~m_pat, tf.float32),
                                      tf.ones([Bn, tf.shape(M)[1] - 1 - schema.n_patches])], axis=1) if schema.n_patches else 1.0
                lat = model.encode(T, M * pat_keep, training=True)
                acc = {}                       # block -> [summed target loss, number of masked targets]

                def add(blk, total, count):
                    cur = acc.setdefault(int(blk), [0.0, 0])
                    cur[0] = cur[0] + total
                    cur[1] += int(count)

                if m_num.any():
                    q = model.num_b[None] + model.block_emb(model.num_block)[None]
                    q = tf.tile(q, [Bn, 1, 1])
                    h = dec_att(dec_q(q), lat)
                    pred = tf.squeeze(out_num(h), -1)
                    err = (pred - batch["num"]) ** 2 * m_num
                    for blk in np.unique(num_block[m_num.any(axis=0)]):
                        sel = (num_block == blk)[None] & m_num
                        add(blk, tf.reduce_sum(tf.where(sel, err, 0.0)), sel.sum())
                if m_cat.any():
                    q = tf.tile(model.cat_var[None] + model.block_emb(model.cat_block)[None], [Bn, 1, 1])
                    logits = out_cat(dec_att(dec_q(q), lat))
                    rng_mask = (np.arange(max(schema.n_cat_total, 2))[None] >= cat_lo[:, None]) & \
                               (np.arange(max(schema.n_cat_total, 2))[None] < cat_hi[:, None])
                    logits = tf.where(rng_mask[None], logits, -1e9)
                    ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=batch["cat"], logits=logits)
                    for blk in np.unique(cat_block[m_cat.any(axis=0)]):
                        sel = (cat_block == blk)[None] & m_cat
                        add(blk, tf.reduce_sum(tf.where(sel, ce, 0.0)), sel.sum())
                if schema.n_patches and m_pat.any():
                    q = dec_q(tf.tile(pos_q, [Bn, 1, 1]) + model.block_emb(tf.constant([0]))[None])
                    pred = out_pat(dec_att(q, lat))
                    target = tf.stop_gradient((batch["pat"] - pmu) / psd)      # normalized frozen PAT tokens
                    vals, _ = masked_token_gather(tf.reduce_mean((pred - target) ** 2, -1), m_pat.astype(np.float32))
                    add(0, tf.reduce_sum(vals), m_pat.sum())
                block_losses = [tot / cnt for tot, cnt in acc.values() if cnt > 0]
                loss = tf.add_n(block_losses) / len(block_losses) if block_losses else tf.constant(0.0)
            if var_list is None:
                var_list = model.trainable_variables + dec_q.trainable_variables + dec_att.trainable_variables + \
                    out_num.trainable_variables + out_cat.trainable_variables + out_pat.trainable_variables
            g = tape.gradient(loss, var_list)
            pairs = [(gg, v) for gg, v in zip(g, var_list) if gg is not None]
            if pairs:
                gs, _ = tf.clip_by_global_norm([p[0] for p in pairs], 1.0)
                opt.apply_gradients(zip(gs, [p[1] for p in pairs]))
            losses.append(float(loss))
        hist.append({"epoch": ep + 1, "pretrain_loss": float(np.mean(losses))})
    return {"pretrain_history": hist, "decoder_discarded": True}


# ------------------------------------------------------------------ supervised training
def _batches(n, bs, rng):
    order = rng.permutation(n)
    return [order[i:i + bs] for i in range(0, n, bs)]


def _take(data: dict, b) -> dict:
    return {k: np.asarray(v[b]) for k, v in data.items()}


def predict_logits(model, data: dict, bs: int = 64) -> np.ndarray:
    n = len(data["num"])
    return np.concatenate([np.asarray(model(_take(data, np.arange(i, min(i + bs, n))), training=False)).ravel()
                           for i in range(0, n, bs)]) if n else np.zeros(0)


def train_supervised(model, fit: dict, y_fit, val: dict, y_val, mm: dict, seed: int, var_groups=None, log=None) -> dict:
    """AdamW + global-norm clipping, unweighted log loss, early stopping on validation log loss (restore best).
    `var_groups`: optional [(variables, lr)] for separate learning rates (LoRA vs head)."""
    keras, tf = _layers()
    from .pat_keras import _auc, _bce_logits
    rng = np.random.default_rng(seed)
    bs = int(mm.get("batch_size", 8))
    groups = var_groups or [(model.trainable_variables, float(mm.get("lr", 3e-4)))]
    opts = [keras.optimizers.AdamW(learning_rate=lr, weight_decay=float(mm.get("weight_decay", 1e-4))) for _, lr in groups]
    all_vars = [v for vs, _ in groups for v in vs]
    sizes = [len(vs) for vs, _ in groups]
    clip = float(mm.get("clipnorm", 1.0))

    def step(batch, yb):
        with tf.GradientTape() as tape:
            z = tf.squeeze(model(batch, training=True), -1)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=z))
        g = tape.gradient(loss, all_vars)
        g = [tf.zeros_like(v) if gg is None else gg for gg, v in zip(g, all_vars)]
        gcl, gn = tf.clip_by_global_norm(g, clip)
        k = 0
        for opt, (vs, _), s in zip(opts, groups, sizes):
            opt.apply_gradients(zip(gcl[k:k + s], vs)); k += s
        return loss, gn

    yf = np.asarray(y_fit, np.float32)
    hist, best, best_w, bad = [], (np.inf, 0), None, 0
    for ep in range(int(mm.get("max_epochs", 30))):
        t0 = time.perf_counter()
        ls, gns = [], []
        for b in _batches(len(yf), bs, rng):
            l, g = step(_take(fit, b), tf.constant(yf[b]))
            ls.append(float(l)); gns.append(float(g))
        if not (np.isfinite(ls).all() and np.isfinite(gns).all()):
            raise FloatingPointError("non-finite L7 loss/gradient")
        zv = predict_logits(model, val)
        rec = {"epoch": ep + 1, "train_loss": float(np.mean(ls)), "grad_norm_mean": float(np.mean(gns)),
               "val_loss": _bce_logits(y_val, zv), "val_auc": _auc(y_val, zv), "val_pred_sd": float(np.std(zv)),
               "seconds": round(time.perf_counter() - t0, 2)}
        hist.append(rec)
        if rec["val_loss"] < best[0] - 1e-6:
            best, best_w, bad = (rec["val_loss"], ep + 1), [w.copy() for w in model.get_weights()], 0
        else:
            bad += 1
        if ep + 1 >= int(mm.get("min_epochs", 3)) and bad >= int(mm.get("patience", 5)):
            break
    if best_w is not None:
        model.set_weights(best_w)
    return {"history": hist, "best_epoch": best[1], "best_val_loss": best[0]}


# ------------------------------------------------------------------ LoRA end-to-end variant
def build_lora_model(fusion, schema: TokenSchema, cfg: MultimodalConfig, size: str, weight_set: str, input_size: int):
    """minutes -> PAT encoder (base frozen; rank-r LoRA on Q/V of the FINAL block, zero-initialised update) ->
    tokens -> the trained fusion network. Returns (model, encoder, lora_variables)."""
    keras, tf = _layers()
    from .pat_keras import load_encoder
    enc = load_encoder(size, weight_set, input_size)
    last = [l for l in enc.layers if l.name.startswith("encoder_layer_")][-1]
    mha = last.get_layer(last.name.replace("_transformer", "") + "_attention")
    for dense in (mha._query_dense, mha._value_dense):
        dense.enable_lora(cfg.lora_rank)                 # kernel frozen, lora_kernel_b zero-initialised
    lora_vars = [v for v in enc.trainable_variables if "lora" in v.path]
    for v in enc.weights:                                # freeze every base PAT parameter explicitly
        if "lora" not in v.path:
            v.trainable = False
    lora_vars = [v for v in enc.trainable_variables if "lora" in v.path]
    others = [v.path for v in enc.trainable_variables if "lora" not in v.path]
    if others:
        raise RuntimeError(f"non-LoRA PAT variables remain trainable: {others[:3]}")

    class LoraModel(keras.Model):
        def __init__(self):
            super().__init__(name="l7_lora")
            self.enc, self.fusion = enc, fusion

        def call(self, inp, training=False):
            tok = self.enc(inp["minutes"], training=False)
            d = dict(inp)
            d["pat"] = tok
            return self.fusion(d, training=training)

    return LoraModel(), enc, lora_vars


# ------------------------------------------------------------------ arm entry point
def _design_matrix(task, ctx, rows_g):
    l2 = ctx.cfg.get("block_sets", {}).get("l2_blocks", [])
    r = task.ds.availability_reasons
    if r is None:
        return np.zeros((len(rows_g), 1), np.float32)
    cols = [b for b in l2 if b in r]
    return np.column_stack([(r[b].astype(str).to_numpy()[rows_g] != "not_eligible_by_design").astype(np.float32) for b in cols])


def _wear_matrix(task, rows_g):
    f = task.ds.act_feats
    cols = ["n_valid_days", "frac_nonwear", "frac_unknown_wear", "frac_qc_flagged", "valid_minutes_total"]
    X = f.reindex(columns=cols).to_numpy(float)[rows_g]
    X[:, 0] /= 7.0
    X[:, 4] /= 10080.0
    return np.nan_to_num(X).astype(np.float32)


def l7_inner_split(y_tr: np.ndarray, seed: int, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """THE L7 fit/validation split of the outer-training fold (positions within `tr`): stratified, random_state=seed.
    Shared with the matched-training-size baseline so both use identical participants."""
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(len(y_tr)), test_size=val_fraction, stratify=y_tr, random_state=seed)


def fit_predict_multimodal(arm, task, ctx, tr, te, seed, scope):
    from ..arms import make_scope
    from ..utils.seed import set_seed
    from .tabular import apply_calibrator, fit_sigmoid_calibrator
    keras, tf = _layers()
    mm = {**ctx.cfg["multimodal"], **{k: v for k, v in arm.options.items() if k in ("max_epochs", "patience", "min_epochs")}}
    mcfg = MultimodalConfig.from_cfg(ctx.cfg["multimodal"], arm.options)
    size = ctx.cfg["multimodal"].get("pat_size", "S")
    pc = ctx.cfg["pat"]
    y = task.y
    rows_g = task.rows
    t_start = time.perf_counter()
    itr, iva = l7_inner_split(y[tr], seed, mm["val_fraction"])
    a, b = tr[itr], tr[iva]
    sc = make_scope(task, a, repeat=scope.repeat, fold=scope.outer_fold, stage="inner_fit", parent=scope.digest,
                    exclude_task_rows=np.concatenate([b, te]))
    cols = task.columns(arm.blocks)
    col_block = {c: blk for blk in arm.blocks for c in task.ds.blocks[blk]}
    tab = task.tab_matrix(cols)                         # task rows
    from .pat_keras import PAT_SIZES
    n_p = pc["input_size"] // PAT_SIZES[size]["patch_size"]
    design = _design_matrix(task, ctx, rows_g) if mcfg.design_token else None
    schema = fit_token_schema(tab, cols, task.ds.kinds, col_block, a, task.seqn[a], n_p,
                              n_design=0 if design is None else design.shape[1])
    order = np.concatenate([a, b, te])
    # frozen PAT tokens are needed by every variant: the LoRA arm's first stage IS the frozen fusion model
    tok = ctx.embedding_for(size, sc, rows_g[order], tokens=True)

    def data_for(sl, idx):
        d = tokenize_tabular(schema, tab[idx], cols)
        d["pat"] = tok[sl] if tok is not None else np.zeros((len(idx), n_p, 96), np.float32)
        d["pat_mask"] = np.ones(len(idx), np.float32)
        if mcfg.wear_token:
            d["wear"] = _wear_matrix(task, rows_g[idx])
        if mcfg.design_token:
            d["design"] = design[idx]
        return d

    na, nb = len(a), len(b)
    fit, val, test = data_for(slice(0, na), a), data_for(slice(na, na + nb), b), data_for(slice(na + nb, None), te)
    set_seed(seed)
    model = build_fusion_model(schema, mcfg, seed)
    model(_take(fit, np.arange(min(2, na))), training=False)
    info = {"scope": scope.meta(), "inner_scope": sc.meta(), "token_schema": json.loads(schema.to_json()),
            "config": asdict(mcfg), "trainable_params": count_trainable(model),
            "protocol": "fit on inner-fit rows, early-stop on inner validation, predict test once; no refit",
            "n_fit": int(na), "n_val": int(nb), "val_events": int(y[b].sum()), "unstable_selection": bool(y[b].sum() < 20),
            "n_outer_train": int(len(tr)), "n_test": int(len(te)), "fit_events": int(y[a].sum()),
            "inner_split": {"val_fraction": float(mm["val_fraction"]), "random_state": int(seed), "stratified": True,
                            "fit_ids_digest": sc.fit_ids_digest, "val_ids_digest": pv.ids_digest(task.seqn[b])}}
    if count_trainable(model) > 200_000:
        raise ValueError(f"L7 fusion has {count_trainable(model)} trainable parameters (> 200K budget)")
    if arm.options.get("masked_pretrain"):
        info.update(_pretrain(model, fit, schema, mcfg, mm.get("pretrain", {}), seed))
    tr_info = train_supervised(model, fit, y[a], val, y[b], mm, seed)
    info.update({f"supervised_{k}": v for k, v in tr_info.items()})
    final_model, lora_vars = model, None
    if mcfg.pat_mode == "lora":
        lm, enc, lora_vars = build_lora_model(model, schema, mcfg, size, pc["weight_set"], pc["input_size"])
        n_lora = int(sum(np.prod(v.shape) for v in lora_vars))
        if n_lora > 50_000:
            raise ValueError(f"LoRA adapter has {n_lora} parameters (> 50K budget)")
        sc_x = lambda idx: ctx.scaled_for(sc, rows_g[idx])
        fitL, valL, testL = (dict(d, minutes=sc_x(idx)) for d, idx in ((fit, a), (val, b), (test, te)))
        for d in (fitL, valL, testL):
            d.pop("pat")
        lc = mm.get("lora", {})
        lmm = {**mm, "max_epochs": lc.get("max_epochs", 10), "patience": lc.get("patience", 3), "min_epochs": 1}
        z0 = predict_logits(model, val)
        z0l = predict_logits(lm, valL)
        info["lora_zero_update_max_abs_diff"] = float(np.max(np.abs(z0 - z0l))) if len(z0) else 0.0
        if info["lora_zero_update_max_abs_diff"] > 1e-3:      # fail closed: LoRA must start exactly at the frozen model
            raise AssertionError(f"LoRA zero-update check failed: max |dlogit| = {info['lora_zero_update_max_abs_diff']:.4g}")
        frozen_before = [w.copy() for w in enc.get_weights()]
        l_info = train_supervised(lm, fitL, y[a], valL, y[b], lmm, seed + 1,
                                  var_groups=[(lora_vars, lc.get("lr_lora", 1e-5)), (model.trainable_variables, lc.get("lr_head", 1e-4))])
        base_names = [v.path for v in enc.weights if "lora" not in v.path]
        changed = [n for n, w0, w1 in zip([v.path for v in enc.weights], frozen_before, enc.get_weights())
                   if "lora" not in n and np.max(np.abs(w0 - w1)) > 0]
        info.update({"lora_params": n_lora, "lora_history": l_info["history"], "lora_best_epoch": l_info["best_epoch"],
                     "frozen_pat_weights_changed": changed, "n_frozen_pat_weights": len(base_names)})
        final_model, val, test = lm, valL, testL
    z_val = predict_logits(final_model, val)
    z_te = predict_logits(final_model, test)
    p_raw = 1 / (1 + np.exp(-z_te))
    cal = fit_sigmoid_calibrator(1 / (1 + np.exp(-z_val)), y[b])
    p_cal = apply_calibrator(p_raw, cal)
    info.update({"p_raw": p_raw, "calibrator": cal, "seconds_total": round(time.perf_counter() - t_start, 1)})
    removal = {}
    for blk in ctx.cfg["multimodal"].get("test_time_removal", []):
        if blk != "act" and blk not in schema.blocks:
            continue
        d = {k: np.array(v) for k, v in test.items()}
        if blk == "act":
            d["pat_mask"][:] = 0
            if "wear" in d:
                d["wear"][:] = 0
        else:
            bi = schema.blocks.index(blk)
            d["num_mask"][:, np.asarray(schema.num_block) == bi] = 0 if schema.numeric else 0
            if schema.categorical:
                d["cat_mask"][:, np.asarray(schema.cat_block) == bi] = 0
        removal[blk] = apply_calibrator(1 / (1 + np.exp(-predict_logits(final_model, d))), cal)
    info["test_time_removal"] = removal
    if getattr(ctx, "artifact_dir", None) is not None:
        prep = ctx.preprocessor(sc)
        inference = {"pat_size": size, "weight_set": pc["weight_set"], "input_size": int(pc["input_size"]),
                     "input_rule": ctx.input_rule(), "columns": list(cols), "calibrator": cal,
                     "scope": scope.meta(), "inner_scope": sc.meta()}
        info["checkpoint"] = save_l7(ctx.artifact_dir / f"{task.name}__{arm.name}__r{scope.repeat}_f{scope.outer_fold}",
                                     model, schema, mcfg, info, lora_vars=lora_vars if mcfg.pat_mode == "lora" else None,
                                     preprocessor=prep, inference=inference)
    del model, final_model
    keras.backend.clear_session(); gc.collect()
    return p_cal, info


CKPT_FORMAT = "l7-ckpt-v2"


class IncompleteCheckpointError(RuntimeError):
    """The checkpoint does not contain what is needed to reconstruct the trained predictor."""


def _ckpt_files(prefix: Path, lora: bool) -> dict:
    f = {"fusion": str(prefix) + ".fusion.weights.h5", "schema": str(prefix) + ".schema.json",
         "config": str(prefix) + ".config.json", "preprocessor": str(prefix) + ".prep.npz"}
    if lora:
        f["lora_adapter"] = str(prefix) + ".lora.npz"
    return f


def save_l7(prefix: Path, model, schema: TokenSchema, cfg: MultimodalConfig, info: dict, *, lora_vars=None,
            preprocessor=None, inference: dict | None = None) -> dict:
    """Checkpoint format v2: everything needed to reproduce the trained predictor's raw logits and calibrated
    probabilities from raw inputs. `model` is the FUSION network (after all training stages, i.e. including the
    head updates of the LoRA stage); `lora_vars` are the trained adapter variables of the PAT encoder (pat_mode=lora);
    the frozen base PAT weights are referenced by SHA256 of the released file (never copied). The manifest is written
    last and lists the SHA256 of every component; `reconstructable` is true only when all components were supplied."""
    from .pat_keras import IMPL_VERSION, weights_digest
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    lora = cfg.pat_mode == "lora"
    if lora and not lora_vars:
        raise IncompleteCheckpointError("pat_mode=lora but no adapter variables were supplied to save_l7")
    files = _ckpt_files(prefix, lora)
    tmp = files["fusion"] + ".tmp.weights.h5"
    model.save_weights(tmp)
    import os
    os.replace(tmp, files["fusion"])
    pv.atomic_write_text(files["schema"], schema.to_json())
    pv.atomic_write_json(files["config"], asdict(cfg))
    inference = dict(inference or {})
    if preprocessor is not None:
        pv.atomic_save_npz(files["preprocessor"], mean=np.asarray(preprocessor.mean_, np.float64),
                           scale=np.asarray(preprocessor.scale_, np.float64))
        inference["preprocessor"] = preprocessor.meta()
    else:
        files.pop("preprocessor")
    adapter = {}
    if lora:
        arrays = {f"v{i}": np.asarray(v.numpy()) for i, v in enumerate(lora_vars)}
        pv.atomic_save_npz(files["lora_adapter"], **arrays)
        adapter = {"paths": [v.path for v in lora_vars], "n_params": int(sum(a.size for a in arrays.values())),
                   "max_abs_b": float(max(np.max(np.abs(a)) for v, a in zip(lora_vars, arrays.values()) if v.path.endswith("_b")))}
    size = inference.get("pat_size", "S")
    man = {"format": CKPT_FORMAT, "multimodal_schema": pv.SCHEMA_VERSIONS["multimodal"], "pat_mode": cfg.pat_mode,
           "pat_impl": IMPL_VERSION, "base_weights_sha256": weights_digest(size, inference.get("weight_set", "21k")),
           "trainable_params": count_trainable(model), "adapter": adapter, "inference": inference,
           "files": {k: {"name": Path(v).name, "sha256": pv.sha256_file(v)} for k, v in files.items()},
           "reconstructable": bool(preprocessor is not None and "calibrator" in inference and "columns" in inference)}
    man["weights_sha256"] = man["files"]["fusion"]["sha256"]
    man["schema_sha256"] = man["files"]["schema"]["sha256"]
    pv.atomic_write_json(str(prefix) + ".manifest.json", man)
    return man


class L7Predictor:
    """A reconstructed L7 predictor (frozen or LoRA). Inputs to `predict_logits` are model-ready dicts (tabular
    tokens + `pat` tokens for frozen, `minutes` scaled under the stored preprocessor for LoRA); `predict_raw` starts
    from the raw task-row tabular matrix and the rule-masked minute array, exactly as the training pipeline does."""

    def __init__(self, model, fusion, schema, cfg, manifest, preprocessor=None, encoder=None, lora_vars=None):
        self.model, self.fusion, self.schema, self.cfg, self.manifest = model, fusion, schema, cfg, manifest
        self.preprocessor, self.encoder, self.lora_vars = preprocessor, encoder, lora_vars or []

    @property
    def calibrator(self):
        return self.manifest.get("inference", {}).get("calibrator")

    def predict_logits(self, data: dict, bs: int = 64) -> np.ndarray:
        return predict_logits(self.model, data, bs)

    def model_inputs(self, tab: np.ndarray, minutes_masked: np.ndarray, wear=None, design=None) -> dict:
        from .pat_keras import embed_tokens
        inf = self.manifest["inference"]
        if self.preprocessor is None:
            raise IncompleteCheckpointError("checkpoint has no stored PAT preprocessor")
        d = tokenize_tabular(self.schema, np.asarray(tab, float), inf["columns"])
        X = self.preprocessor.transform(np.asarray(minutes_masked))
        if self.cfg.pat_mode == "lora":
            d["minutes"] = X
        else:
            d["pat"] = embed_tokens(X, inf["pat_size"], inf["weight_set"], 32, inf["input_size"])
        d["pat_mask"] = np.ones(len(X), np.float32)
        if self.cfg.wear_token:
            if wear is None:
                raise ValueError("this checkpoint uses the wear token: pass `wear`")
            d["wear"] = np.asarray(wear, np.float32)
        if self.cfg.design_token:
            if design is None:
                raise ValueError("this checkpoint uses the design token: pass `design`")
            d["design"] = np.asarray(design, np.float32)
        return d

    def predict_raw(self, tab, minutes_masked, wear=None, design=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-> (logits, p_raw, p_cal)."""
        from .tabular import apply_calibrator
        if self.calibrator is None:
            raise IncompleteCheckpointError("checkpoint has no stored calibrator")
        z = self.predict_logits(self.model_inputs(tab, minutes_masked, wear, design))
        p = 1 / (1 + np.exp(-z))
        return z, p, apply_calibrator(p, self.calibrator)


def verify_l7_checkpoint(prefix: Path) -> dict:
    """Read the manifest and verify every listed component's SHA256. Raises ValueError on any mismatch and
    IncompleteCheckpointError for legacy (pre-v2) LoRA checkpoints, which never stored the adapter."""
    prefix = Path(prefix)
    man = pv.read_json(str(prefix) + ".manifest.json")
    if man.get("format") != CKPT_FORMAT:
        cfgd = pv.read_json(str(prefix) + ".config.json") if Path(str(prefix) + ".config.json").exists() else {}
        if cfgd.get("pat_mode") == "lora":
            raise IncompleteCheckpointError(
                f"{prefix.name}: legacy (pre-{CKPT_FORMAT}) LoRA checkpoint stores only the fusion network; the trained "
                "PAT LoRA adapter, PAT scaler and calibrator were never saved and cannot be recovered")
        return {**man, "format": "legacy-v1", "reconstructable": False}
    for k, f in man["files"].items():
        p = prefix.parent / f["name"]
        if not p.exists():
            raise ValueError(f"checkpoint component missing: {p.name}")
        if pv.sha256_file(p) != f["sha256"]:
            raise ValueError(f"checkpoint component checksum mismatch: {p.name}")
    return man


def load_l7(prefix: Path, expect: dict | None = None) -> L7Predictor:
    """Reconstruct the trained predictor. `expect` (optional): manifest/config fields that must match (e.g.
    {"pat_mode": "lora", "d_model": 64}); any mismatch, a changed base PAT weight file, or a checksum failure raises."""
    from .pat_keras import weights_digest
    prefix = Path(prefix)
    man = verify_l7_checkpoint(prefix)
    schema = TokenSchema.from_json(Path(str(prefix) + ".schema.json").read_text())
    cfg = MultimodalConfig(**pv.read_json(str(prefix) + ".config.json"))
    for k, v in (expect or {}).items():
        got = getattr(cfg, k) if hasattr(cfg, k) else man.get(k, man.get("inference", {}).get(k))
        if got != v:
            raise ValueError(f"incompatible L7 checkpoint: {k}={got!r}, expected {v!r}")
    inf = man.get("inference", {})
    if man["format"] == CKPT_FORMAT:
        cur = weights_digest(inf.get("pat_size", "S"), inf.get("weight_set", "21k"))
        if cur != man["base_weights_sha256"]:
            raise ValueError(f"base PAT weights changed since the checkpoint was saved ({cur[:12]} != "
                             f"{man['base_weights_sha256'][:12]})")
    fusion = build_fusion_model(schema, cfg)
    fusion(example_inputs(schema, 2, cfg), training=False)
    legacy = man["format"] != CKPT_FORMAT
    fusion.load_weights(str(prefix) + ".weights.h5" if legacy else str(prefix.parent / man["files"]["fusion"]["name"]))
    prep = None
    if "preprocessor" in man.get("files", {}):
        from ..data.actigraphy import PatPreprocessor
        z = np.load(prefix.parent / man["files"]["preprocessor"]["name"])
        pm = inf["preprocessor"]
        prep = PatPreprocessor(z["mean"], z["scale"], pm["fit_seqn_digest"], pm["n_fit"], pm["schema_version"], pm["input_rule"])
        if prep.params_digest != pm["params_digest"]:
            raise ValueError("stored PAT preprocessor parameters do not match their recorded digest")
    if cfg.pat_mode != "lora":
        return L7Predictor(fusion, fusion, schema, cfg, man, prep)
    lm, enc, lv = build_lora_model(fusion, schema, cfg, inf["pat_size"], inf["weight_set"], inf["input_size"])
    z = np.load(prefix.parent / man["files"]["lora_adapter"]["name"])
    if [v.path for v in lv] != man["adapter"]["paths"]:
        raise ValueError(f"LoRA adapter layout differs: {[v.path for v in lv]} vs {man['adapter']['paths']}")
    for i, v in enumerate(lv):
        a = z[f"v{i}"]
        if tuple(a.shape) != tuple(v.shape):
            raise ValueError(f"LoRA adapter shape mismatch for {v.path}: {a.shape} vs {tuple(v.shape)}")
        v.assign(a)
    return L7Predictor(lm, fusion, schema, cfg, man, prep, enc, lv)

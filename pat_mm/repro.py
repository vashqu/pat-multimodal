"""Reproduce the PAT tutorial's benzodiazepine fine-tuning demo as a pipeline check (Phase 0 gate).

Tutorial settings (Fine_tune_PAT notebook): 400 train / 100 val / 2000 test participants from NHANES 2013-14,
optional 3-day variable-length input (4325 min, zero-padded to a multiple of the patch size), per-column
StandardScaler fit on train, PAT-L with the tutorial head, Adam lr 1e-6, batch 64, class weights, up to 150 epochs.
It reports ~0.69 test AUC. We use our TF/Keras 3 implementation + the 21k weights; seed noise of a few hundredths
is expected. The demo arrays are downloaded from the (public) links inside the tutorial notebook itself.
"""
from __future__ import annotations
import json
import re
import time
from pathlib import Path

import numpy as np
import requests

from .paths import PAT_DEMO_RAW, ROOT


def demo_links(notebook: Path | None = None) -> dict[str, str]:
    nb = notebook or next(ROOT.glob("*Fine_tune_PAT*.ipynb"))
    src = "\n".join("".join(c["source"]) for c in json.loads(nb.read_text())["cells"] if c["cell_type"] == "code")
    links = {}
    for m in re.finditer(r'"(X_train|X_val|y_train|y_val|X_test|y_test)":\s*"(https://www\.dropbox\.com/[^"]+)"', src):
        links[m.group(1)] = m.group(2)
    return links


NPY_MAGIC = b"\x93NUMPY"


def download_demo(log=print) -> dict[str, np.ndarray]:
    """Fetch the six tutorial arrays (validated .npy, never pickled); returns arrays and records their SHA256."""
    from .provenance import atomic_write_bytes, sha256_file
    PAT_DEMO_RAW.mkdir(parents=True, exist_ok=True)
    arrays, hashes = {}, {}
    links = demo_links()
    missing = {"X_train", "X_val", "X_test", "y_train", "y_val", "y_test"} - set(links)
    if missing:
        raise RuntimeError(f"tutorial notebook lacks links for {sorted(missing)}")
    for k, url in links.items():
        dest = PAT_DEMO_RAW / f"{k}.npy"
        if not dest.exists():
            log(f"  downloading demo {k} ...")
            u = url.replace("dl=0", "dl=1") if "dl=0" in url else (url + ("&" if "?" in url else "?") + "dl=1")
            r = requests.get(u, timeout=600)
            r.raise_for_status()
            if not r.content.startswith(NPY_MAGIC):
                raise RuntimeError(f"{k}: download is not a .npy file ({r.headers.get('content-type')})")
            atomic_write_bytes(dest, r.content)
        arrays[k] = np.load(dest, allow_pickle=False)
        hashes[k] = sha256_file(dest)
    arrays["_sha256"] = hashes
    return arrays


def run_repro(size: str = "L", minutes: int | None = 4325, epochs: int = 150, lr: float = 1e-6, batch: int = 64,
              seed: int = 0, n_test: int | None = None, log=print) -> dict:
    import keras
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from .models import pat_keras as pk
    from .utils.seed import set_seed

    seed_rec = set_seed(seed)
    d = download_demo(log)
    hashes = d.pop("_sha256")
    Xtr, Xva, Xte = d["X_train"], d["X_val"], d["X_test"]
    ytr, yva, yte = d["y_train"].ravel(), d["y_val"].ravel(), d["y_test"].ravel()
    if n_test:
        Xte, yte = Xte[:n_test], yte[:n_test]
    if minutes:
        Xtr, Xva, Xte = Xtr[:, :minutes], Xva[:, :minutes], Xte[:, :minutes]
    patch = pk.PAT_SIZES[size]["patch_size"]
    pad = (-Xtr.shape[1]) % patch
    Xtr, Xva, Xte = [np.pad(a, ((0, 0), (0, pad))) for a in (Xtr, Xva, Xte)]
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = [sc.transform(a).astype("float32") for a in (Xtr, Xva, Xte)]
    L = Xtr.shape[1]
    model = pk.build_classifier(size, input_size=L, head="mlp")
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
    p1 = ytr.mean()
    cw = {0: float(p1), 1: float(1 - p1)}  # tutorial's weights: {0: class1/total, 1: class0/total}
    t0 = time.time()
    es = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=250, restore_best_weights=True)
    h = model.fit(Xtr, ytr.astype("float32"), validation_data=(Xva, yva.astype("float32")), epochs=epochs, batch_size=batch,
                  shuffle=False, class_weight=cw, callbacks=[es], verbose=0)  # shuffle=False as in the tutorial
    train_s = time.time() - t0
    p = model.predict(Xte, batch_size=batch, verbose=0).ravel()
    auc = float(roc_auc_score(yte, p))
    out = {"size": size, "input_len": L, "epochs": len(h.history["loss"]), "lr": lr, "batch": batch, "seed": seed,
           "test_auc": round(auc, 4), "test_n": int(len(yte)), "test_pos": int(yte.sum()), "train_seconds": round(train_s, 1),
           "best_val_auc": round(float(np.max(h.history["val_auc"])), 4), "tutorial_reported_auc": 0.6896,
           "history": {k: [float(v) for v in vals] for k, vals in h.history.items()}, "array_sha256": hashes,
           "seed_control": seed_rec, "weights_sha256": pk.weights_digest(size),
           "note": "stochastic diagnostic; AUC ~0.69 is NOT a gate; no tuning on the tutorial test set"}
    from .paths import OUTPUTS
    from .provenance import atomic_write_json
    atomic_write_json(OUTPUTS / "repro" / f"tutorial_{size}_e{epochs}_m{minutes}_b{batch}_s{seed}.json", out)
    return out

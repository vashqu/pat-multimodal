"""Provenance helpers: content digests, atomic writes, immutable manifests.

Every persisted scientific artifact is written to a temporary file in the destination directory and moved into
place with `os.replace` (atomic on POSIX). Completion manifests are written LAST, so a crash can leave an orphaned
data file but never a manifest that vouches for a partial one.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Bump when the semantics of the corresponding code change; these enter cache keys and run manifests.
SCHEMA_VERSIONS = {
    "labels": "labels-v2-ascertained-medication",
    "features": "features-v2-dictionary-categorical",
    "actigraphy_arrays": "minute-v2-knownwear-qc",
    "actigraphy_features": "actfeat-v3-strict-bridge-sensitivity",
    "cohort": "cohort-v2-rules",
    "pat_preprocess": "patprep-v2-fitscope",
    "pat_model": "patkeras-v2",
    "predictions": "preds-v2",
    "multimodal": "l7-v1",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _canon(obj: Any):
    if isinstance(obj, dict):
        return {str(k): _canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canon(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": sha256_array(obj)}
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def canonical_json(obj: Any) -> str:
    return json.dumps(_canon(obj), sort_keys=True, separators=(",", ":"), default=str)


def jsonable(obj: Any) -> Any:
    """Normalize to exactly what a JSON round trip returns (for comparing stored sidecars with live metadata)."""
    return json.loads(json.dumps(_canon(obj), default=str))


def digest(obj: Any) -> str:
    """SHA256 of the canonical JSON of `obj` (arrays are replaced by their own content digest)."""
    return sha256_bytes(canonical_json(obj).encode())


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def ids_digest(ids) -> str:
    """Digest of an ORDERED sequence of participant ids."""
    return sha256_array(np.asarray(ids, dtype=np.int64))


def frame_digest(df: pd.DataFrame) -> str:
    """Content digest of a DataFrame (index, columns, dtypes, values); NaN-stable."""
    h = hashlib.sha256()
    h.update(canonical_json([list(map(str, df.columns)), [str(t) for t in df.dtypes]]).encode())
    h.update(sha256_array(np.asarray(df.index)).encode())
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ atomic writes
def _tmp_in(dest: Path) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    return tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)


def atomic_write_bytes(dest: str | Path, data: bytes) -> Path:
    dest = Path(dest)
    fd, tmp = _tmp_in(dest)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return dest


def atomic_write_text(dest: str | Path, text: str) -> Path:
    return atomic_write_bytes(dest, text.encode())


def atomic_write_json(dest: str | Path, obj: Any) -> Path:
    return atomic_write_text(dest, json.dumps(_canon(obj), indent=2, sort_keys=True, default=str) + "\n")


def atomic_write_parquet(dest: str | Path, df: pd.DataFrame) -> Path:
    buf = io.BytesIO()
    df.to_parquet(buf)
    return atomic_write_bytes(dest, buf.getvalue())


def atomic_save_npz(dest: str | Path, compressed: bool = True, **arrays) -> Path:
    dest = Path(dest)
    fd, tmp = _tmp_in(dest)
    os.close(fd)
    tmp_npz = tmp + ".npz"
    try:
        (np.savez_compressed if compressed else np.savez)(tmp_npz, **arrays)
        os.replace(tmp_npz, dest)
    finally:
        for p in (tmp, tmp_npz):
            if os.path.exists(p):
                os.unlink(p)
    return dest


def atomic_save_npy(dest: str | Path, a: np.ndarray) -> Path:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return atomic_write_bytes(dest, buf.getvalue())


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def diff_dicts(a: Any, b: Any, prefix: str = "") -> list[str]:
    """Human-readable list of differences between two nested JSON-like objects."""
    out: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in a:
                out.append(f"{p}: <absent> -> {json.dumps(b[k], default=str)[:120]}")
            elif k not in b:
                out.append(f"{p}: {json.dumps(a[k], default=str)[:120]} -> <absent>")
            else:
                out += diff_dicts(a[k], b[k], p)
    elif a != b:
        out.append(f"{prefix}: {json.dumps(a, default=str)[:120]} -> {json.dumps(b, default=str)[:120]}")
    return out

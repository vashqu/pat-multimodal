"""Seeding helpers. TensorFlow/Keras are imported lazily so tabular-only code stays light.

PYTHONHASHSEED cannot be changed for an already-running interpreter; it is recorded, not set.
"""
from __future__ import annotations
import os
import random
import numpy as np


def set_seed(seed: int, deterministic_tf: bool = False) -> dict:
    """Seed Python, NumPy, and (if importable) Keras/TF. Returns a record of what was controlled."""
    random.seed(seed)
    np.random.seed(seed)
    rec = {"seed": int(seed), "python_hash_seed_env": os.environ.get("PYTHONHASHSEED"), "keras_seeded": False,
           "tf_op_determinism": False}
    try:
        import keras
        keras.utils.set_random_seed(seed)          # seeds python, numpy and the backend (TF) RNGs
        rec["keras_seeded"] = True
    except Exception:  # pragma: no cover - keras optional for tabular work
        pass
    if deterministic_tf:
        try:
            import tensorflow as tf
            tf.config.experimental.enable_op_determinism()
            rec["tf_op_determinism"] = True
        except Exception as e:  # pragma: no cover
            rec["tf_op_determinism_error"] = repr(e)
    return rec

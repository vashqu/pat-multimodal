import numpy as np
import pytest
from pat_mm.models import pat_keras as pk
from pat_mm.paths import WEIGHTS


def test_positional_embedding_matches_reference_formula():
    pe = pk.sincos_positional_embeddings(5, 8)
    pos = np.arange(5)[:, None]; div = np.exp(np.arange(0, 8, 2) * (-np.log(10000.0) / 8))
    ref = np.concatenate([np.sin(pos * div), np.cos(pos * div)], axis=-1)
    assert np.allclose(pe, ref, atol=1e-6) and pe.shape == (5, 8)


@pytest.mark.parametrize("size,tokens", [("S", 20), ("M", 20), ("L", 40)])
def test_encoder_shapes_and_param_counts(size, tokens):
    enc = pk.build_encoder(size, input_size=360)
    out = enc.predict(np.zeros((2, 360), "float32"), verbose=0)
    assert out.shape == (2, tokens, 96)
    expected = {"S": 274720, "M": 993440, "L": 1984192}[size]
    assert enc.count_params() == expected                        # matches the released model sizes


def test_input_size_must_be_divisible_by_patch():
    with pytest.raises(ValueError):
        pk.build_encoder("S", input_size=361)


@pytest.mark.skipif(not (WEIGHTS / "PAT-S_21k_weights.h5").exists(), reason="weights not downloaded")
def test_pretrained_weights_load_and_transfer_to_shorter_input():
    enc = pk.load_encoder("S", input_size=360)                   # positional embeddings are fixed, weights length-independent
    ref = pk.load_encoder("S", input_size=10080)
    assert all(np.allclose(a, b) for a, b in zip(enc.get_weights(), ref.get_weights()))


def test_finetune_predict_runs_and_returns_probabilities():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 360)).astype("float32"); y = (rng.random(60) < 0.4).astype(int); y[:5] = 1; y[5:15] = 0
    cfg = {"head": "mlp", "lr": 1e-4, "batch_size": {"S": 16}, "max_epochs": 2, "early_stop_patience": 1,
           "val_fraction": 0.25, "class_weight": "balanced"}
    p, info = pk.finetune_predict(X[:45], y[:45], X[45:], "S", cfg, seed=0, input_size=360, pretrained=False)
    assert p.shape == (15,) and ((p >= 0) & (p <= 1)).all() and info["epochs_run"] >= 1

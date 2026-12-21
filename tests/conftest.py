import numpy as np
import pandas as pd
import pytest
from pat_mm.data.dataset import Dataset
from pat_mm.data.features import block_availability


def make_synthetic_dataset(n=240, seed=0) -> Dataset:
    rng = np.random.default_rng(seed)
    seqn = np.arange(1000, 1000 + n)
    age = rng.uniform(18, 80, n)
    male = rng.integers(0, 2, n).astype(float)
    income = rng.normal(2.5, 1.2, n)
    lab = rng.normal(size=n); lab[rng.random(n) < 0.4] = np.nan          # structurally partly missing
    cat = rng.integers(1, 4, n).astype(float)
    logit = -2.3 + 0.8 * (income < 1.5) + 0.3 * male + 0.02 * (age - 50)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    tab = pd.DataFrame({"age": age, "male": male, "income": income, "lab": lab, "cat": cat}, index=pd.Index(seqn, name="SEQN"))
    labels = pd.DataFrame({"depression": y, "benzo_use": y, "ssri_use": y, "sleep_disorder": y, "sleep_abnormal": y}, index=tab.index)
    blocks = {"demo": ["age", "male"], "ses": ["income"], "labs": ["lab", "cat"], "forbidden_blk": ["lab"]}
    kinds = {"age": "numeric", "male": "numeric", "income": "numeric", "lab": "numeric", "cat": "categorical"}
    x = np.abs(rng.normal(8, 6, (n, 10080))).astype("float32"); x[:, ::50] = np.nan
    wear = np.ones((n, 10080), dtype="uint8")
    feats = pd.DataFrame(rng.normal(size=(n, 6)), index=tab.index, columns=[f"f{i}" for i in range(6)])
    return Dataset(tab, labels, x, wear, feats, blocks, kinds, {}, block_availability(tab, blocks), np.full(n, 7))


@pytest.fixture(scope="session")
def synth():
    return make_synthetic_dataset()

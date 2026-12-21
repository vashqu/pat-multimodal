"""NHANES 2013-14 wrist actigraphy: minute arrays, QC/wear validity rules, fold-scoped PAT preprocessing,
hand-crafted features with explicit definitions.

Source: PhysioNet 1.0.2 minute-level copy of CDC PAXMIN (MIMS = PAXMTSM, wear = PAXPREDM, QC = PAXFLGSM).
Days 2-8 (seven complete calendar days) -> 7 * 1440 = 10,080 minutes; minute 1 of each day is midnight, which is
verified against PAXDAY_H (day start time and per-day wear-state minute counts) by `verify_alignment`.

Minute arrays (cache `data_proc/mims_2013.npz`, schema `minute-v2-knownwear-qc`)
--------------------------------------------------------------------------------
x      float32 MIMS where the minute is KNOWN wear (PAXPREDM 1 wake / 2 sleep) with a finite nonnegative value; NaN
       otherwise (missing, negative, non-wear 3, unknown 4, no wear record). QC-flagged minutes keep their value here;
       the QC mask is separate so QC-sensitivity rules remain possible.
wear   uint8 PAXPREDM code, 0 = no wear record.
qc     uint8 0 = no flag, 1 = flagged, 255 = QC unavailable (treated as NOT clean by QC-based rules).
legacy_valid  packed bits: the old cache's validity (finite, >= 0, wear != 3); reproduces the legacy cohort rule.
legacy_extra  float32 values the old cache retained but `x` masks (unknown wear / no wear record), row-major order of
       `legacy_valid & ~isfinite(x)`; lets the legacy PAT input be reconstructed exactly for sensitivity analyses.
dow    uint8 (n, 7) PAXDAYWM day of week (1 = Sunday) for days 2-8.

Validity rules (`minute_valid`): primary_qc = finite & >= 0 & wear in {1,2} & qc == 0; known_wear = same without QC;
wake_qc = wake wear only; legacy = old rule (finite non-negative non-non-wear, unknown counted as wear, no QC).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import DATA_PROC, PHYSIONET_RAW
from ..provenance import SCHEMA_VERSIONS, atomic_save_npz, ids_digest, sha256_array, sha256_file

FIRST_SEQN_1314 = 73557
DAYS = list(range(2, 9))
MIN_PER_DAY = 1440
N_MIN = 7 * MIN_PER_DAY
RULES = ("primary_qc", "known_wear", "wake_qc", "legacy")


# ------------------------------------------------------------------ minute arrays
def _read_days(fname: str, path: Path, kind: str = "float") -> tuple[dict, dict]:
    out, dow = {}, {}
    for ch in pd.read_csv(path / fname, chunksize=20000, low_memory=False):
        ch = ch[(ch.SEQN >= FIRST_SEQN_1314) & ch.PAXDAYM.isin(DAYS)]
        mins = ch.filter(like="min_")
        if kind == "qc":
            m = mins.replace({"TRUE": True, "FALSE": False})
            arr = np.full(m.shape, 255, np.uint8)
            vals = m.to_numpy()
            arr[vals == True] = 1   # noqa: E712  (object array of bools/NaN)
            arr[vals == False] = 0  # noqa: E712
        else:
            arr = mins.to_numpy(dtype=np.float32)
        for s, d, w, row in zip(ch.SEQN.to_numpy(), ch.PAXDAYM.to_numpy(), ch.PAXDAYWM.to_numpy(), arr):
            out[(int(s), int(d))] = row
            dow[(int(s), int(d))] = int(w)
    return out, dow


def build_week_arrays(src: Path | None = None, cache: Path | None = None, force: bool = False, log=print) -> dict:
    """Return the minute arrays dict (see module docstring); cached as an .npz written atomically."""
    src = Path(src or PHYSIONET_RAW)
    cache = Path(cache or (DATA_PROC / "mims_2013.npz"))
    if cache.exists() and not force:
        with np.load(cache) as z:
            out = {k: z[k] for k in z.files}
        if str(out.get("schema", "")) != SCHEMA_VERSIONS["actigraphy_arrays"]:
            raise ValueError(f"{cache} has schema {out.get('schema')!r}; rebuild with --rebuild-actigraphy")
        return out
    log("reading PhysioNet minute files (MIMS, wear, QC) ...")
    mims, dow = _read_days("nhanes_1440_PAXMTSM.csv.xz", src)
    wear, _ = _read_days("nhanes_1440_PAXPREDM.csv.xz", src)
    qc_path = src / "nhanes_1440_PAXFLGSM.csv.xz"
    if not qc_path.exists():
        raise FileNotFoundError(f"{qc_path} missing: run scripts/00_download_all.py --only-qc")
    qcd, _ = _read_days(qc_path.name, src, kind="qc")
    keep = [s for s in sorted({s for s, _ in mims}) if all((s, d) in mims and (s, d) in wear for d in DAYS)]
    n = len(keep)
    raw = np.empty((n, N_MIN), np.float32)
    W = np.empty((n, N_MIN), np.uint8)
    Q = np.full((n, N_MIN), 255, np.uint8)
    D = np.zeros((n, 7), np.uint8)
    for i, s in enumerate(keep):
        raw[i] = np.concatenate([mims[(s, d)] for d in DAYS])
        W[i] = np.nan_to_num(np.concatenate([wear[(s, d)] for d in DAYS]), nan=0).astype(np.uint8)
        for j, d in enumerate(DAYS):
            if (s, d) in qcd:
                Q[i, j * MIN_PER_DAY:(j + 1) * MIN_PER_DAY] = qcd[(s, d)]
            D[i, j] = dow.get((s, d), 0)
    del mims, wear, qcd
    finite_nonneg = np.isfinite(raw) & (raw >= 0)
    legacy_valid = finite_nonneg & (W != 3)
    known = finite_nonneg & np.isin(W, (1, 2))
    x = np.where(known, raw, np.nan).astype(np.float32)
    legacy_extra = raw[legacy_valid & ~known].astype(np.float32)
    out = {"seqn": np.asarray(keep, np.int64), "x": x, "wear": W, "qc": Q, "dow": D,
           "legacy_valid": np.packbits(legacy_valid, axis=1), "legacy_extra": legacy_extra,
           "schema": np.array(SCHEMA_VERSIONS["actigraphy_arrays"]),
           "source_sha256": np.array([sha256_file(src / f) for f in
                                      ("nhanes_1440_PAXMTSM.csv.xz", "nhanes_1440_PAXPREDM.csv.xz", qc_path.name)])}
    atomic_save_npz(cache, **out)
    return out


def legacy_valid_mask(arrays: dict) -> np.ndarray:
    return np.unpackbits(arrays["legacy_valid"], axis=1, count=N_MIN).astype(bool)


def legacy_x(arrays: dict, rows: np.ndarray | None = None) -> np.ndarray:
    """The old cache's x (unknown wear retained); exact reconstruction for legacy sensitivities."""
    lv = legacy_valid_mask(arrays)
    x = arrays["x"].copy()
    extra = lv & ~np.isfinite(x)
    x[extra] = arrays["legacy_extra"]
    return x if rows is None else x[rows]


def minute_valid(x: np.ndarray, wear: np.ndarray, qc: np.ndarray | None, rule: str = "primary_qc",
                 legacy_valid: np.ndarray | None = None) -> np.ndarray:
    """Boolean minute validity under a named rule. `qc=None` means the caller supplies no QC (treated clean)."""
    if rule == "legacy":
        if legacy_valid is None:
            raise ValueError("legacy rule needs the legacy_valid mask")
        return legacy_valid
    ok = np.isfinite(x) & (np.nan_to_num(x, nan=-1) >= 0)
    if rule in ("primary_qc", "known_wear"):
        ok &= (wear == 1) | (wear == 2)
    elif rule == "wake_qc":
        ok &= wear == 1
    else:
        raise ValueError(f"unknown rule {rule}")
    if rule in ("primary_qc", "wake_qc") and qc is not None:
        ok &= qc == 0
    return ok


def valid_days(valid: np.ndarray, min_minutes: int = 600) -> np.ndarray:
    """Number of days (of 7) with at least `min_minutes` valid minutes. `valid` is (n, 10080) bool.

    Backward compatible: a float array is interpreted as legacy x (valid = finite)."""
    if valid.dtype != bool:
        valid = ~np.isnan(valid)
    v = valid.reshape(len(valid), 7, MIN_PER_DAY).sum(axis=2)
    return (v >= min_minutes).sum(axis=1)


def wear_valid_mask(x: np.ndarray, min_minutes: int = 600, min_days: int = 4) -> np.ndarray:
    """Participant rule: >= `min_days` days with >= `min_minutes` valid minutes (x float: finite = valid)."""
    return valid_days(x, min_minutes) >= min_days


def cohort_rule_table(arrays: dict, min_minutes: int = 600, min_days: int = 4) -> pd.DataFrame:
    """Per participant: valid days and pass/fail for every minute-validity rule, plus QC coverage counts."""
    x, w, q = arrays["x"], arrays["wear"], arrays["qc"]
    lv = legacy_valid_mask(arrays)
    out = {}
    for rule in RULES:
        v = minute_valid(x, w, q, rule, lv)
        nd = valid_days(v, min_minutes)
        out[f"valid_days_{rule}"] = nd
        out[f"pass_{rule}"] = nd >= min_days
    out["qc_unavailable_minutes"] = (q == 255).sum(axis=1)
    out["qc_flagged_minutes"] = (q == 1).sum(axis=1)
    out["unknown_wear_minutes"] = (w == 4).sum(axis=1)
    out["nonwear_minutes"] = (w == 3).sum(axis=1)
    out["no_wear_record_minutes"] = (w == 0).sum(axis=1)
    return pd.DataFrame(out, index=pd.Index(arrays["seqn"], name="SEQN"))


def verify_alignment(arrays: dict, paxday: pd.DataFrame, n_sample: int = 300, seed: int = 0) -> dict:
    """Reconcile day/minute alignment on sampled participants against CDC PAXDAY_H (days 2-8).

    Checks: day start 00:00:00; per-day minutes of wake/sleep/non-wear/unknown in our arrays, EXCLUDING QC-flagged
    minutes, equal PAXWWMD/PAXSWMD/PAXNWMD/PAXUMD ("exact"), or exceed them only by minutes that CDC counts as flagged
    (PAXQFD) but the PhysioNet PAXFLGSM copy does not mark ("reconciled": every state difference >= 0, non-wear
    identical, total excess == CDC invalid minutes (PAXTMD - PAXVMD) - our flagged count). Else "unexplained"."""
    rng = np.random.default_rng(seed)
    seqn = arrays["seqn"]
    idx = rng.choice(len(seqn), size=min(n_sample, len(seqn)), replace=False)
    pdd = paxday.assign(SEQN=paxday["SEQN"].astype(int), PAXDAYD=paxday["PAXDAYD"].astype(int)).set_index(["SEQN", "PAXDAYD"])
    res = {"participants_sampled": int(len(idx)), "days_exact": 0, "days_reconciled_unreported_flags": 0,
           "days_unexplained": 0, "days_missing_in_paxday": 0, "days_not_starting_midnight": 0,
           "unreported_flag_minutes": 0, "examples": []}
    for i in idx:
        wd = arrays["wear"][i].reshape(7, MIN_PER_DAY)
        qd = arrays["qc"][i].reshape(7, MIN_PER_DAY)
        for j, d in enumerate(DAYS):
            key = (int(seqn[i]), d)
            if key not in pdd.index:
                res["days_missing_in_paxday"] += 1
                continue
            r = pdd.loc[key]
            if str(r["PAXMSTD"]).strip() not in ("0:00:00", "00:00:00"):
                res["days_not_starting_midnight"] += 1
            ours = np.array([((wd[j] == c) & (qd[j] != 1)).sum() for c in (1, 2, 3, 4)], float)
            cdc = np.array([r["PAXWWMD"], r["PAXSWMD"], r["PAXNWMD"], r["PAXUMD"]], float)
            diff = ours - cdc
            # CDC-invalid minutes = PAXTMD - PAXVMD (PAXQFD counts flags; one minute can carry several)
            unreported = float(r["PAXTMD"]) - float(r["PAXVMD"]) - float((qd[j] == 1).sum())
            if np.allclose(diff, 0):
                res["days_exact"] += 1
            elif (diff >= 0).all() and diff[2] == 0 and np.isclose(diff.sum(), unreported):
                res["days_reconciled_unreported_flags"] += 1
                res["unreported_flag_minutes"] += int(unreported)
            else:
                res["days_unexplained"] += 1
                if len(res["examples"]) < 5:
                    res["examples"].append({"seqn": key[0], "day": d, "diff": diff.tolist(), "paxqfd": float(r["PAXQFD"])})
    return res


# ------------------------------------------------------------------ fold-scoped PAT preprocessing (WP1)
def pat_input(x_raw: np.ndarray) -> np.ndarray:
    """Compatibility input: masked (NaN) minutes -> 0, float32. Scaling happens in a fitted PatPreprocessor."""
    return np.nan_to_num(x_raw, nan=0.0).astype(np.float32)


def pat_masked_rows(ds_x: np.ndarray, ds_qc: np.ndarray | None, rows: np.ndarray, rule: str = "primary_qc",
                    legacy_rows_x: np.ndarray | None = None) -> np.ndarray:
    """Rows of the minute array with every minute that is invalid under `rule` set to NaN (before zero-filling)."""
    if rule == "legacy":
        if legacy_rows_x is None:
            raise ValueError("legacy PAT input needs the reconstructed legacy x")
        return legacy_rows_x
    x = ds_x[rows].copy()
    if rule == "primary_qc":
        if ds_qc is None:
            raise ValueError("primary_qc PAT input requires QC flags")
        x[ds_qc[rows] != 0] = np.nan
    elif rule != "known_wear":
        raise ValueError(f"unknown PAT input rule {rule}")
    return x


@dataclass
class PatPreprocessor:
    """Per-minute-column z-score (sklearn StandardScaler semantics) fitted on an explicit set of training rows.

    `transform` treats each sample independently: changing any non-fit row can never change fitted parameters."""
    mean_: np.ndarray
    scale_: np.ndarray
    fit_seqn_digest: str
    n_fit: int
    schema_version: str = SCHEMA_VERSIONS["pat_preprocess"]
    input_rule: str = "primary_qc"
    params_digest: str = field(default="")

    def __post_init__(self):
        if not self.params_digest:
            self.params_digest = sha256_array(np.concatenate([self.mean_, self.scale_]).astype(np.float64))

    def transform(self, x_raw: np.ndarray) -> np.ndarray:
        x0 = pat_input(x_raw).astype(np.float64)
        return ((x0 - self.mean_) / self.scale_).astype(np.float32)

    def meta(self) -> dict:
        return {"fit_seqn_digest": self.fit_seqn_digest, "n_fit": self.n_fit, "schema_version": self.schema_version,
                "input_rule": self.input_rule, "params_digest": self.params_digest, "input_length": int(len(self.mean_))}


def fit_pat_preprocessor(x_raw: np.ndarray, fit_rows: np.ndarray, *, seqn: np.ndarray, input_rule: str = "primary_qc",
                         schema_version: str = SCHEMA_VERSIONS["pat_preprocess"]) -> PatPreprocessor:
    """Fit the column scaler on `x_raw[fit_rows]` only. `fit_rows` index the rows of `x_raw`; ids must be unique."""
    fit_rows = np.asarray(fit_rows)
    ids = np.asarray(seqn)[fit_rows]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("duplicate participant ids in PAT preprocessor fit rows")
    x0 = pat_input(x_raw[fit_rows]).astype(np.float64)
    mean = x0.mean(axis=0)
    var = x0.var(axis=0)
    scale = np.sqrt(var)
    scale[scale < 10 * np.finfo(np.float64).eps] = 1.0   # sklearn: zero-variance columns are left unscaled
    return PatPreprocessor(mean, scale, ids_digest(ids), len(fit_rows), schema_version, input_rule)


def fit_column_scaler(x: np.ndarray, fit_idx: np.ndarray | None = None):
    """sklearn StandardScaler on explicit rows (kept for tests / the tutorial reproduction)."""
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    sc.fit(x if fit_idx is None else x[fit_idx])
    return sc


def pat_scaled_input(x_raw: np.ndarray, fit_idx: np.ndarray | None = None):
    """Zero-fill + StandardScaler fitted on `fit_idx` rows. fit_idx=None fits on all rows: only for unit tests and
    whole-array diagnostics, never inside cross-validation (use `fit_pat_preprocessor` with a FitScope)."""
    x0 = pat_input(x_raw)
    sc = fit_column_scaler(x0, fit_idx)
    return sc.transform(x0).astype(np.float32), sc


# ------------------------------------------------------------------ hand-crafted features (WP3)
ACT_FEATURE_VERSION = SCHEMA_VERSIONS["actigraphy_features"]
HOURLY_MIN_MINUTES = 30
PROFILE_MIN_DAYS = 3
WINDOW_MIN_COVERAGE = 0.9
IS_MIN_DAYS, IS_MIN_HOURS, IS_MIN_DAYS_PER_HOUR = 4, 12, 3
IV_MIN_PAIRS = 48
SLEEP_WINDOW_START = 720
SLEEP_MIN_OBSERVED = 1080
SLEEP_MIN_WINDOWS = 3
MAINBOUT_MAX_GAP = 30
MAINBOUT_MIN_SLEEP = 180
SLEEP_BRIDGE_RULES = ("bridged", "strict")   # primary = bridged (assumption); strict = named sensitivity
STRICT_SUFFIX = "__strict"
MAINBOUT_COLUMNS = ["sleep_mainbout_mid_mean_min", "sleep_mainbout_mid_sd_min", "sleep_mainbout_R",
                    "sleep_mainbout_n_windows", "sleep_mainbout_span_min", "sleep_mainbout_sleep_min",
                    "sleep_mainbout_unknown_min", "sleep_mainbout_mid_sin", "sleep_mainbout_mid_cos"]

# Predictors entering models (all other columns are coverage/metadata or clock values in minutes).
ACT_PREDICTORS = ([f"hr{h:02d}_log1p_mims" for h in range(24)] +
                  ["mean_log1p_mims", "sd_log1p_mims", "frac_nonwear",
                   "M10_mims", "L5_mims", "RA_mims", "M10_start_sin", "M10_start_cos", "L5_start_sin", "L5_start_cos",
                   "IS_obs", "IV_obs", "evening_share_mims", "morning_share_mims",
                   "sleep_min_per_day", "sleep_centroid_sin", "sleep_centroid_cos", "sleep_centroid_sd_min",
                   "sleep_mainbout_mid_sin", "sleep_mainbout_mid_cos", "sleep_mainbout_mid_sd_min",
                   "sleep_mainbout_span_min"])
# Named sensitivity "strict_sleep_bridge": identical predictors except the main-bout features use the strict rule.
_MB_PRED = {"sleep_mainbout_mid_sin", "sleep_mainbout_mid_cos", "sleep_mainbout_mid_sd_min", "sleep_mainbout_span_min"}
ACT_FEATURE_SETS = {"primary": ACT_PREDICTORS,
                    "strict_sleep_bridge": [c + STRICT_SUFFIX if c in _MB_PRED else c for c in ACT_PREDICTORS]}


def _nanmean(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _nanstd(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(a, axis=axis)


def _circ_mean_minutes(mask_row: np.ndarray) -> float:
    """Circular mean clock time (minutes) of the True positions of a 1440-minute calendar-day mask."""
    idx = np.flatnonzero(mask_row)
    if idx.size == 0:
        return np.nan
    ang = idx / MIN_PER_DAY * 2 * np.pi
    return (np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) % (2 * np.pi)) / (2 * np.pi) * MIN_PER_DAY


def circular_summary(minutes) -> tuple[float, float, float]:
    """(circular mean clock minute, circular SD in minutes, resultant length R) of clock times; NaN if undefined."""
    a = np.asarray(minutes, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return np.nan, np.nan, np.nan
    z = np.exp(2j * np.pi * a / MIN_PER_DAY).mean()
    r = float(abs(z))
    if r < 1e-10:
        return np.nan, np.nan, r
    mean = float(np.angle(z) % (2 * np.pi) * MIN_PER_DAY / (2 * np.pi))
    sd = float(np.sqrt(-2 * np.log(min(r, 1.0))) * MIN_PER_DAY / (2 * np.pi))
    return mean, sd, r


def _sin_cos(minutes):
    ang = 2 * np.pi * np.asarray(minutes, float) / MIN_PER_DAY
    return np.sin(ang), np.cos(ang)


def _rhythm_windows(prof: np.ndarray, covered: np.ndarray, width: int):
    """Circular sliding windows over a 1440-minute profile. Returns (mean of covered values, coverage fraction)."""
    n = len(prof)
    val = np.where(covered, prof, 0.0)
    ext_v = np.concatenate([val, val[:, :width]], axis=1)
    ext_c = np.concatenate([covered, covered[:, :width]], axis=1).astype(np.float64)
    cv = np.cumsum(np.pad(ext_v, ((0, 0), (1, 0))), axis=1)
    cc = np.cumsum(np.pad(ext_c, ((0, 0), (1, 0))), axis=1)
    s = (cv[:, width:width + MIN_PER_DAY] - cv[:, :MIN_PER_DAY])
    c = (cc[:, width:width + MIN_PER_DAY] - cc[:, :MIN_PER_DAY])
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return mean, c / width


def _rhythm_features(xd: np.ndarray, vd: np.ndarray, day_ok: np.ndarray) -> dict:
    """M10/L5/RA on the RAW MIMS mean-day profile over valid days (coverage-aware, circular windows)."""
    n = len(xd)
    use = vd & day_ok[:, :, None]
    s = np.where(use, xd, 0.0).sum(axis=1, dtype=np.float64)
    c = use.sum(axis=1)
    covered = c >= PROFILE_MIN_DAYS
    prof = np.where(covered, s / np.maximum(c, 1), np.nan)
    out = {}
    for name, width, pick in (("M10", 600, np.nanargmax), ("L5", 300, np.nanargmin)):
        mean, cov = _rhythm_windows(prof, covered, width)
        cand = np.where(cov >= WINDOW_MIN_COVERAGE, mean, np.nan)
        ok = np.isfinite(cand).any(axis=1)
        best = np.zeros(n, int)
        if ok.any():
            best[ok] = pick(cand[ok], axis=1)
        val = np.where(ok, cand[np.arange(n), best], np.nan)
        start = np.where(ok, best.astype(float), np.nan)
        out[f"{name}_mims"] = val
        out[f"{name}_start_min"] = start
        out[f"{name}_coverage"] = np.where(ok, cov[np.arange(n), best], np.nan)
        out[f"{name}_n_candidate_windows"] = np.isfinite(cand).sum(axis=1)
        out[f"{name}_start_sin"], out[f"{name}_start_cos"] = _sin_cos(start)
    m10, l5 = out["M10_mims"], out["L5_mims"]
    den = m10 + l5
    with np.errstate(invalid="ignore", divide="ignore"):
        out["RA_mims"] = np.where(den > 0, (m10 - l5) / den, np.nan)
    out["profile_covered_minutes"] = covered.sum(axis=1)
    return out


def _hourly(xd: np.ndarray, vd: np.ndarray, day_ok: np.ndarray) -> np.ndarray:
    """z[i, d, h] = raw hourly MIMS mean when >= 30 valid minutes on a valid day; NaN otherwise."""
    n = len(xd)
    xh = np.where(vd, xd, 0.0).reshape(n, 7, 24, 60).sum(axis=3, dtype=np.float64)
    ch = vd.reshape(n, 7, 24, 60).sum(axis=3)
    z = np.where((ch >= HOURLY_MIN_MINUTES) & day_ok[:, :, None], xh / np.maximum(ch, 1), np.nan)
    return z


def interdaily_stability(z: np.ndarray, day_ok: np.ndarray) -> dict:
    """Observed-design IS = SSB/SST over observed hourly values (each observed hourly value weighted equally).

    Equals conventional IS on balanced complete data; bounded in [0,1]. NaN when < 4 valid days, < 12 clock hours
    with >= 3 observed days, or SST == 0."""
    obs = np.isfinite(z)
    N = obs.sum(axis=(1, 2))
    tot = np.where(obs, z, 0.0).sum(axis=(1, 2))
    mu = tot / np.maximum(N, 1)
    n_h = obs.sum(axis=1)                                  # (n, 24)
    mu_h = np.where(n_h > 0, np.where(obs, z, 0.0).sum(axis=1) / np.maximum(n_h, 1), 0.0)
    sst = np.where(obs, (z - mu[:, None, None]) ** 2, 0.0).sum(axis=(1, 2))
    ssb = (n_h * (mu_h - mu[:, None]) ** 2).sum(axis=1)
    hours_ok = (n_h >= IS_MIN_DAYS_PER_HOUR).sum(axis=1)
    days = day_ok.sum(axis=1)
    ok = (days >= IS_MIN_DAYS) & (hours_ok >= IS_MIN_HOURS) & (sst > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        is_obs = np.where(ok, ssb / np.where(sst > 0, sst, 1), np.nan)
    # balanced sensitivity: only valid days whose 24 hourly values are all observed
    complete = obs.all(axis=2) & day_ok
    zc = np.where(complete[:, :, None], z, np.nan)
    oc = np.isfinite(zc)
    Nc = oc.sum(axis=(1, 2))
    muc = np.where(oc, zc, 0.0).sum(axis=(1, 2)) / np.maximum(Nc, 1)
    muhc = np.where(oc, zc, 0.0).sum(axis=1) / np.maximum(oc.sum(axis=1), 1)
    sstc = np.where(oc, (zc - muc[:, None, None]) ** 2, 0.0).sum(axis=(1, 2))
    ssbc = (oc.sum(axis=1) * (muhc - muc[:, None]) ** 2).sum(axis=1)
    okc = (complete.sum(axis=1) >= IS_MIN_DAYS) & (sstc > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        is_bal = np.where(okc, ssbc / np.where(sstc > 0, sstc, 1), np.nan)
    return {"IS_obs": is_obs, "IS_balanced": is_bal, "IS_n_hourly_values": N, "IS_n_hours_ge3days": hours_ok,
            "IS_n_complete_days": complete.sum(axis=1), "_sst": sst, "_N": N}


def intradaily_variability(z: np.ndarray, sst: np.ndarray, N: np.ndarray) -> dict:
    """IV = mean over adjacent observed hour pairs (exactly 1 h apart, gaps never bridged, day boundaries included)
    of squared differences, divided by SST/N. Not bounded by 2. NaN with < 48 pairs or zero variance."""
    n = len(z)
    series = z.reshape(n, 7 * 24)
    d = np.diff(series, axis=1)
    pair = np.isfinite(d)
    n_pairs = pair.sum(axis=1)
    num = np.where(pair, d ** 2, 0.0).sum(axis=1) / np.maximum(n_pairs, 1)
    var = sst / np.maximum(N, 1)
    ok = (n_pairs >= IV_MIN_PAIRS) & (sst > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        iv = np.where(ok, num / np.where(var > 0, var, 1), np.nan)
    return {"IV_obs": iv, "IV_n_pairs": n_pairs}


def _main_bout(sleep: np.ndarray, valid: np.ndarray, wake: np.ndarray) -> tuple[float, float, float]:
    """Longest merged sleep span in one window: runs of valid sleep merged across gaps of <= 30 minutes whose every
    minute is bridgeable (`wake` AND `valid`); requires >= 180 sleep minutes; ties -> earliest onset.
    Returns (midpoint offset within window, span minutes, sleep minutes) or NaNs.
    `sleep_window_features` passes bridgeable = observed valid wake, plus (rule "bridged", primary) PAXPREDM-4 minutes
    with a clean QC flag. PAXPREDM 4 means the wear/sleep algorithm could NOT determine the state: bridging them is an
    explicit ASSUMPTION (short undetermined gaps inside a sleep period do not end it), not evidence of wear or sleep.
    Rule "strict" (named sensitivity, the specification's literal rule) bridges observed valid wake only. Under both
    rules non-wear, missing records and QC-flagged minutes are never bridged, and only PAXPREDM 2 counts as sleep."""
    idx = np.flatnonzero(sleep)
    if idx.size == 0:
        return np.nan, np.nan, np.nan
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    spans = []
    cur_s, cur_e = starts[0], ends[0]
    for s, e in zip(starts[1:], ends[1:]):
        gap = slice(cur_e + 1, s)
        gap_len = s - cur_e - 1
        if gap_len <= MAINBOUT_MAX_GAP and wake[gap].all() and valid[gap].all():
            cur_e = e
        else:
            spans.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    spans.append((cur_s, cur_e))
    best = None
    for s, e in spans:
        n_sleep = int(sleep[s:e + 1].sum())
        if n_sleep < MAINBOUT_MIN_SLEEP:
            continue
        length = e - s + 1
        if best is None or length > best[2]:
            best = (s, e, length, n_sleep)
    if best is None:
        return np.nan, np.nan, np.nan
    s, e, length, n_sleep = best
    return (s + e) / 2.0, float(length), float(n_sleep)


def sleep_window_features(x: np.ndarray, wear: np.ndarray, qc_valid: np.ndarray | None = None, *,
                          window_start_minute: int = SLEEP_WINDOW_START,
                          min_observed_minutes: int = SLEEP_MIN_OBSERVED, bridge_rule: str = "bridged") -> pd.DataFrame:
    """Sleep features from six complete observed noon-to-noon windows (days 2-8, no week wrapping).

    Sleep minute = PAXPREDM 2 with a valid signal (finite, >= 0) and, when supplied, QC clean (`qc_valid`, bool).
    A window is eligible with >= `min_observed_minutes` valid minutes. Features (all over eligible windows):
      sleep_min_per_day        mean sleep minutes per eligible window (absent data is never counted as wake/zero sleep)
      sleep_centroid_*         circular mean / circular SD of each window's all-sleep circular centroid (naps included)
      sleep_mainbout_*         circular mean / SD of the main-bout midpoint, mean span and sleep minutes of main bouts
                               (sleep runs merged across <= 30-min gaps of observed wake and, under bridge_rule
                               "bridged", QC-clean PAXPREDM-4 = algorithm-undetermined minutes; "strict" bridges
                               observed wake only; never across non-wear, missing or QC-flagged minutes)
      sleep_mainbout_unknown_min  mean PAXPREDM-4 minutes inside the main-bout spans (0 under "strict"); makes the
                               bridging assumption visible per participant (descriptive, not a predictor)
    Weekly timing requires >= 3 eligible windows with a defined value; circular SD = sqrt(-2 ln R) * 1440/(2 pi)."""
    n = len(x)
    valid = np.isfinite(x) & (np.nan_to_num(x, nan=-1) >= 0) & np.isin(wear, (1, 2))
    if qc_valid is not None:
        valid &= qc_valid
    sleep_all = valid & (wear == 2)
    wake_all = valid & (wear == 1)
    if bridge_rule not in SLEEP_BRIDGE_RULES:
        raise ValueError(f"bridge_rule must be one of {SLEEP_BRIDGE_RULES}")
    unknown_ok = (wear == 4) if qc_valid is None else ((wear == 4) & qc_valid)
    # see _main_bout: real PAXPREDM nights interleave sleep with code-4 (undetermined) minutes; bridging them is an assumption
    bridge_all = (wake_all | unknown_ok) if bridge_rule == "bridged" else wake_all
    n_win = (x.shape[1] - window_start_minute) // MIN_PER_DAY
    clock = (np.arange(MIN_PER_DAY) + window_start_minute) % MIN_PER_DAY
    ang = 2 * np.pi * clock / MIN_PER_DAY
    cos_c, sin_c = np.cos(ang), np.sin(ang)
    rows = []
    for i in range(n):
        cents, mids, spans, smins, unks, sleep_min, n_elig = [], [], [], [], [], [], 0
        for k in range(n_win):
            sl = slice(window_start_minute + k * MIN_PER_DAY, window_start_minute + (k + 1) * MIN_PER_DAY)
            v = valid[i, sl]
            if v.sum() < min_observed_minutes:
                continue
            n_elig += 1
            s = sleep_all[i, sl]
            sleep_min.append(int(s.sum()))
            if s.any():
                zc, zs = cos_c[s].mean(), sin_c[s].mean()
                cents.append(np.nan if np.hypot(zc, zs) < 1e-10 else (np.arctan2(zs, zc) % (2 * np.pi)) * MIN_PER_DAY / (2 * np.pi))
            br = bridge_all[i, sl]
            mid, span, smin = _main_bout(s, br | s, br)
            if np.isfinite(mid):
                mids.append((window_start_minute + mid) % MIN_PER_DAY)
                spans.append(span)
                smins.append(smin)
                b0 = int(round(mid - (span - 1) / 2))
                unks.append(int((wear[i, sl][b0:b0 + int(span)] == 4).sum()))
        c_mean, c_sd, c_r = circular_summary(cents) if np.isfinite(cents).sum() >= SLEEP_MIN_WINDOWS else (np.nan,) * 3
        m_mean, m_sd, m_r = circular_summary(mids) if len(mids) >= SLEEP_MIN_WINDOWS else (np.nan,) * 3
        rows.append({"sleep_n_eligible_windows": n_elig,
                     "sleep_min_per_day": float(np.mean(sleep_min)) if sleep_min else np.nan,
                     "sleep_centroid_mean_min": c_mean, "sleep_centroid_sd_min": c_sd, "sleep_centroid_R": c_r,
                     "sleep_centroid_n_windows": int(np.isfinite(cents).sum()),
                     "sleep_mainbout_mid_mean_min": m_mean, "sleep_mainbout_mid_sd_min": m_sd, "sleep_mainbout_R": m_r,
                     "sleep_mainbout_n_windows": len(mids),
                     "sleep_mainbout_span_min": float(np.mean(spans)) if len(mids) >= SLEEP_MIN_WINDOWS else np.nan,
                     "sleep_mainbout_sleep_min": float(np.mean(smins)) if len(mids) >= SLEEP_MIN_WINDOWS else np.nan,
                     "sleep_mainbout_unknown_min": float(np.mean(unks)) if len(mids) >= SLEEP_MIN_WINDOWS else np.nan})
    df = pd.DataFrame(rows)
    df["sleep_centroid_sin"], df["sleep_centroid_cos"] = _sin_cos(df.sleep_centroid_mean_min)
    df["sleep_mainbout_mid_sin"], df["sleep_mainbout_mid_cos"] = _sin_cos(df.sleep_mainbout_mid_mean_min)
    return df


def handcrafted_features(x: np.ndarray, wear: np.ndarray, seqn: np.ndarray, qc: np.ndarray | None = None,
                         min_day_minutes: int = 600) -> pd.DataFrame:
    """Participant-local deterministic actigraphy features (no cohort statistics), versioned `ACT_FEATURE_VERSION`.

    Valid minute: finite nonnegative MIMS, PAXPREDM in {1,2}, and QC == 0 when `qc` (uint8 0/1/255) is given
    (qc=None: caller supplies no QC information). Valid day: >= `min_day_minutes` valid minutes. Rhythm, hourly
    profile and level features use valid minutes on valid days only; sleep features use six noon-to-noon windows.
    Predictor columns are `ACT_PREDICTORS`; the others are coverage counts or clock values in minutes."""
    n = len(x)
    x = np.asarray(x)
    qc_ok = None if qc is None else (np.asarray(qc) == 0)
    valid = np.isfinite(x) & (np.nan_to_num(x, nan=-1) >= 0) & np.isin(wear, (1, 2))
    if qc_ok is not None:
        valid &= qc_ok
    xd = np.where(valid, x, np.nan).astype(np.float64).reshape(n, 7, MIN_PER_DAY)
    vd = valid.reshape(n, 7, MIN_PER_DAY)
    day_ok = vd.sum(axis=2) >= min_day_minutes
    use = vd & day_ok[:, :, None]
    L = np.where(use, np.log1p(np.where(use, xd, 0.0)), np.nan)
    feat: dict[str, np.ndarray] = {}
    hourly_log = _nanmean(L.reshape(n, 7, 24, 60), axis=(1, 3))
    for h in range(24):
        feat[f"hr{h:02d}_log1p_mims"] = hourly_log[:, h]
    feat["mean_log1p_mims"] = _nanmean(L, (1, 2))
    feat["sd_log1p_mims"] = _nanstd(L.reshape(n, -1), 1)
    feat["n_valid_days"] = day_ok.sum(axis=1)
    feat["valid_minutes_total"] = valid.sum(axis=1)
    feat["frac_nonwear"] = (wear == 3).mean(axis=1)
    feat["frac_unknown_wear"] = (wear == 4).mean(axis=1)
    feat["frac_qc_flagged"] = np.zeros(n) if qc is None else (np.asarray(qc) == 1).mean(axis=1)
    feat["frac_qc_unavailable"] = np.zeros(n) if qc is None else (np.asarray(qc) == 255).mean(axis=1)
    feat.update(_rhythm_features(xd, vd, day_ok))
    z = _hourly(xd, vd, day_ok)
    is_ = interdaily_stability(z, day_ok)
    feat.update({k: v for k, v in is_.items() if not k.startswith("_")})
    feat.update(intradaily_variability(z, is_["_sst"], is_["_N"]))
    prof_h = _nanmean(z, axis=1)                    # (n, 24) raw hourly mean-day profile
    tot = np.nansum(prof_h, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        complete_prof = np.isfinite(prof_h).all(axis=1) & (tot > 0)
        feat["evening_share_mims"] = np.where(complete_prof, np.nansum(prof_h[:, 18:24], axis=1) / tot, np.nan)
        feat["morning_share_mims"] = np.where(complete_prof, np.nansum(prof_h[:, 6:12], axis=1) / tot, np.nan)
    df = pd.DataFrame(feat, index=pd.Index(seqn, name="SEQN"))
    sl = sleep_window_features(x, wear, qc_ok, bridge_rule="bridged")
    sl.index = df.index
    st = sleep_window_features(x, wear, qc_ok, bridge_rule="strict")[MAINBOUT_COLUMNS]
    st.columns = [c + STRICT_SUFFIX for c in st.columns]
    st.index = df.index
    df = pd.concat([df, sl, st], axis=1)
    df.attrs["version"] = ACT_FEATURE_VERSION
    return df.replace([np.inf, -np.inf], np.nan)

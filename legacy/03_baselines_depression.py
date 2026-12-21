"""Baselines for PHQ-9 >= 10 depression on NHANES 2013-14 adults.

Feature sets: demo (age, sex) | demo+SES | actigraphy summaries | demo+actigraphy | demo+SES+actigraphy.
Models: L2 logistic regression, HistGradientBoosting. Repeated stratified 5-fold CV (AUROC, AUPRC).
Sensitivity: label built only from non-somatic PHQ-9 items (mood, anhedonia, guilt, concentration, SI),
so that sleep/fatigue/psychomotor items cannot leak the "easy" movement signal into the label.
Usage: python -I src/03_baselines_depression.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data_proc"

# ---------------- data ----------------
part = pd.read_csv(OUT / "participants_2013.csv")
z = np.load(OUT / "mims_2013.npz")
seqn, X, W = z["seqn"], z["x"], z["wear"]
n = len(seqn)
Xd = X.reshape(n, 7, 1440)
Wd = W.reshape(n, 7, 1440)

valid_min = (~np.isnan(Xd)).sum(axis=2)            # (n, 7)
n_valid_days = (valid_min >= 600).sum(axis=1)      # days with >= 10 h of valid wear


# ---------------- hand-crafted actigraphy features ----------------
def nanmean_safe(a, axis):
    with np.errstate(all="ignore"):
        return np.nanmean(a, axis=axis)


def circ_mean_minutes(mask_row):  # mask: (1440,) bool -> circular mean minute-of-day, NaN if none
    idx = np.flatnonzero(mask_row)
    if idx.size == 0:
        return np.nan
    ang = idx / 1440 * 2 * np.pi
    return (np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) % (2 * np.pi)) / (2 * np.pi) * 1440


L = np.log1p(Xd)                                   # log(1+MIMS), NaN preserved
feat = {}
hourly = nanmean_safe(L.reshape(n, 7, 24, 60), axis=(1, 3))      # (n, 24) average profile
for h in range(24):
    feat[f"hr{h:02d}"] = hourly[:, h]
feat["mean_log"] = nanmean_safe(L, (1, 2))
feat["sd_log"] = np.nanstd(L.reshape(n, -1), axis=1)
feat["nonwear_frac"] = np.isnan(Xd).mean(axis=(1, 2))
sleep = (Wd == 2)
feat["sleep_min_per_day"] = sleep.sum(axis=2).mean(axis=1)
mid = np.array([[circ_mean_minutes(sleep[i, d]) for d in range(7)] for i in range(n)])
feat["sleep_mid_mean"] = nanmean_safe(mid, 1)
feat["sleep_mid_sd"] = np.nanstd(mid, axis=1)
prof = nanmean_safe(L, 1)                                          # (n, 1440) mean day profile
# M10 / L5 (most active 10 h / least active 5 h of the mean profile), relative amplitude
c = np.nan_to_num(prof, nan=np.nanmean(prof))
ext = np.concatenate([c, c], axis=1)
cs = np.cumsum(np.pad(ext, ((0, 0), (1, 0))), axis=1)
m10 = (cs[:, 600:600 + 1440] - cs[:, :1440]) / 600
l5 = (cs[:, 300:300 + 1440] - cs[:, :1440]) / 300
feat["M10"], feat["L5"] = m10.max(axis=1), l5.min(axis=1)
feat["RA"] = (feat["M10"] - feat["L5"]) / (feat["M10"] + feat["L5"] + 1e-6)
feat["M10_start"] = m10.argmax(axis=1)
feat["L5_start"] = l5.argmin(axis=1)
# interdaily stability / intradaily variability on hourly means
hr_series = nanmean_safe(L.reshape(n, 7 * 24, 60), axis=2)         # (n, 168)
mu = np.nanmean(hr_series, axis=1, keepdims=True)
with np.errstate(all="ignore"):
    var_tot = np.nanvar(hr_series, axis=1)
    feat["IS"] = np.nanvar(hourly, axis=1) / var_tot
    d1 = np.diff(hr_series, axis=1)
    feat["IV"] = np.nanmean(d1 ** 2, axis=1) / var_tot
# weekday vs weekend (PAXDAYM 2..8; weekday indices unknown without PAXDAYWM -> skipped on purpose)
F = pd.DataFrame(feat)
F.insert(0, "SEQN", seqn)
F["n_valid_days"] = n_valid_days

# ---------------- cohort ----------------
df = part.merge(F, on="SEQN", how="inner")
df = df[(df.RIDAGEYR >= 18) & df.phq9.notna() & (df.n_valid_days >= 4)].copy()
df["male"] = (df.RIAGENDR == 1).astype(float)
df["age"] = df.RIDAGEYR
# non-somatic sensitivity label: choose threshold on the 5-item score whose prevalence is closest to PHQ>=10
ns = df.phq9_no_somatic
thr = min(range(1, 12), key=lambda t: abs((ns >= t).mean() - df.dep_phq10.mean()))
df["dep_nonsomatic"] = (ns >= thr).astype(float)
print(f"cohort: {len(df)} adults | PHQ>=10 prevalence {df.dep_phq10.mean():.3f} (n={int(df.dep_phq10.sum())})"
      f" | non-somatic threshold {thr} -> prevalence {df.dep_nonsomatic.mean():.3f}")

DEMO = ["age", "male"]
SES = ["INDFMPIR", "DMDEDUC2"]
ACT = [c for c in F.columns if c not in ("SEQN", "n_valid_days")]
sets = {
    "age+sex": DEMO,
    "age+sex+SES": DEMO + SES,
    "actigraphy only": ACT,
    "age+sex+actigraphy": DEMO + ACT,
    "age+sex+SES+actigraphy": DEMO + SES + ACT,
}
models = {
    "LogReg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(C=0.05, max_iter=2000)),
    "HistGB": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                             l2_regularization=1.0, random_state=0),
}


def cv_scores(cols, model, label):
    y = df[label].to_numpy()
    Xm = df[cols].to_numpy(dtype=float)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    roc, ap = [], []
    for tr, te in cv.split(Xm, y):
        m = clone(model).fit(Xm[tr], y[tr])
        p = m.predict_proba(Xm[te])[:, 1]
        roc.append(roc_auc_score(y[te], p)); ap.append(average_precision_score(y[te], p))
    return np.mean(roc), np.std(roc) / np.sqrt(len(roc)) * 0 + np.std(roc), np.mean(ap)


rows = []
for label in ["dep_phq10", "dep_nonsomatic"]:
    for sname, cols in sets.items():
        for mname, model in models.items():
            r, sd, ap = cv_scores(cols, model, label)
            rows.append(dict(label=label, features=sname, model=mname, AUROC=r, fold_sd=sd, AUPRC=ap))
res = pd.DataFrame(rows)
res["chance_AUPRC"] = res.label.map({l: df[l].mean() for l in ["dep_phq10", "dep_nonsomatic"]})
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
res.to_csv(OUT / "baseline_results.csv", index=False)
df.to_csv(OUT / "cohort_depression.csv", index=False)

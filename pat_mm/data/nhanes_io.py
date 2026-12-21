"""Reading and downloading NHANES 2013-14 SAS transport (.xpt) files.

Pitfall handled here: SAS XPORT stores a true 0 as ~5.4e-79 (IBM-float "zero"). Left unfixed, `x == 0` or
`isin([0,1,2,3])` silently drops every zero (this once made every PHQ-9 respondent look depressed).
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import requests

from ..paths import NHANES_RAW

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles"
SPECIAL_URLS = {  # files that live outside the 2013 folder
    "RXQ_DRUG": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1988/DataFiles/RXQ_DRUG.xpt",
}
XPT_MAGIC = b"HEADER RECORD"


def snap_zeros(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes("number").columns
    if len(num):
        vals = df[num]
        df[num] = vals.where(vals.abs() > 1e-60, 0.0).where(vals.notna())
    return df


def xpt_path(name: str, root: Path | None = None) -> Path:
    return (root or NHANES_RAW) / f"{name}.xpt"


def read_xpt(name: str, root: Path | None = None) -> pd.DataFrame:
    df = pd.read_sas(xpt_path(name, root), format="xport", encoding="latin-1")
    df = snap_zeros(df)
    if "SEQN" in df.columns:
        df["SEQN"] = df["SEQN"].astype(int)
    return df


def download_xpt(name: str, root: Path | None = None, force: bool = False, timeout: int = 180) -> Path:
    """Download one file; validates the XPORT header (the CDC returns an HTML 404 page with HTTP 200 sometimes)."""
    dest = xpt_path(name, root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.read_bytes()[:20].find(XPT_MAGIC) >= 0:
        return dest
    url = SPECIAL_URLS.get(name, f"{BASE}/{name}.xpt")
    r = requests.get(url, timeout=timeout)
    if r.status_code != 200 or XPT_MAGIC not in r.content[:40]:
        raise RuntimeError(f"{name}: not a valid XPT at {url} (status {r.status_code}, {len(r.content)} bytes)")
    dest.write_bytes(r.content)
    return dest


def load_files(names: list[str], root: Path | None = None) -> dict[str, pd.DataFrame]:
    return {n: read_xpt(n, root) for n in sorted(set(names))}

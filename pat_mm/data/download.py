"""Download everything the project needs (idempotent). Run via scripts/00_download_all.py."""
from __future__ import annotations
import re
from pathlib import Path
import requests

from ..config import load_features
from ..paths import PHYSIONET_RAW, WEIGHTS, ensure_dirs
from .nhanes_io import download_xpt

PHYSIONET_BASE = "https://physionet.org/files/minute-level-step-count-nhanes/1.0.2"
PHYSIONET_FILES = ["subject-info.csv", "csv/nhanes_1440_PAXMTSM.csv.xz", "csv/nhanes_1440_PAXPREDM.csv.xz"]
PHYSIONET_QC_FILE = "csv/nhanes_1440_PAXFLGSM.csv.xz"   # minute QC flags: TRUE = any flag, FALSE = none, NA = no data
PAT_README = "https://raw.githubusercontent.com/njacobsonlab/Pretrained-Actigraphy-Transformer/main/README.md"
H5_MAGIC = b"\x89HDF"


def required_nhanes_files(feat_cfg: dict | None = None) -> list[str]:
    feat_cfg = feat_cfg or load_features()
    files = set(feat_cfg.get("files_extra", []))
    for b in feat_cfg["blocks"].values():
        for v in b["vars"]:
            if "file" in v:
                files.add(v["file"])
    # files read by derived variables (see features.py DERIVED_FILES)
    from .features import DERIVED_FILES
    for b in feat_cfg["blocks"].values():
        for v in b["vars"]:
            if "fn" in v:
                files.update(DERIVED_FILES.get(v["fn"], []))
    return sorted(files)


def download_nhanes(force: bool = False, log=print) -> list[str]:
    ensure_dirs()
    names = required_nhanes_files()
    for n in names:
        try:
            download_xpt(n, force=force)
        except Exception as e:  # keep going, report at the end
            log(f"  FAILED {n}: {e}")
            raise
    log(f"NHANES: {len(names)} files present")
    return names


def _stream(url: str, dest: Path, force: bool, log) -> Path:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"  downloading {dest.name} ...")
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return dest


def download_physionet(force: bool = False, log=print) -> list[Path]:
    ensure_dirs()
    out = []
    for rel in PHYSIONET_FILES:
        out.append(_stream(f"{PHYSIONET_BASE}/{rel}", PHYSIONET_RAW / Path(rel).name, force, log))
    return out


def download_physionet_qc(force: bool = False, log=print) -> Path:
    """Fetch only the minute-level QC flag file (0.9 MB) and validate its layout without touching MIMS/wear files."""
    import lzma
    ensure_dirs()
    dest = _stream(f"{PHYSIONET_BASE}/{PHYSIONET_QC_FILE}", PHYSIONET_RAW / Path(PHYSIONET_QC_FILE).name, force, log)
    with lzma.open(dest, "rt") as f:
        header = f.readline().strip().split(",")
        first = f.readline().strip().split(",")
    need = {"SEQN", "PAXDAYM", "PAXDAYWM", "min_0001", "min_1440"}
    if not need <= set(h.strip('"') for h in header):
        dest.unlink()
        raise RuntimeError(f"{dest.name}: unexpected header {header[:6]}...")
    vals = {v.strip('"') for v in first[len(header) - 1440:]}
    if not vals <= {"TRUE", "FALSE", "NA", ""}:
        raise RuntimeError(f"{dest.name}: unexpected minute values {sorted(vals)[:5]}")
    log(f"QC flags: {dest} ({dest.stat().st_size/1e6:.1f} MB) validated")
    return dest


def pat_weight_links(weight_set: str = "21k") -> dict[str, str]:
    """Parse the PAT README for Dropbox links, e.g. {'S': url, 'M': url, 'L': url} for the 21k (2013-14-free) set."""
    md = requests.get(PAT_README, timeout=60).text
    links = {}
    for m in re.finditer(r"\((https://www\.dropbox\.com/[^)\s]*PAT-([LMS])_" + weight_set + r"_weights\.h5[^)\s]*)\)", md):
        links[m.group(2)] = m.group(1)
    return links


def download_pat_weights(sizes=("S", "M", "L"), weight_set: str = "21k", force: bool = False, log=print) -> dict[str, Path]:
    ensure_dirs()
    links = pat_weight_links(weight_set)
    out = {}
    for s in sizes:
        if s not in links:
            raise RuntimeError(f"no {weight_set} link for PAT-{s} found in README")
        dest = WEIGHTS / f"PAT-{s}_{weight_set}_weights.h5"
        _stream(links[s], dest, force, log)
        if dest.read_bytes()[:4] != H5_MAGIC:
            dest.unlink()
            raise RuntimeError(f"{dest.name}: not an HDF5 file (bad link?)")
        out[s] = dest
    return out

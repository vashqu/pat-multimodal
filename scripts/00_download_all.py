"""Download NHANES 2013-14 files, PhysioNet minute-level actigraphy (+ minute QC flags), and PAT 21k weights (idempotent).

  --only-qc          fetch/validate only the PhysioNet minute QC flags (PAXFLGSM), nothing else
  --skip-physionet   skip the large MIMS/wear files (QC flags are still fetched)
"""
import argparse
from pat_mm.data import download

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
ap.add_argument("--skip-physionet", action="store_true", help="266 MB; skip if data_proc/mims_2013.npz already exists")
ap.add_argument("--only-qc", action="store_true", help="only download/validate the minute QC flag file")
a = ap.parse_args()
if a.only_qc:
    print(download.download_physionet_qc(force=a.force))
    raise SystemExit(0)
download.download_nhanes(force=a.force)
if not a.skip_physionet:
    download.download_physionet(force=a.force)
download.download_physionet_qc(force=a.force)
paths = download.download_pat_weights(force=a.force)
print({k: str(v) for k, v in paths.items()})

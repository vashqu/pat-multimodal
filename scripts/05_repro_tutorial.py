"""Pipeline check: reproduce the tutorial's benzodiazepine demo (reported test AUC 0.69, PAT-L, 3-day input)."""
import argparse, json
from pat_mm.repro import run_repro

ap = argparse.ArgumentParser()
ap.add_argument("--size", default="L"); ap.add_argument("--epochs", type=int, default=150)
ap.add_argument("--lr", type=float, default=1e-6); ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--minutes", type=int, default=4325, help="0 = full week"); ap.add_argument("--n-test", type=int, default=None)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
print(json.dumps(run_repro(a.size, a.minutes or None, a.epochs, a.lr, a.batch, a.seed, a.n_test), indent=2))

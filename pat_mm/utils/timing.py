"""Wall-clock stage timing with an append-only JSONL log."""
from __future__ import annotations
import json
import time
from contextlib import contextmanager
from pathlib import Path


class StageTimer:
    """Usage: with timer.stage("embed", size="S"): ...  -> {"stage","seconds",...} appended to jsonl."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.records: list[dict] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, rec: dict) -> None:
        self.records.append(rec)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")

    @contextmanager
    def stage(self, name: str, **meta):
        t0 = time.perf_counter()
        rec = {"stage": name, "start": time.time(), **meta}
        try:
            yield rec
        finally:
            rec["seconds"] = round(time.perf_counter() - t0, 3)
            self.records.append(rec)
            if self.path:
                with open(self.path, "a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")


def fmt_seconds(s: float) -> str:
    s = float(s)
    if s < 120:
        return f"{s:.1f}s"
    if s < 7200:
        return f"{s/60:.1f}min"
    return f"{s/3600:.2f}h"

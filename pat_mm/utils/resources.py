"""Background resource monitor for the M3: CPU, process RSS, memory pressure, swap, thermal, power.

Writes a CSV (one row per `interval` seconds) and supports `span()` summaries so each job can record
its own peak memory / mean CPU. No sudo needed: thermal state comes from `pmset -g therm`.
"""
from __future__ import annotations
import csv
import os
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import psutil

_COLS = ["t", "iso", "cpu_pct", "proc_rss_mb", "tree_rss_mb", "sys_mem_used_pct", "sys_avail_gb",
         "swap_used_gb", "load1", "cpu_speed_limit", "on_ac", "mark", "telemetry_status"]


def _probe(fn, status: list[str], name: str):
    """Best-effort OS telemetry: denied/unavailable statistics become None (never a fabricated 0) plus a status note."""
    try:
        return fn()
    except Exception as e:  # PermissionError/OSError in sandboxes, psutil.Error, NotImplementedError ...
        status.append(f"{name}:{type(e).__name__}")
        return None


def swap_used_gb() -> float | None:
    """Swap in use (GB) or None when the OS denies the query."""
    try:
        return psutil.swap_memory().used / 1e9
    except Exception:
        return None


def sys_available_gb() -> float | None:
    try:
        return psutil.virtual_memory().available / 1e9
    except Exception:
        return None


def _finite(values):
    return [v for v in values if v is not None and v == v]


def _pmset(args: list[str]) -> str:
    try:
        return subprocess.run(["pmset", *args], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return ""


def thermal_speed_limit() -> float | None:
    """100 = not throttled. Returns None if unavailable."""
    out = _pmset(["-g", "therm"])
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
    if m:
        return float(m.group(1))
    if "No CPU power status has been recorded" in out:
        return 100.0  # macOS prints this when it has never throttled the CPU
    return None


def on_ac_power() -> bool | None:
    out = _pmset(["-g", "batt"])
    if not out:
        return None
    return "AC Power" in out


@dataclass
class SpanStats:
    label: str
    seconds: float = 0.0
    peak_tree_rss_mb: float | None = None
    mean_cpu_pct: float | None = None
    peak_swap_gb: float | None = None          # None = swap statistics unavailable (never reported as 0)
    swap_growth_gb: float | None = None
    min_sys_avail_gb: float | None = None
    min_cpu_speed_limit: float | None = None
    n_samples: int = 0
    telemetry_status: str = "ok"

    def as_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


class ResourceMonitor:
    def __init__(self, path: str | Path | None = None, interval: float = 5.0, thermal_every: float = 30.0,
                 extra_pids: list[int] | None = None):
        self.path = Path(path) if path else None
        self.interval = interval
        self.thermal_every = thermal_every
        self.extra_pids = list(extra_pids or [])
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._mark = ""
        self._proc = psutil.Process(os.getpid())
        self._last_thermal = (0.0, None, None)
        self._lock = threading.Lock()

    # ---- lifecycle
    def start(self) -> "ResourceMonitor":
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            new = not self.path.exists()
            self._fh = open(self.path, "a", newline="")
            self._w = csv.DictWriter(self._fh, fieldnames=_COLS)
            if new:
                self._w.writeheader()
        psutil.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval + 2)
        if self.path and not self._fh.closed:
            self._fh.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()

    # ---- sampling
    def _tree_rss_mb(self) -> tuple[float, float]:
        own = self._proc.memory_info().rss / 1e6
        total = own
        try:
            for c in self._proc.children(recursive=True):
                total += c.memory_info().rss / 1e6
        except psutil.Error:
            pass
        for pid in self.extra_pids:
            try:
                p = psutil.Process(pid)
                total += p.memory_info().rss / 1e6
                total += sum(c.memory_info().rss for c in p.children(recursive=True)) / 1e6
            except psutil.Error:
                pass
        return own, total

    def _sample(self) -> dict:
        now = time.time()
        if now - self._last_thermal[0] > self.thermal_every:
            self._last_thermal = (now, thermal_speed_limit(), on_ac_power())
        status: list[str] = []
        vm = _probe(psutil.virtual_memory, status, "virtual_memory")
        sw = _probe(psutil.swap_memory, status, "swap_memory")
        rss = _probe(self._tree_rss_mb, status, "rss")
        cpu = _probe(lambda: psutil.cpu_percent(interval=None), status, "cpu_percent")
        load = _probe(lambda: os.getloadavg()[0], status, "loadavg")
        r = lambda v, k: None if v is None else round(v, k)
        s = {"t": now, "iso": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
             "cpu_pct": cpu, "proc_rss_mb": r(rss[0], 1) if rss else None,
             "tree_rss_mb": r(rss[1], 1) if rss else None, "sys_mem_used_pct": getattr(vm, "percent", None),
             "sys_avail_gb": r(vm.available / 1e9, 2) if vm is not None else None,
             "swap_used_gb": r(sw.used / 1e9, 2) if sw is not None else None,
             "load1": r(load, 2), "cpu_speed_limit": self._last_thermal[1],
             "on_ac": self._last_thermal[2], "mark": self._mark,
             "telemetry_status": "ok" if not status else ";".join(status)}
        return s

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                s = self._sample()
            except Exception as e:  # a monitoring failure must never kill the run or empty the sample buffer
                s = {k: None for k in _COLS}
                s.update(t=time.time(), mark=self._mark, telemetry_status=f"sample_failed:{type(e).__name__}")
            with self._lock:
                self.samples.append(s)
            if self.path:
                try:
                    self._w.writerow(s)
                    self._fh.flush()
                except Exception:
                    pass
            self._stop.wait(self.interval)

    # ---- API
    def mark(self, label: str) -> None:
        self._mark = label

    def latest(self) -> dict:
        with self._lock:
            if self.samples:
                return dict(self.samples[-1])
        try:
            return self._sample()
        except Exception as e:
            return {k: None for k in _COLS} | {"telemetry_status": f"sample_failed:{type(e).__name__}"}

    @contextmanager
    def span(self, label: str):
        self.mark(label)
        t0 = time.time()
        stats = SpanStats(label)
        try:
            yield stats
        finally:
            t1 = time.time()
            self._sample_now_into_buffer()
            with self._lock:
                rows = [s for s in self.samples if t0 - 1e-6 <= s["t"] <= t1 + 1e-6]
            stats.seconds = t1 - t0
            stats.n_samples = len(rows)
            if rows:
                rss = _finite(r.get("tree_rss_mb") for r in rows)
                cpu = _finite(r.get("cpu_pct") for r in rows)
                swap = _finite(r.get("swap_used_gb") for r in rows)
                avail = _finite(r.get("sys_avail_gb") for r in rows)
                lims = _finite(r.get("cpu_speed_limit") for r in rows)
                stats.peak_tree_rss_mb = max(rss) if rss else None
                stats.mean_cpu_pct = sum(cpu) / len(cpu) if cpu else None
                stats.peak_swap_gb = max(swap) if swap else None
                stats.swap_growth_gb = (max(swap) - swap[0]) if swap else None
                stats.min_sys_avail_gb = min(avail) if avail else None
                stats.min_cpu_speed_limit = min(lims) if lims else None
                bad = sorted({r.get("telemetry_status") for r in rows if r.get("telemetry_status") not in (None, "ok")})
                stats.telemetry_status = "ok" if not bad else "partial:" + "|".join(bad)
            self.mark("")

    def _sample_now_into_buffer(self) -> None:
        try:
            s = self._sample()
        except Exception as e:
            s = {k: None for k in _COLS} | {"t": time.time(), "telemetry_status": f"sample_failed:{type(e).__name__}"}
        with self._lock:
            self.samples.append(s)

    def to_frame(self):
        import pandas as pd
        with self._lock:
            return pd.DataFrame(self.samples)

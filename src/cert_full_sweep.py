"""
Resume the full-population analysis after a dropped session.  Needs only what is already saved on Drive:
results_v2_daily.parquet (from stage_analysis) and the small answers archive (about 1 MB) for the insider labels.
Runs the parameter sweep, then the incident and per-scenario analysis, and writes into cert_work_full.

Usage in Colab (after drive.mount and sys.path.insert(0, PROJECT)):
  import cert_full_sweep as fs; out = fs.run(n_random=60)
"""
from __future__ import annotations
import os, subprocess
import pandas as pd

PROJECT = "/content/drive/MyDrive/My Master's Final Project"
WORK_FULL = os.path.join(PROJECT, "cert_work_full")
LOCAL = "/content/cert"


def _insiders(project: str, local: str):
    import cert_pipeline as cp
    if not os.path.exists(os.path.join(local, "answers", "insiders.csv")):
        os.makedirs(local, exist_ok=True)
        raw = next(os.path.join(project, d) for d in os.listdir(project) if d.lower() == "raw")
        subprocess.run(f'cd "{local}" && tar -xjf "{raw}/answers.tar.bz2"', shell=True, check=True)
    return cp.load_insiders(local)


def run(n_random: int = 60, project: str = PROJECT, work: str = WORK_FULL, local: str = LOCAL):
    import cert_sweep as sw, cert_incidents as ci
    res = pd.read_parquet(os.path.join(work, "results_v2_daily.parquet"))
    ins = _insiders(project, local)
    print("user-days:", len(res), "| users:", res["user"].nunique(), "| insiders:", len(ins), flush=True)
    out = sw.run_sweep(res, work, n_random=n_random)
    print(out["summary"].T.to_string(), flush=True)
    print(out["chosen"].to_string(), flush=True)
    s, b = ci.run_all(res, ins, work)
    print(s.T.to_string()); print(b.to_string())
    return {"sweep": out, "incident": s, "scenario": b}

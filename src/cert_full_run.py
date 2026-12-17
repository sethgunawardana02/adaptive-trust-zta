"""
Full-population run (all 1000 users) in three restartable stages.  Each stage skips itself if its output
already exists, so a dropped Colab session only costs the stage that was running.

  stage_extract()   copy the raw archives from Drive to Colab's disk and unpack them (about 15-30 min)
  stage_features()  hourly features for ALL users, saved to Drive as hourly_features_full.parquet (long)
  stage_analysis()  signal, both engines, repeated seeds, sweep, incident and per-scenario analysis;
                    everything is written to Drive/cert_work_full so the 270-user results stay untouched

Usage in Colab (after drive.mount and sys.path.insert(0, PROJECT)):
  import cert_full_run as fr; fr.stage_extract(); fr.stage_features(); out = fr.stage_analysis()
"""
from __future__ import annotations
import glob, os, shutil, subprocess
import pandas as pd

PROJECT = "/content/drive/MyDrive/My Master's Final Project"
LOCAL = "/content/cert"
WORK_FULL = os.path.join(PROJECT, "cert_work_full")


def _run(cmd: str):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def stage_extract(project: str = PROJECT, local: str = LOCAL):
    os.makedirs(local, exist_ok=True)
    if glob.glob(os.path.join(local, "**", "http.csv"), recursive=True) and os.path.exists(os.path.join(local, "answers", "insiders.csv")):
        print("already extracted"); return
    raw = next(os.path.join(project, d) for d in os.listdir(project) if d.lower() == "raw")
    for f in ("answers.tar.bz2", "r4.2.tar.bz2"):
        if not os.path.exists(os.path.join(local, f)):
            shutil.copy(os.path.join(raw, f), os.path.join(local, f))
    comp = "-I pbzip2" if shutil.which("pbzip2") else ("-I lbzip2" if shutil.which("lbzip2") else "-j")
    _run(f"cd {local} && tar {comp} -xf answers.tar.bz2")
    _run(f"cd {local} && tar {comp} -xf r4.2.tar.bz2")
    print("extracted:", os.listdir(local))


def _paths(local: str):
    data = os.path.dirname(glob.glob(os.path.join(local, "**", "logon.csv"), recursive=True)[0])
    return data, local


def stage_features(project: str = PROJECT, local: str = LOCAL, work: str = WORK_FULL):
    import cert_pipeline as cp
    os.makedirs(work, exist_ok=True)
    out = os.path.join(work, "hourly_features_full.parquet")
    if os.path.exists(out):
        print("features already built"); return pd.read_parquet(out)
    data, ans = _paths(local)
    users = pd.read_csv(os.path.join(data, "logon.csv"), usecols=["user"])["user"].unique().tolist()
    print(len(users), "users; building features (reads http.csv in chunks)", flush=True)
    feats = cp.build_hourly_features(data, users)
    feats.to_parquet(out)
    print("saved", feats.shape)
    return feats


def stage_analysis(project: str = PROJECT, local: str = LOCAL, work: str = WORK_FULL,
                   n_random: int = 150, n_seeds: int = 8, boot: int = 200):
    import cert_pipeline as cp, cert_pipeline_v2 as v2, cert_analysis as an, cert_sweep as sw, cert_incidents as ci
    os.makedirs(work, exist_ok=True)
    feats = pd.read_parquet(os.path.join(work, "hourly_features_full.parquet"))
    _, ans = _paths(local)
    ins = cp.load_insiders(ans)
    print("insiders:", len(ins), "| users in features:", feats["user"].nunique(), flush=True)

    res, metrics = v2.run_experiment(feats, ins, work)
    print(metrics.round(3).to_string(), flush=True)

    runs = an.repeat_seeds(feats, ins, range(n_seeds), None, work)
    g, paired = an.summarise_seeds(runs)
    paired.to_csv(os.path.join(work, "paired_differences.csv"))
    print(paired.to_string(), flush=True)
    ci_tab = an.bootstrap_ci(res, boot)
    ci_tab.to_csv(os.path.join(work, "bootstrap_ci.csv"))
    print(ci_tab.to_string(), flush=True)

    out = sw.run_sweep(res, work, n_random=n_random)
    print(out["summary"].T.to_string(), flush=True)
    print(out["chosen"].to_string(), flush=True)

    s, b = ci.run_all(res, ins, work)
    print(s.T.to_string()); print(b.to_string())
    return {"res": res, "metrics": metrics, "paired": paired, "ci": ci_tab, "sweep": out, "incident": s, "scenario": b}

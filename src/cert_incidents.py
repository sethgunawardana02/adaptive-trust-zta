"""
Incident-level and per-scenario analysis (POST HOC: chosen after seeing the day-level sweep results,
so the dissertation must say so and report the day-level results next to these).

An INCIDENT is a run of consecutive alarm days for one user (alarm = contain or lockout).
It models the number of cases an analyst opens, rather than the number of alarm days.

Incident precision comes in three forms because the lenient one is biased towards long incidents:
  lenient   : share of incidents that contain at least one malicious day
  strict    : share of incidents that START inside a user's labelled attack window
  day-level : share of all incident days that are malicious

Four systems are compared on TEST users of each split, using the configurations chosen on the TUNING users
(sweep_chosen.csv): static with published thresholds, static tuned, adaptive default, adaptive tuned.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import cert_pipeline_v2 as v2
import cert_sweep as sw
from adaptive_trust import TrustConfig, Decision, StaticBaselineEngine

ALARM = {"contain", "lockout"}


def run_frame(df: pd.DataFrame, cfg: TrustConfig, reentry: float) -> pd.DataFrame:
    out = []
    for u, sub in df.sort_values(["user", "day"]).groupby("user", sort=False):
        a_eng, s_eng = v2.ReentrantAdaptiveEngine(cfg), StaticBaselineEngine(cfg)
        a_d, s_d = [], []
        for s in sub["s"].to_numpy():
            ra = a_eng.step(s)
            a_d.append(ra.decision.value); s_d.append(s_eng.step(s).decision.value)
            if ra.decision == Decision.LOCKOUT:
                a_eng.reenter(reentry)
        o = sub.copy(); o["a_dec"], o["s_dec"] = a_d, s_d
        out.append(o)
    return pd.concat(out, ignore_index=True)


def _windows(frame: pd.DataFrame) -> dict:
    m = frame[frame["malicious"] == 1].groupby("user")["day"].agg(["min", "max"])
    return {u: (r["min"], r["max"]) for u, r in m.iterrows()}


def incident_table(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    win = _windows(frame)
    rows = []
    for u, sub in frame.sort_values(["user", "day"]).groupby("user", sort=False):
        a = sub[col].isin(ALARM).to_numpy()
        days, mal = sub["day"].to_numpy(), sub["malicious"].to_numpy()
        i, n = 0, len(a)
        while i < n:
            if not a[i]:
                i += 1; continue
            j = i
            while j + 1 < n and a[j + 1]:
                j += 1
            w = win.get(u)
            start = pd.Timestamp(days[i])
            rows.append({"user": u, "insider": int(sub["insider"].iat[0]), "start": start,
                         "length": j - i + 1, "mal_days": int(mal[i:j + 1].sum()),
                         "starts_in_window": bool(w and w[0] <= start <= w[1])})
            i = j + 1
    return pd.DataFrame(rows, columns=["user", "insider", "start", "length", "mal_days", "starts_in_window"])


def incident_metrics(frame: pd.DataFrame, col: str) -> dict:
    inc = incident_table(frame, col)
    nd = int((frame["insider"] == 0).sum())
    ins_users = frame.loc[frame["insider"] == 1, "user"].nunique()
    win = _windows(frame)
    caught = 0
    for u, (lo, hi) in win.items():
        sub = frame[(frame["user"] == u) & (frame["day"] >= lo) & (frame["day"] <= hi)]
        caught += int(sub[col].isin(ALARM).any())
    tot = max(1, len(inc))
    return {"incidents_per_1000_normal_days": 1000 * int((inc["insider"] == 0).sum()) / max(1, nd),
            "incidents_total": len(inc),
            "median_incident_length_days": float(inc["length"].median()) if len(inc) else float("nan"),
            "precision_lenient": float((inc["mal_days"] > 0).mean()) if len(inc) else float("nan"),
            "precision_strict_start_in_window": float(inc["starts_in_window"].mean()) if len(inc) else float("nan"),
            "precision_day_level": float(inc["mal_days"].sum() / max(1, inc["length"].sum())),
            "insiders_caught": caught, "insiders_total": len(win)}


def insider_rows(frame: pd.DataFrame, col: str, insiders: pd.DataFrame) -> pd.DataFrame:
    scen = insiders.drop_duplicates("user").set_index("user")["scenario"].to_dict()
    rows = []
    for u, (lo, hi) in _windows(frame).items():
        sub = frame[(frame["user"] == u) & (frame["day"] >= lo) & (frame["day"] <= hi)]
        hit = sub[sub[col].isin(ALARM)]
        rows.append({"user": u, "scenario": scen.get(u), "window_days": len(sub),
                     "caught": int(len(hit) > 0),
                     "share_attack_days_alarmed": len(hit) / max(1, len(sub)),
                     "days_to_first_alarm": float((hit["day"].min() - lo).days) if len(hit) else np.nan})
    return pd.DataFrame(rows)


def run_all(res: pd.DataFrame, insiders: pd.DataFrame, work_dir: str, split_seeds=(0, 1, 2)):
    base = res[["user", "day", "s", "insider", "malicious"]].copy()
    chosen = pd.read_csv(f"{work_dir}/sweep_chosen.csv").set_index("split")
    metrics, per_ins = [], []
    for sd in split_seeds:
        _, test_u = sw.split_users(base, sd)
        test = base[base["user"].isin(test_u)]
        c = chosen.loc[sd]
        cfg_a = TrustConfig(s_star=c.s_star, alpha=c.alpha, beta=c.beta, d_cap=c.d_cap, d_trail=c.d_trail,
                            l_hard=c.l_hard, s_crit=c.s_crit, tau_low=c.tau_low, tau_high=c.tau_low + 20)
        tl = float(c.static_tau_low)
        cfg_s = TrustConfig(tau_low=tl, tau_high=tl + 20, l_hard=min(20.0, tl - 1), s_crit=min(12.0, tl - 1))
        dflt = run_frame(test, TrustConfig(), sw.DEFAULT_REENTRY)
        tuned_a = run_frame(test, cfg_a, float(c.reentry))
        tuned_s = run_frame(test, cfg_s, sw.DEFAULT_REENTRY)
        systems = {"Static, published thresholds": (dflt, "s_dec"), "Static, tuned thresholds": (tuned_s, "s_dec"),
                   "Adaptive, default parameters": (dflt, "a_dec"), "Adaptive, tuned parameters": (tuned_a, "a_dec")}
        for name, (fr, col) in systems.items():
            metrics.append({"split": sd, "system": name, **incident_metrics(fr, col)})
            r = insider_rows(fr, col, insiders); r["system"] = name; r["split"] = sd
            per_ins.append(r)
        print(f"split {sd} done")
    m = pd.DataFrame(metrics)
    pi = pd.concat(per_ins, ignore_index=True)
    summary = m.drop(columns="split").groupby("system").mean(numeric_only=True).round(3)
    by_scen = (pi.groupby(["scenario", "system"])
                 .agg(insiders=("user", "nunique"), caught=("caught", "mean"),
                      share_attack_days_alarmed=("share_attack_days_alarmed", "mean"),
                      median_days_to_first_alarm=("days_to_first_alarm", "median"),
                      median_window_days=("window_days", "median")).round(3))
    m.to_csv(f"{work_dir}/incident_metrics.csv", index=False)
    pi.to_csv(f"{work_dir}/per_insider.csv", index=False)
    summary.to_csv(f"{work_dir}/incident_summary.csv")
    by_scen.to_csv(f"{work_dir}/per_scenario.csv")
    return summary, by_scen

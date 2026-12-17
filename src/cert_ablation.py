"""
Signal ablation (POST HOC, run after the full-population results showed that four normal users produce
almost all false alarms).  Question: is that caused by the raw activity counts in the risk model?

Three versions of the upstream signal, each cross-fitted by user exactly as in cert_pipeline_v2:
  all        raw counts + baseline-relative z-scores + time features   (the signal used in the main results)
  z_only     baseline-relative z-scores only (no raw counts, no clock features)
  raw_only   raw counts only (no z-scores)
Both engines receive the same signal in each version, default parameters and published thresholds.
Reported per version and engine: usual metrics, plus how concentrated the false alarms are
(share of normal-user alarm days from the 5 worst users, and number of normal users with any alarm).

Usage: import cert_ablation as ab; out = ab.run(feats, insiders, work_dir, seeds=range(6))
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import cert_pipeline_v2 as v2

METRICS = ["day_AUC", "recall_at_1pct_FPR", "recall_at_5pct_FPR", "day_recall_at_threshold",
           "day_precision_at_threshold", "day_F1_at_threshold", "alarms_per_1000_normal_days",
           "normal_users_with_3plus_alarm_days"]


def variant_columns(d: pd.DataFrame) -> dict:
    z = [c for c in d.columns if c.startswith("z_")]
    raw = v2.COUNT_COLS + v2.OFF_COLS + ["active_hours"]
    return {"all": v2.model_columns(d), "z_only": z, "raw_only": raw}


def crossfit_cols(d: pd.DataFrame, cols: list, k: int = 2, seed: int = 7) -> pd.DataFrame:
    """Same procedure as v2.crossfit_signal, with a chosen feature list."""
    d = d.copy()
    users = d.groupby("user")["insider"].max()
    rng = np.random.default_rng(seed)
    fold = {}
    for grp in (users[users == 1].index.to_numpy(), users[users == 0].index.to_numpy()):
        for i, u in enumerate(rng.permutation(grp)):
            fold[u] = i % k
    d["fold"] = d["user"].map(fold)
    d["p"] = np.nan
    for kk in range(k):
        tr, te = d[d["fold"] != kk], d["fold"] == kk
        base = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=150, random_state=seed)
        splits = list(GroupKFold(n_splits=3).split(tr[cols], tr["malicious"], groups=tr["user"]))
        model = CalibratedClassifierCV(base, method="isotonic", cv=splits)
        model.fit(tr[cols], tr["malicious"])
        d.loc[te, "p"] = model.predict_proba(d.loc[te, cols])[:, 1]
    d["s"] = np.clip(100.0 * (1.0 - np.sqrt(d["p"].clip(0, 1))), 0, 100)
    return d


def _concentration(res: pd.DataFrame, col: str) -> dict:
    n = res[res["insider"] == 0]
    a = n[col].isin({"contain", "lockout"}).groupby(n["user"]).sum().sort_values(ascending=False)
    tot = max(1, int(a.sum()))
    return {"normal_users_with_any_alarm": int((a > 0).sum()),
            "share_of_normal_alarm_days_from_top5_users": float(a.head(5).sum() / tot)}


def run(feats: pd.DataFrame, insiders: pd.DataFrame, work_dir: str | None = None, seeds=range(6)):
    d0 = v2.attach_day_labels(v2.daily_features(feats), insiders)
    cols = variant_columns(d0)
    rows = []
    for name, c in cols.items():
        for sd in seeds:
            d = crossfit_cols(d0, c, seed=int(sd))
            res = v2.run_engines_daily(d)
            m = v2.evaluate_daily(res)
            sig = roc_auc_score(d["malicious"], 100 - d["s"])
            for eng, col in (("Static baseline", "s_dec"), ("Adaptive engine", "a_dec")):
                r = {"variant": name, "seed": int(sd), "engine": eng, "signal_AUC": sig}
                r.update({k: float(m.loc[k, eng]) for k in METRICS})
                r.update(_concentration(res, col))
                rows.append(r)
            print(f"{name} seed {sd} done (signal AUC {sig:.3f})", flush=True)
    runs = pd.DataFrame(rows)
    num = ["signal_AUC"] + METRICS + ["normal_users_with_any_alarm", "share_of_normal_alarm_days_from_top5_users"]
    summary = runs.groupby(["variant", "engine"])[num].mean().round(3)
    wide = runs.pivot_table(index=["variant", "seed"], columns="engine", values=METRICS)
    diff = pd.DataFrame({k: (wide[k]["Adaptive engine"] - wide[k]["Static baseline"]) for k in METRICS})
    paired = diff.groupby("variant").agg(["mean", "std"]).round(3)
    if work_dir:
        runs.to_csv(f"{work_dir}/ablation_runs.csv", index=False)
        summary.to_csv(f"{work_dir}/ablation_summary.csv")
        paired.to_csv(f"{work_dir}/ablation_paired.csv")
    return {"runs": runs, "summary": summary, "paired": paired}

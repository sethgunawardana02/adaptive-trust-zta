"""
Analysis helpers on top of cert_pipeline_v2:
  diagnose_adaptive : why does the adaptive engine lose at a 1% false-positive budget?
  repeat_seeds      : repeat the whole experiment over several random user splits
  bootstrap_ci      : resample USERS to get confidence intervals on paired differences
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import cert_pipeline_v2 as v2
from adaptive_trust import TrustConfig

NUMERIC = ["day_AUC", "recall_at_1pct_FPR", "recall_at_5pct_FPR", "day_recall_at_threshold",
           "day_precision_at_threshold", "day_F1_at_threshold", "median_days_to_detect",
           "alarms_per_1000_normal_days", "challenges_per_1000_normal_days",
           "normal_users_with_3plus_alarm_days"]


def _days_since_lockout(res: pd.DataFrame) -> pd.Series:
    """Days (events) since the most recent adaptive lockout for that user; large if none."""
    out = pd.Series(10**6, index=res.index, dtype=float)
    for u, sub in res.sort_values(["user", "day"]).groupby("user", sort=False):
        since, vals = 10**6, []
        for dec in sub["a_dec"].to_numpy():
            vals.append(since)
            since = 0 if dec == "lockout" else since + 1
        out.loc[sub.index] = vals
    return out


def diagnose_adaptive(res: pd.DataFrame) -> dict:
    res = res.copy()
    normal, mal = res["insider"] == 0, res["malicious"] == 1
    risk = 100 - res["a_trust"]
    fpr, tpr, thr = roc_curve(res["malicious"], risk)
    i1 = np.searchsorted(fpr, 0.01, side="right") - 1
    res["since_lock"] = _days_since_lockout(res)
    alarm = res["a_dec"].isin({"contain", "lockout"})
    na = normal & alarm
    out = {
        "lockouts_normal_users": int(((res["a_dec"] == "lockout") & normal).sum()),
        "lockouts_insiders": int(((res["a_dec"] == "lockout") & ~normal).sum()),
        "normal_days_with_T_equal_100": float((res.loc[normal, "a_trust"] >= 99.999).mean()),
        "T_quantiles_normal_days(5,25,50)": res.loc[normal, "a_trust"].quantile([.05, .25, .5]).round(1).tolist(),
        "T_quantiles_malicious_days(5,25,50,75)": res.loc[mal, "a_trust"].quantile([.05, .25, .5, .75]).round(1).tolist(),
        "T_threshold_at_1pct_FPR": float(100 - thr[i1]),
        "recall_at_that_threshold": float(tpr[i1]),
        "normal_alarm_days": int(na.sum()),
        "share_of_normal_alarms_within_30d_after_a_lockout": float((res.loc[na, "since_lock"] <= 30).mean()) if na.any() else float("nan"),
        "share_of_normal_alarms_that_are_lockout_days": float((res.loc[na, "a_dec"] == "lockout").mean()) if na.any() else float("nan"),
        "static_alarm_rate_normal_days": float(res.loc[normal, "s_dec"].isin({"contain"}).mean()),
        "adaptive_alarm_rate_normal_days": float(alarm[normal].mean()),
    }
    return out


def repeat_seeds(feats: pd.DataFrame, insiders: pd.DataFrame, seeds=range(10),
                 cfg: TrustConfig | None = None, work_dir: str | None = None) -> pd.DataFrame:
    d0 = v2.attach_day_labels(v2.daily_features(feats), insiders)
    rows = []
    for sd in seeds:
        d = v2.crossfit_signal(d0, seed=int(sd))
        res = v2.run_engines_daily(d, cfg)
        m = v2.evaluate_daily(res)
        sig_auc = roc_auc_score(d["malicious"], 100 - d["s"])
        for eng in m.columns:
            r = {"seed": int(sd), "engine": eng, "signal_AUC": sig_auc}
            r.update({k: float(m.loc[k, eng]) for k in NUMERIC})
            rows.append(r)
        print(f"seed {sd} done (signal AUC {sig_auc:.3f})")
    out = pd.DataFrame(rows)
    if work_dir:
        out.to_csv(f"{work_dir}/repeat_seeds.csv", index=False)
    return out


def summarise_seeds(runs: pd.DataFrame) -> pd.DataFrame:
    """mean and sd over seeds per engine, plus the paired difference (adaptive minus static)."""
    g = runs.groupby("engine")[["signal_AUC"] + NUMERIC].agg(["mean", "std"]).T
    wide = runs.pivot(index="seed", columns="engine", values=NUMERIC)
    diff = {k: (wide[k]["Adaptive engine"] - wide[k]["Static baseline"]) for k in NUMERIC}
    paired = pd.DataFrame({k: [v.mean(), v.std(), int((v > 0).sum()), len(v)] for k, v in diff.items()},
                          index=["mean_diff", "sd_diff", "seeds_adaptive_higher", "n_seeds"]).T
    return g.round(3), paired.round(3)


def bootstrap_ci(res: pd.DataFrame, n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Resample users with replacement; CI for adaptive minus static on key metrics."""
    rng = np.random.default_rng(seed)
    users = res["user"].unique()
    groups = {u: g for u, g in res.groupby("user")}
    diffs = {"day_AUC": [], "day_F1_at_threshold": [], "challenges_per_1000_normal_days": []}
    for _ in range(n):
        pick = rng.choice(users, size=len(users), replace=True)
        b = pd.concat([groups[u] for u in pick], ignore_index=True)
        if b["malicious"].nunique() < 2:
            continue
        m = v2.evaluate_daily(b)
        for k in diffs:
            diffs[k].append(float(m.loc[k, "Adaptive engine"]) - float(m.loc[k, "Static baseline"]))
    rows = {k: [np.mean(v), *np.percentile(v, [2.5, 97.5])] for k, v in diffs.items()}
    return pd.DataFrame(rows, index=["mean_diff", "ci_low_2.5", "ci_high_97.5"]).T.round(4)

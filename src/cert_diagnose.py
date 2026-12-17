"""
Diagnostic (POST HOC): why do a handful of normal users look risky from their first days?
Reads results_v2_daily.parquet (daily features, out-of-sample signal s, engine decisions).
For the chosen users it reports: how early the problem starts, which features differ most from the
population of normal users, and how much the crude risky-URL keyword count contributes.

Usage: import cert_diagnose as dg; dg.run(res, users=["BBS0422","BIS0247","KMB0922","OCS0865"], work_dir=...)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import cert_pipeline_v2 as v2

ALARM = {"contain", "lockout"}


def _feature_list(res):
    return [c for c in v2.COUNT_COLS + v2.OFF_COLS + ["active_hours"] if c in res.columns]


def run(res: pd.DataFrame, users: list, work_dir: str | None = None) -> dict:
    res = res.sort_values(["user", "day"]).copy()
    res["idx"] = res.groupby("user").cumcount()
    res["n"] = res.groupby("user")["day"].transform("size")
    res["in_base"] = res["idx"] < np.maximum(1, (v2.BASELINE_FRAC * res["n"]).astype(int))
    normal = res[res["insider"] == 0]
    others = normal[~normal["user"].isin(users)]
    feats = _feature_list(res)
    rows, top = [], []
    for u in users:
        g = res[res["user"] == u]
        if g.empty:
            continue
        base, later = g[g["in_base"]], g[~g["in_base"]]
        rows.append(dict(
            user=u, days=len(g),
            mean_s_baseline=base["s"].mean(), mean_s_later=later["s"].mean(),
            share_days_s_below_60=(g["s"] < 60).mean(),
            alarm_days_adaptive=int(g["a_dec"].isin(ALARM).sum()),
            alarm_days_static=int(g["s_dec"].isin(ALARM).sum()),
            first_alarm_day_index=(int(g.loc[g["a_dec"].isin(ALARM), "idx"].min())
                                   if g["a_dec"].isin(ALARM).any() else -1),
            share_days_with_risky_url=(g["n_http_risky"] > 0).mean(),
            mean_risky_url=g["n_http_risky"].mean(),
        ))
        # features: user median vs median of the other normal users (raw), plus mean z on bad days
        bad = g[g["s"] < 60] if (g["s"] < 60).any() else g
        for f in feats:
            top.append(dict(user=u, feature=f,
                            user_median=g[f].median(), others_median=others[f].median(),
                            ratio=(g[f].median() + 1) / (others[f].median() + 1),
                            mean_z_on_low_s_days=bad["z_" + f].mean() if "z_" + f in g.columns else np.nan))
    summary = pd.DataFrame(rows).set_index("user")
    feat = pd.DataFrame(top)
    biggest = (feat.sort_values(["user", "mean_z_on_low_s_days"], ascending=[True, False])
               .groupby("user").head(5))
    pop = pd.Series(dict(
        pop_share_days_with_risky_url=(others["n_http_risky"] > 0).mean(),
        pop_mean_risky_url=others["n_http_risky"].mean(),
        pop_share_days_s_below_60=(others["s"] < 60).mean()))
    # what do the signal's low-s days look like when risky-URL count is zeroed? (crude sensitivity)
    if work_dir:
        summary.to_csv(f"{work_dir}/diagnose_users.csv")
        biggest.to_csv(f"{work_dir}/diagnose_top_features.csv", index=False)
    return {"summary": summary, "top_features": biggest, "population": pop}

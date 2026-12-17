"""
CERT pipeline v2: user-day events, a trained upstream risk signal, session re-entry,
and fairer evaluation.  Built on the hourly features from cert_pipeline.py.

What changed from v1 and why (v1's hand-set weights gave a signal that barely separated
attack hours from normal ones, AUC about 0.5):

  1. Event = one user-day (insider windows span days; a day is a learnable unit).
  2. Signal s_i comes from a model trained on HALF the users and applied to the OTHER half
     (2-fold cross-fit by user), so every score is out-of-sample.  Features are raw
     activity counts plus z-scores against each user's own early baseline.
  3. A lockout no longer lasts forever.  After a lockout the session is re-entered at
     probationary trust (administrator review model), so one lockout cannot make every later
     day count as an alarm.
  4. Metrics include threshold-free ones (AUC, recall at fixed false-positive rates) so the
     comparison does not hinge on the fixed 60/80 thresholds.

ASSUMPTIONS TO DISCLOSE (also listed in the notebook):
  - the model is a gradient-boosted classifier; it plays the role of an upstream UEBA risk engine
  - the probability-to-score map s = 100 * (1 - sqrt(p)) is a monotone transform chosen so that
    scores span the engine's design range; it does not change any AUC
  - re-entry trust after a lockout is 60 (TrustConfig.reentry-style default below)
  - a user-day is a session
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

import cert_pipeline as cp
from adaptive_trust import AdaptiveTrustEngine, StaticBaselineEngine, TrustConfig, Decision

COUNT_COLS = ["n_logon", "n_other_pc", "n_device", "n_file", "n_email",
              "n_email_ext", "n_att_ext", "n_http", "n_http_risky"]
OFF_COLS = ["off_n_logon", "off_n_device", "off_n_file", "off_n_email", "off_n_http"]
REENTRY_TRUST = 60.0
BASELINE_FRAC = 0.3


# --------------------------------------------------------------------------- #
#  Daily features
# --------------------------------------------------------------------------- #
def daily_features(feats: pd.DataFrame) -> pd.DataFrame:
    f = feats.copy()
    f["day"] = f["hour"].dt.normalize()
    f["off"] = cp.is_off_hours(f["hour"]).astype(int)
    g = f.groupby(["user", "day"])
    d = g[COUNT_COLS].sum()
    off = (f[f["off"] == 1].groupby(["user", "day"])[["n_logon", "n_device", "n_file", "n_email", "n_http"]]
           .sum().add_prefix("off_"))
    d = d.join(off).fillna(0)
    d["active_hours"] = g.size()
    d["first_hour"] = g["hour"].min().dt.hour
    d["last_hour"] = g["hour"].max().dt.hour
    d = d.reset_index()
    d["weekend"] = (d["day"].dt.dayofweek >= 5).astype(int)
    d = d.sort_values(["user", "day"]).reset_index(drop=True)

    # z-scores against each user's own early baseline (first BASELINE_FRAC of their days)
    d["_i"] = d.groupby("user").cumcount()
    d["_n"] = d.groupby("user")["day"].transform("size")
    base = d[d["_i"] < np.maximum(1, (BASELINE_FRAC * d["_n"]).astype(int))]
    cols = COUNT_COLS + OFF_COLS + ["active_hours"]
    mu, sd = base.groupby("user")[cols].mean(), base.groupby("user")[cols].std().fillna(0)
    for c in cols:
        d["z_" + c] = ((d[c] - d["user"].map(mu[c])) / (d["user"].map(sd[c]) + 1.0)).clip(-5, 20)
    return d.drop(columns=["_i", "_n"])


def model_columns(d: pd.DataFrame) -> list[str]:
    return [c for c in d.columns if c.startswith("z_")] + COUNT_COLS + OFF_COLS + \
           ["active_hours", "first_hour", "last_hour", "weekend"]


def attach_day_labels(d: pd.DataFrame, insiders: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["insider"] = d["user"].isin(set(insiders["user"])).astype(int)
    d["malicious"] = 0
    for _, r in insiders.iterrows():
        m = d["user"] == r["user"]
        if pd.notna(r["start"]):
            m &= d["day"] >= r["start"].normalize()
        if pd.notna(r["end"]):
            m &= d["day"] <= r["end"].normalize()
        d.loc[m, "malicious"] = 1
    return d


# --------------------------------------------------------------------------- #
#  Out-of-sample signal (2-fold cross-fit by user)
# --------------------------------------------------------------------------- #
def crossfit_signal(d: pd.DataFrame, k: int = 2, seed: int = 7) -> pd.DataFrame:
    d = d.copy()
    users = d.groupby("user")["insider"].max()
    rng = np.random.default_rng(seed)
    fold = {}
    for grp in (users[users == 1].index.to_numpy(), users[users == 0].index.to_numpy()):
        for i, u in enumerate(rng.permutation(grp)):
            fold[u] = i % k
    d["fold"] = d["user"].map(fold)
    X_cols = model_columns(d)
    d["p"] = np.nan
    for kk in range(k):
        tr, te = d[d["fold"] != kk], d["fold"] == kk
        base = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=150,
                                              random_state=seed)
        splits = list(GroupKFold(n_splits=3).split(tr[X_cols], tr["malicious"], groups=tr["user"]))
        model = CalibratedClassifierCV(base, method="isotonic", cv=splits)
        model.fit(tr[X_cols], tr["malicious"])
        d.loc[te, "p"] = model.predict_proba(d.loc[te, X_cols])[:, 1]
    d["s"] = np.clip(100.0 * (1.0 - np.sqrt(d["p"].clip(0, 1))), 0, 100)
    return d


# --------------------------------------------------------------------------- #
#  Engines with session re-entry after a lockout
# --------------------------------------------------------------------------- #
class ReentrantAdaptiveEngine(AdaptiveTrustEngine):
    """Same engine; adds administrator-review re-entry after a lockout."""
    def reenter(self, trust: float = REENTRY_TRUST) -> None:
        self._locked = False
        self._t = trust
        self._peak = trust
        self._tier = 0
        self._promo_count = 0
        self._returns.clear()


def run_engines_daily(d: pd.DataFrame, cfg: TrustConfig | None = None) -> pd.DataFrame:
    cfg = cfg or TrustConfig()
    out = []
    for u, sub in d.sort_values(["user", "day"]).groupby("user", sort=False):
        a_eng, s_eng = ReentrantAdaptiveEngine(cfg), StaticBaselineEngine(cfg)
        a_t, a_d, s_d, lock = [], [], [], []
        for s in sub["s"].to_numpy():
            ra = a_eng.step(s)
            a_t.append(ra.trust); a_d.append(ra.decision.value); lock.append(ra.decision == Decision.LOCKOUT)
            s_d.append(s_eng.step(s).decision.value)
            if ra.decision == Decision.LOCKOUT:
                a_eng.reenter()
        o = sub.copy()
        o["a_trust"], o["a_dec"], o["s_dec"] = a_t, a_d, s_d
        o["s_trust"] = o["s"]
        out.append(o)
    return pd.concat(out).reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  Evaluation
# --------------------------------------------------------------------------- #
def _recall_at_fpr(y, score, fpr_target):
    fpr, tpr, _ = roc_curve(y, score)
    return float(tpr[fpr <= fpr_target].max()) if (fpr <= fpr_target).any() else 0.0


def evaluate_daily(res: pd.DataFrame) -> pd.DataFrame:
    y = res["malicious"].astype(bool)
    normal = res["insider"] == 0
    rows = []
    for name, dec, trust in (("Static baseline", "s_dec", "s_trust"), ("Adaptive engine", "a_dec", "a_trust")):
        risk = 100.0 - res[trust]
        alarm = res[dec].isin({"contain", "lockout"})
        tp, fp = int((alarm & y).sum()), int((alarm & ~y).sum())
        fn = int((~alarm & y).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")

        ttd, caught = [], 0
        ins_users = res[res["insider"] == 1]["user"].unique()
        for u in ins_users:
            sub = res[res["user"] == u]
            mal = sub[sub["malicious"] == 1]
            if mal.empty:
                continue
            hit = sub[(sub["day"] >= mal["day"].min()) & (sub["day"] <= mal["day"].max()) & sub[dec].isin({"contain", "lockout"})]
            if len(hit):
                caught += 1
                ttd.append((hit["day"].min() - mal["day"].min()).days)
        n_alarm_normal = res[normal & alarm].groupby("user").size() if (normal & alarm).any() else pd.Series(dtype=int)
        rows.append({
            "engine": name,
            "day_AUC": roc_auc_score(y, risk),
            "recall_at_1pct_FPR": _recall_at_fpr(y, risk, 0.01),
            "recall_at_5pct_FPR": _recall_at_fpr(y, risk, 0.05),
            "day_recall_at_threshold": rec,
            "day_precision_at_threshold": prec,
            "day_F1_at_threshold": f1,
            "insiders_caught_in_window": f"{caught}/{len(ins_users)}",
            "median_days_to_detect": float(np.median(ttd)) if ttd else float("nan"),
            "alarms_per_1000_normal_days": 1000.0 * float((alarm & normal).sum()) / max(1, int(normal.sum())),
            "challenges_per_1000_normal_days": 1000.0 * float(((res[dec] == "challenge") & normal).sum()) / max(1, int(normal.sum())),
            "normal_users_with_3plus_alarm_days": int((n_alarm_normal >= 3).sum()),
        })
    return pd.DataFrame(rows).set_index("engine").T


# --------------------------------------------------------------------------- #
def run_experiment(feats: pd.DataFrame, insiders: pd.DataFrame, work_dir: str | None = None,
                   cfg: TrustConfig | None = None):
    d = attach_day_labels(daily_features(feats), insiders)
    d = crossfit_signal(d)
    res = run_engines_daily(d, cfg)
    metrics = evaluate_daily(res)
    sig_auc = roc_auc_score(d["malicious"], 100 - d["s"])
    print(f"user-days: {len(d)}  malicious days: {int(d['malicious'].sum())}  "
          f"signal-only AUC (out-of-sample): {sig_auc:.3f}")
    if work_dir:
        res.to_parquet(os.path.join(work_dir, "results_v2_daily.parquet"))
        metrics.to_csv(os.path.join(work_dir, "metrics_v2_daily.csv"))
    return res, metrics

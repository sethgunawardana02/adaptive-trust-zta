"""
Third benchmark: a TIME-BASED trust comparator (temporal-decay / exponentially weighted trust).
POST HOC (added after supervisor feedback, 17 Dec 2026), so the dissertation labels it as such.

Why this comparator: the static baseline (Jeong and Yang 2025) is memoryless, and the adaptive engine has
memory plus trading-style dynamics (asymmetric update, trailing drawdown, tiers, lockout).  The natural
middle ground is time-decay trust, the family used in trust and reputation models (forgetting factor, EWMA,
beta-reputation with discounting).  It has memory but NONE of the trading-inspired mechanisms, so it isolates
what the trading-risk dynamics add beyond "remember recent days".

    T_t = lam * T_{t-1} + (1 - lam) * s_t          (T_0 = t0, same start as the adaptive engine)
    allow if T >= tau_high; challenge if T >= tau_low; else contain     (same 80/60 thresholds as the static baseline)

Default lam = 0.80 (half-life about 3.1 days) is fixed BEFORE looking at results (a round "about one working
week" memory), then lam and the thresholds are tuned on the tuning users only, exactly like the other engines.
Same signal s, same re-entry-free protocol (no lockout exists), same evaluator, same user splits.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

import cert_pipeline_v2 as v2
import cert_sweep as sw
import cert_incidents as ci
from adaptive_trust import Decision, StepResult, TrustConfig, _clip

DEFAULT_LAMBDA = 0.80
LAMBDA_GRID = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95]


class TimeDecayTrustEngine:
    """Exponentially weighted moving-average trust: memory, but no asymmetry, drawdown, tiers or lockout."""
    def __init__(self, config: TrustConfig | None = None, lam: float = DEFAULT_LAMBDA):
        assert 0.0 <= lam < 1.0
        self.cfg = config or TrustConfig()
        self.lam = lam
        self.reset()

    def reset(self) -> None:
        self._t = self.cfg.t0

    def step(self, s: float) -> StepResult:
        c = self.cfg
        s = _clip(s)
        self._t = _clip(self.lam * self._t + (1.0 - self.lam) * s)
        d = Decision.ALLOW if self._t >= c.tau_high else Decision.CHALLENGE if self._t >= c.tau_low else Decision.CONTAIN
        return StepResult(s, self._t, self._t, float("-inf"), 0.0, 0, d, False)

    def run(self, signals):
        return [self.step(s) for s in signals]


def ewma_codes(groups, lam: float, tau_low: float, tau_high: float, t0: float = 70.0) -> np.ndarray:
    """Fast vectorised-per-user decisions (0 allow, 1 challenge, 2 contain) for sweeps."""
    out = []
    for _, s, _, _ in groups:
        t, d = t0, np.empty(len(s), dtype=np.int8)
        for i, x in enumerate(s):
            t = lam * t + (1.0 - lam) * x
            d[i] = 0 if t >= tau_high else 1 if t >= tau_low else 2
        out.append(d)
    return np.concatenate(out)


def run_ewma_frame(df: pd.DataFrame, lam: float, tau_low: float = 60.0, tau_high: float = 80.0) -> pd.DataFrame:
    """Adds e_trust and e_dec columns."""
    cfg = TrustConfig(tau_low=tau_low, tau_high=tau_high)
    out = []
    for u, sub in df.sort_values(["user", "day"]).groupby("user", sort=False):
        eng = TimeDecayTrustEngine(cfg, lam)
        r = [eng.step(s) for s in sub["s"].to_numpy()]
        o = sub.copy()
        o["e_trust"] = [x.trust for x in r]
        o["e_dec"] = [x.decision.value for x in r]
        out.append(o)
    return pd.concat(out, ignore_index=True)


def evaluate_ewma(frame: pd.DataFrame) -> pd.Series:
    """Run the SAME evaluator used for the other two engines: put the EWMA output in the 'static' slot."""
    f = frame.copy()
    f["s_dec"], f["s_trust"] = f["e_dec"], f["e_trust"]
    f["a_dec"], f["a_trust"] = f["e_dec"], f["e_trust"]
    return v2.evaluate_daily(f)["Static baseline"]


def tune_ewma(tune: pd.DataFrame):
    """Pick (lam, tau_low) maximising day-level F1 on TUNING users (tau_high = tau_low + 20), like the static grid."""
    g, y, nrm = sw._prep(tune)
    best, rows = None, []
    for lam in LAMBDA_GRID:
        for tl in np.arange(20, 81, 2.0):
            m = sw.quick_metrics(ewma_codes(g, lam, tl, tl + 20), y, nrm)
            rows.append({"lam": lam, "tau_low": float(tl), **m})
    grid = pd.DataFrame(rows)
    b = grid.loc[grid["F1"].idxmax()]
    return float(b["lam"]), float(b["tau_low"]), grid


# --------------------------------------------------------------------------- #
#  Multi-seed repeat: retrain the signal under several user splits, evaluate all THREE engines on each
# --------------------------------------------------------------------------- #
def repeat_seeds_three(daily_labelled: pd.DataFrame, seeds=range(8), lam: float = DEFAULT_LAMBDA, work_dir: str | None = None):
    """daily_labelled: output of v2.attach_day_labels(v2.daily_features(feats), insiders) (needs the feature columns)."""
    rows = []
    for sd in seeds:
        d = v2.crossfit_signal(daily_labelled, seed=int(sd))
        res = v2.run_engines_daily(d)
        m = v2.evaluate_daily(res)
        m["EWMA time-decay"] = evaluate_ewma(run_ewma_frame(res, lam))
        for eng in m.columns:
            r = {"seed": int(sd), "engine": eng}
            r.update({k: m.loc[k, eng] for k in m.index})
            rows.append(r)
        print(f"seed {sd} done", flush=True)
    out = pd.DataFrame(rows)
    if work_dir:
        out.to_csv(f"{work_dir}/repeat_seeds_three.csv", index=False)
    return out


# --------------------------------------------------------------------------- #
#  Full benchmark run (all outputs written to work_dir as bench_*.csv)
# --------------------------------------------------------------------------- #
def full_default(res: pd.DataFrame, lam: float = DEFAULT_LAMBDA):
    """All three engines, default parameters, all users, one saved run."""
    f = run_ewma_frame(res, lam)
    out = v2.evaluate_daily(res)
    out["EWMA time-decay (lam 0.8)"] = evaluate_ewma(f)
    out["EWMA time-decay (lam 0.5, post hoc)"] = evaluate_ewma(run_ewma_frame(res, 0.5))
    return out[["Static baseline", "EWMA time-decay (lam 0.8)", "EWMA time-decay (lam 0.5, post hoc)", "Adaptive engine"]], f


def tuned_on_splits(res: pd.DataFrame, split_seeds=(0, 1, 2)):
    """EWMA default and tuned, on TEST users of the same splits as cert_sweep (tuned on TUNING users only)."""
    base = res[["user", "day", "s", "insider", "malicious"]].copy()
    rows, chosen = [], []
    for sd in split_seeds:
        tu, te = sw.split_users(base, sd)
        tune, test = base[base["user"].isin(tu)], base[base["user"].isin(te)]
        lam, tl, grid = tune_ewma(tune)
        for name, (l_, a_, b_) in {"EWMA, default (lam 0.8, 60/80)": (DEFAULT_LAMBDA, 60.0, 80.0),
                                   "EWMA, tuned": (lam, tl, tl + 20)}.items():
            s = evaluate_ewma(run_ewma_frame(test, l_, a_, b_))
            d = s.to_frame().T; d.index = [name]; d["split"] = sd
            rows.append(d.reset_index().rename(columns={"index": "system"}))
        chosen.append({"split": sd, "lam": lam, "tau_low": tl, "tuning_F1": float(grid["F1"].max())})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(chosen)


def paired_bootstrap(frame: pd.DataFrame, n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Resample USERS (via integer weights) and report paired differences for the three engines.
    frame needs s_dec/s_trust, a_dec/a_trust, e_dec/e_trust, malicious, insider, user, day."""
    from sklearn.metrics import roc_auc_score, roc_curve
    f = frame.sort_values(["user", "day"]).reset_index(drop=True)
    y = f["malicious"].values.astype(bool)
    uid, inv = np.unique(f["user"].values, return_inverse=True)
    cols = {"static": ("s_dec", "s_trust"), "adaptive": ("a_dec", "a_trust"), "ewma": ("e_dec", "e_trust")}
    alarm = {k: f[v[0]].isin(["contain", "lockout"]).values for k, v in cols.items()}
    risk = {k: 100.0 - f[v[1]].values for k, v in cols.items()}
    isins = np.array([f["insider"].values[inv == i][0] for i in range(len(uid))])
    win = f[f["malicious"] == 1].groupby("user")["day"].agg(["min", "max"])
    caught = {k: np.zeros(len(uid)) for k in cols}
    for u, (lo, hi) in win.iterrows():
        m = (f["user"].values == u) & (f["day"].values >= lo) & (f["day"].values <= hi)
        for k in cols:
            caught[k][np.searchsorted(uid, u)] = float(alarm[k][m].any())

    def met(w):
        sw_ = w[inv]; o = {}
        for k in cols:
            a = alarm[k]
            tp, fp, fn = (sw_ * (a & y)).sum(), (sw_ * (a & ~y)).sum(), (sw_ * (~a & y)).sum()
            p, r = tp / (tp + fp), tp / (tp + fn)
            o[(k, "F1")] = 2 * p * r / (p + r)
            o[(k, "AUC")] = roc_auc_score(y, risk[k], sample_weight=sw_)
            fpr, tpr, _ = roc_curve(y, risk[k], sample_weight=sw_); o[(k, "recall_1pctFPR")] = tpr[fpr <= 0.01].max()
            o[(k, "insiders_caught_share")] = (w * caught[k]).sum() / (w * isins).sum()
        return o

    rng = np.random.default_rng(seed)
    recs = [met(np.bincount(rng.integers(0, len(uid), len(uid)), minlength=len(uid)).astype(float)) for _ in range(n)]
    R, pt, rows = pd.DataFrame(recs), met(np.ones(len(uid))), []
    for m in ["AUC", "F1", "recall_1pctFPR", "insiders_caught_share"]:
        for a, b in [("adaptive", "static"), ("ewma", "static"), ("adaptive", "ewma")]:
            d = R[(a, m)] - R[(b, m)]
            rows.append({"metric": m, "contrast": f"{a} minus {b}", "point": pt[(a, m)] - pt[(b, m)],
                         "mean": d.mean(), "ci_low_2.5": np.percentile(d, 2.5), "ci_high_97.5": np.percentile(d, 97.5)})
    return pd.DataFrame(rows).round(4)


def per_insider_all(frame: pd.DataFrame, insiders: pd.DataFrame) -> pd.DataFrame:
    out = []
    for col, name in (("s_dec", "Static"), ("a_dec", "Adaptive"), ("e_dec", "EWMA")):
        r = ci.insider_rows(frame, col, insiders); r["system"] = name; out.append(r)
    return pd.concat(out, ignore_index=True)


def scenario_on_splits(res: pd.DataFrame, insiders: pd.DataFrame, work_dir: str) -> pd.DataFrame:
    """Per-scenario view on TEST users of the three splits, same protocol as cert_incidents.run_all.
    Adds EWMA (default and tuned) rows to the static and adaptive rows saved in per_insider.csv."""
    base = res[["user", "day", "s", "insider", "malicious"]].copy()
    chosen = pd.read_csv(f"{work_dir}/bench_chosen.csv").set_index("split")
    rows = []
    for sd in (0, 1, 2):
        _, te = sw.split_users(base, sd); test = base[base["user"].isin(te)]
        c = chosen.loc[sd]
        for name, (l_, a_, b_) in {"EWMA, default (lam 0.8, 60/80)": (DEFAULT_LAMBDA, 60.0, 80.0),
                                   "EWMA, tuned": (float(c["lam"]), float(c["tau_low"]), float(c["tau_low"]) + 20)}.items():
            r = ci.insider_rows(run_ewma_frame(test, l_, a_, b_), "e_dec", insiders); r["system"] = name; r["split"] = sd
            rows.append(r)
    pi = pd.concat(rows, ignore_index=True)
    old = f"{work_dir}/per_insider.csv"
    if os.path.exists(old):
        pi = pd.concat([pd.read_csv(old), pi], ignore_index=True)
    by = (pi.groupby(["scenario", "system"]).agg(insiders=("user", "nunique"), caught=("caught", "mean"),
          share_attack_days_alarmed=("share_attack_days_alarmed", "mean"),
          median_days_to_first_alarm=("days_to_first_alarm", "median"),
          median_window_days=("window_days", "median")).round(3))
    by.to_csv(f"{work_dir}/bench_scenario_splits.csv")
    return by


def run_all(res: pd.DataFrame, insiders: pd.DataFrame, work_dir: str, boot: int = 300):
    os.makedirs(work_dir, exist_ok=True)
    out, frame = full_default(res)
    out.to_csv(f"{work_dir}/bench_default_full.csv")
    print(out.round(3).to_string(), flush=True)
    tuned, chosen = tuned_on_splits(res)
    tuned.to_csv(f"{work_dir}/bench_tuned_test.csv", index=False); chosen.to_csv(f"{work_dir}/bench_chosen.csv", index=False)
    print(chosen.to_string(), flush=True)
    bt = paired_bootstrap(frame, boot); bt.to_csv(f"{work_dir}/bench_bootstrap.csv", index=False); print(bt.to_string(), flush=True)
    pi = per_insider_all(frame, insiders); pi.to_csv(f"{work_dir}/bench_per_insider_default.csv", index=False)
    scen = (pi.groupby(["scenario", "system"]).agg(insiders=("user", "nunique"), caught=("caught", "sum"),
            share_attack_days_alarmed=("share_attack_days_alarmed", "mean"),
            median_days_to_first_alarm=("days_to_first_alarm", "median"),
            median_window_days=("window_days", "median")).round(3))
    scen.to_csv(f"{work_dir}/bench_scenario_default.csv"); print(scen.to_string(), flush=True)
    f5 = run_ewma_frame(res, 0.5); bt5 = paired_bootstrap(f5, boot); bt5.to_csv(f"{work_dir}/bench_bootstrap_lam05.csv", index=False); print(bt5.to_string(), flush=True)
    ls = lambda_sensitivity(res); ls.to_csv(f"{work_dir}/bench_lambda_sensitivity.csv", index=False); print(ls.round(3).to_string(), flush=True)
    by = scenario_on_splits(res, insiders, work_dir) if os.path.exists(f"{work_dir}/per_insider.csv") else None
    if by is not None:
        print(by.to_string(), flush=True)
    return {"default": out, "tuned": tuned, "chosen": chosen, "bootstrap": bt, "scenario": scen, "frame": frame}


# --------------------------------------------------------------------------- #
#  Why were insiders missed?  (feedback: explain the five missed insiders and the four persistent false-alarm users)
# --------------------------------------------------------------------------- #
def missed_insider_diagnosis(frame: pd.DataFrame, cfg: TrustConfig | None = None) -> pd.DataFrame:
    """For every insider the adaptive engine does not alarm on inside the attack window: scenario-independent facts that
    explain the miss: window length, trust the day before, worst signal in the window, and the arithmetic of the capped decay."""
    cfg = cfg or TrustConfig()
    rows = []
    for u, sub in frame.sort_values(["user", "day"]).groupby("user", sort=False):
        if sub["insider"].iat[0] != 1:
            continue
        sub = sub.reset_index(drop=True)
        m = sub[sub["malicious"] == 1]
        if m.empty or m["a_dec"].isin(["contain", "lockout"]).any():
            continue
        first = m.index.min()
        prev_T = float(sub.loc[first - 1, "a_trust"]) if first > 0 else cfg.t0
        worst = float(m["s"].min())
        raw_drop = cfg.beta * (worst - cfg.s_star)
        rows.append({"user": u, "attack_window_days": len(m), "trust_day_before": round(prev_T, 1),
                     "worst_signal_in_window": round(worst, 1), "uncapped_drop": round(raw_drop, 1),
                     "applied_drop_cap": -cfg.d_cap, "lowest_trust_in_window": round(float(m["a_trust"].min()), 1),
                     "contain_line_approx": round(max(cfg.tau_low, prev_T - cfg.d_trail), 1),
                     "lockout_signal_trigger": cfg.s_crit})
    return pd.DataFrame(rows)


def persistent_false_alarm_users(frame: pd.DataFrame, users) -> pd.DataFrame:
    """Profile of the normal users that dominate false alarms, under all three engines."""
    rows = []
    for u in users:
        d = frame[frame["user"] == u]
        rows.append({"user": u, "days": len(d), "mean_signal": round(d["s"].mean(), 1),
                     "share_days_signal_below_60": round((d["s"] < 60).mean(), 3),
                     "static_alarm_days": int((d["s_dec"] == "contain").sum()),
                     "adaptive_alarm_days": int(d["a_dec"].isin(["contain", "lockout"]).sum()),
                     "adaptive_lockouts": int((d["a_dec"] == "lockout").sum()),
                     "ewma_alarm_days": int((d["e_dec"] == "contain").sum())})
    return pd.DataFrame(rows)


def lambda_sensitivity(res: pd.DataFrame, lams=(0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)) -> pd.DataFrame:
    """Time-decay benchmark at published thresholds (60/80) for several memory parameters, all users.
    lam = 0 is the memoryless static rule applied to a smoothed copy of itself, i.e. the static baseline."""
    rows = []
    for l_ in lams:
        m = evaluate_ewma(run_ewma_frame(res, l_))
        rows.append({"lam": l_, "half_life_days": (np.log(0.5) / np.log(l_)) if 0 < l_ < 1 else 0.0,
                     "day_AUC": m["day_AUC"], "recall_at_1pct_FPR": m["recall_at_1pct_FPR"],
                     "day_F1_at_threshold": m["day_F1_at_threshold"],
                     "insiders_caught_in_window": m["insiders_caught_in_window"],
                     "alarms_per_1000_normal_days": m["alarms_per_1000_normal_days"],
                     "normal_users_with_3plus_alarm_days": m["normal_users_with_3plus_alarm_days"]})
    return pd.DataFrame(rows)

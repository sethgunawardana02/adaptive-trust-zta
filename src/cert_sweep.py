"""
Parameter sweep and sensitivity analysis (Objective 4 / RQ4), done without peeking at test users.

Protocol, repeated over several user splits:
  1. Split users 50/50 into TUNING and TEST (stratified by insider).
  2. On TUNING users only:
       - one-at-a-time sensitivity around the defaults (adaptive engine)
       - random search over the adaptive parameters (default config included as a candidate)
       - a grid over the static baseline's thresholds (so the baseline is tuned fairly too)
     Selection rule for both engines: maximise day-level F1 of the alarm decision.
  3. Report the chosen configurations on TEST users only, next to the untuned defaults.

Input is the day-level result frame from cert_pipeline_v2 (needs: user, day, s, insider, malicious).
The signal s there is already out-of-sample (cross-fitted), so tuning engine parameters on one half of
the users and testing on the other half does not leak labels through the signal.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cert_pipeline_v2 as v2
from adaptive_trust import TrustConfig, Decision

CODE = {Decision.ALLOW: 0, Decision.CHALLENGE: 1, Decision.CONTAIN: 2, Decision.LOCKOUT: 3}
DEFAULT_REENTRY = v2.REENTRY_TRUST


# --------------------------------------------------------------------------- #
def _prep(df: pd.DataFrame):
    groups = []
    for u, sub in df.sort_values(["user", "day"]).groupby("user", sort=False):
        groups.append((u, sub["s"].to_numpy(float), int(sub["insider"].iat[0]), sub["malicious"].to_numpy(int)))
    y = np.concatenate([g[3] for g in groups]).astype(bool)
    normal = np.concatenate([np.full(len(g[1]), g[2] == 0) for g in groups])
    return groups, y, normal


def adaptive_codes(groups, cfg: TrustConfig, reentry: float) -> np.ndarray:
    out = []
    for _, s, _, _ in groups:
        eng = v2.ReentrantAdaptiveEngine(cfg)
        d = np.empty(len(s), dtype=np.int8)
        for i, x in enumerate(s):
            code = CODE[eng.step(x).decision]
            d[i] = code
            if code == 3:
                eng.reenter(reentry)
        out.append(d)
    return np.concatenate(out)


def static_codes(groups, tau_low: float, tau_high: float) -> np.ndarray:
    s = np.concatenate([g[1] for g in groups])
    return np.where(s < tau_low, 2, np.where(s < tau_high, 1, 0)).astype(np.int8)


def quick_metrics(code, y, normal) -> dict:
    alarm = code >= 2
    tp, fp, fn = int((alarm & y).sum()), int((alarm & ~y).sum()), int((~alarm & y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n = max(1, int(normal.sum()))
    return {"recall": rec, "precision": prec, "F1": f1,
            "alarms_per_1000_normal_days": 1000 * float((alarm & normal).sum()) / n,
            "challenges_per_1000_normal_days": 1000 * float(((code == 1) & normal).sum()) / n,
            "lockouts_on_normal_users": int(((code == 3) & normal).sum())}


# --------------------------------------------------------------------------- #
def sample_config(rng):
    tau_low = rng.uniform(40, 75)
    alpha = rng.uniform(0.1, 0.6)
    cfg = TrustConfig(s_star=rng.uniform(55, 85), alpha=alpha, beta=rng.uniform(alpha + 0.1, 1.2),
                      d_cap=rng.uniform(8, 40), d_trail=rng.uniform(10, 50),
                      l_hard=rng.uniform(5, min(35, tau_low - 5)), s_crit=rng.uniform(3, 25),
                      tau_low=tau_low, tau_high=tau_low + 20)
    return cfg, rng.uniform(40, 80)


def _cfg_row(cfg: TrustConfig, reentry: float) -> dict:
    return {"s_star": cfg.s_star, "alpha": cfg.alpha, "beta": cfg.beta, "d_cap": cfg.d_cap,
            "d_trail": cfg.d_trail, "l_hard": cfg.l_hard, "s_crit": cfg.s_crit,
            "tau_low": cfg.tau_low, "tau_high": cfg.tau_high, "reentry": reentry}


SENS_GRID = {
    "alpha": [0.1, 0.2, 0.3, 0.45, 0.6],
    "beta": [0.4, 0.62, 0.8, 1.0, 1.2],
    "d_cap": [8, 13, 18, 25, 35],
    "d_trail": [10, 17, 25, 35, 50],
    "s_crit": [3, 8, 12, 18, 25],
    "l_hard": [5, 10, 20, 30, 40],
    "reentry": [40, 50, 60, 70, 80],
    "tau_low": [40, 50, 60, 70],
}


def sensitivity(groups, y, normal) -> pd.DataFrame:
    rows = []
    for p, vals in SENS_GRID.items():
        for v in vals:
            kw = {} if p == "reentry" else {p: v}
            if p == "tau_low":
                kw["tau_high"] = v + 20
            try:
                cfg = TrustConfig(**kw); cfg.validate()
            except AssertionError:
                continue
            re = v if p == "reentry" else DEFAULT_REENTRY
            m = quick_metrics(adaptive_codes(groups, cfg, re), y, normal)
            rows.append({"param": p, "value": v, **m})
    return pd.DataFrame(rows)


def static_grid(groups, y, normal) -> pd.DataFrame:
    rows = []
    for t in np.arange(20, 81, 2.0):
        m = quick_metrics(static_codes(groups, t, t + 20), y, normal)
        rows.append({"tau_low": float(t), "tau_high": float(t + 20), **m})
    return pd.DataFrame(rows)


def random_search(groups, y, normal, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cands = [(TrustConfig(), DEFAULT_REENTRY)] + [sample_config(rng) for _ in range(n)]
    rows = []
    for k, (cfg, re) in enumerate(cands):
        try:
            cfg.validate()
        except AssertionError:
            continue
        m = quick_metrics(adaptive_codes(groups, cfg, re), y, normal)
        rows.append({"is_default": k == 0, **_cfg_row(cfg, re), **m})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def split_users(df: pd.DataFrame, seed: int):
    users = df.groupby("user")["insider"].max()
    rng = np.random.default_rng(seed)
    tune, test = set(), set()
    for grp in (users[users == 1].index.to_numpy(), users[users == 0].index.to_numpy()):
        perm = rng.permutation(grp)
        half = len(perm) // 2
        tune |= set(perm[:half]); test |= set(perm[half:])
    return tune, test


def _row_to_cfg(row) -> tuple[TrustConfig, float]:
    cfg = TrustConfig(s_star=row["s_star"], alpha=row["alpha"], beta=row["beta"], d_cap=row["d_cap"],
                      d_trail=row["d_trail"], l_hard=row["l_hard"], s_crit=row["s_crit"],
                      tau_low=row["tau_low"], tau_high=row["tau_high"])
    return cfg, float(row["reentry"])


def _full_eval(df: pd.DataFrame, cfg: TrustConfig, reentry: float, which: str) -> pd.Series:
    """Run via the same evaluator as before so test numbers match the earlier tables."""
    out = []
    for u, sub in df.sort_values(["user", "day"]).groupby("user", sort=False):
        a_eng, s_eng = v2.ReentrantAdaptiveEngine(cfg), v2.StaticBaselineEngine(cfg)
        a_t, a_d, s_d = [], [], []
        for s in sub["s"].to_numpy():
            ra = a_eng.step(s)
            a_t.append(ra.trust); a_d.append(ra.decision.value); s_d.append(s_eng.step(s).decision.value)
            if ra.decision == Decision.LOCKOUT:
                a_eng.reenter(reentry)
        o = sub.copy(); o["a_trust"], o["a_dec"], o["s_dec"], o["s_trust"] = a_t, a_d, s_d, o["s"]
        out.append(o)
    m = v2.evaluate_daily(pd.concat(out))
    return m["Adaptive engine" if which == "adaptive" else "Static baseline"]


def run_sweep(res: pd.DataFrame, work_dir: str | None = None, n_random: int = 150,
              split_seeds=(0, 1, 2)):
    base = res[["user", "day", "s", "insider", "malicious"]].copy()
    tests, chosen_rows, sens_all, rand_all, grid_all = [], [], [], [], []
    for sd in split_seeds:
        tune_u, test_u = split_users(base, sd)
        tune, test = base[base["user"].isin(tune_u)], base[base["user"].isin(test_u)]
        g, y, nrm = _prep(tune)

        sens = sensitivity(g, y, nrm); sens["split"] = sd; sens_all.append(sens)
        rnd = random_search(g, y, nrm, n_random, seed=100 + sd); rnd["split"] = sd; rand_all.append(rnd)
        sgrid = static_grid(g, y, nrm); sgrid["split"] = sd; grid_all.append(sgrid)

        best_a = rnd.loc[rnd["F1"].idxmax()]
        best_s = sgrid.loc[sgrid["F1"].idxmax()]
        dflt_a = rnd[rnd["is_default"]].iloc[0]
        cfg_best, re_best = _row_to_cfg(best_a)
        cfg_dflt, re_dflt = TrustConfig(), DEFAULT_REENTRY
        tl = float(best_s["tau_low"])
        cfg_sbest = TrustConfig(tau_low=tl, tau_high=tl + 20, l_hard=min(20.0, tl - 1), s_crit=min(12.0, tl - 1))

        col = {
            "Static, published thresholds (60/80)": _full_eval(test, cfg_dflt, re_dflt, "static"),
            "Static, tuned thresholds": _full_eval(test, cfg_sbest, re_dflt, "static"),
            "Adaptive, default parameters": _full_eval(test, cfg_dflt, re_dflt, "adaptive"),
            "Adaptive, tuned parameters": _full_eval(test, cfg_best, re_best, "adaptive"),
        }
        t = pd.DataFrame(col); t["split"] = sd; tests.append(t.reset_index().rename(columns={"index": "metric"}))
        chosen_rows.append({"split": sd, "adaptive_tuning_F1_default": float(dflt_a["F1"]),
                            "adaptive_tuning_F1_best": float(best_a["F1"]),
                            "static_tuning_F1_best": float(best_s["F1"]),
                            "static_tau_low": float(best_s["tau_low"]),
                            **{k: float(best_a[k]) for k in ["s_star", "alpha", "beta", "d_cap", "d_trail",
                                                             "l_hard", "s_crit", "tau_low", "reentry"]}})
        print(f"split {sd} done")

    test_long = pd.concat(tests, ignore_index=True)
    num = test_long[~test_long["metric"].isin(["insiders_caught_in_window"])].copy()
    systems = [c for c in num.columns if c not in ("metric", "split")]
    for c in systems:
        num[c] = pd.to_numeric(num[c], errors="coerce")
    summary = num.groupby("metric")[systems].agg(["mean", "std"]).round(3)
    out = {"test": test_long, "summary": summary, "chosen": pd.DataFrame(chosen_rows).round(3),
           "sensitivity": pd.concat(sens_all, ignore_index=True),
           "random_search": pd.concat(rand_all, ignore_index=True),
           "static_grid": pd.concat(grid_all, ignore_index=True)}
    if work_dir:
        for k, v in out.items():
            v.to_csv(f"{work_dir}/sweep_{k}.csv")
        plot_sweep(out, f"{work_dir}/sweep_tradeoff.png", f"{work_dir}/sweep_sensitivity.png")
    return out


def plot_sweep(out, path_trade: str, path_sens: str):
    rnd = out["random_search"]; rnd = rnd[rnd["split"] == rnd["split"].min()]
    grid = out["static_grid"]; grid = grid[grid["split"] == grid["split"].min()]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(rnd["alarms_per_1000_normal_days"], rnd["recall"], s=14, alpha=0.5, color="#2E5CFF", label="Adaptive (random configurations)")
    ax.plot(grid["alarms_per_1000_normal_days"], grid["recall"], "o-", color="#e0902b", ms=3, label="Static baseline (threshold sweep)")
    d = rnd[rnd["is_default"]]
    ax.scatter(d["alarms_per_1000_normal_days"], d["recall"], s=90, marker="*", color="#d34848", zorder=5, label="Adaptive defaults")
    ax.set_xlabel("Alarms per 1000 normal user-days (cost to usability)")
    ax.set_ylabel("Recall on malicious days (security)")
    ax.set_title("Security vs usability trade-off (tuning users, split 0)")
    ax.grid(alpha=0.25); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path_trade, dpi=150); plt.close(fig)

    sens = out["sensitivity"]; sens = sens[sens["split"] == sens["split"].min()]
    params = list(SENS_GRID)
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.5))
    for ax, p in zip(axes.ravel(), params):
        s = sens[sens["param"] == p]
        ax.plot(s["value"], s["F1"], "o-", color="#2E5CFF", label="F1")
        ax.plot(s["value"], s["recall"], "s--", color="#37b06b", label="recall")
        ax.set_title(p); ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("One-at-a-time sensitivity of the adaptive engine (tuning users, split 0)")
    fig.tight_layout(); fig.savefig(path_sens, dpi=150); plt.close(fig)

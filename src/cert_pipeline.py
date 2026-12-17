"""
CMU CERT r4.2 pipeline: raw logs -> per-event signal s_i -> both engines -> metrics.

Design (all weights below are HEURISTIC DEFAULTS, to be documented as an assumption
and examined in the sensitivity analysis, Objective 4):

  event   = one (user, hour) bucket of activity across logon/device/file/email/http
  s_i     = 100 - penalties, where penalties are driven by the EXCESS of risky activity
            over that user's own baseline (first `baseline_frac` of their active hours),
            plus off-hours use. Same s_i is fed to BOTH engines (controlled ablation).

Memory use is bounded: every large CSV (http.csv especially) is read in chunks and
filtered to the chosen users before aggregation.
"""
from __future__ import annotations
import os, glob
import numpy as np
import pandas as pd

from adaptive_trust import AdaptiveTrustEngine, StaticBaselineEngine, TrustConfig, Decision

DATE_FMT = "%m/%d/%Y %H:%M:%S"
CHUNK = 2_000_000

# Domains treated as risky in http.csv (heuristic, documented as an assumption).
RISKY_URL_KEYWORDS = (
    "wikileaks", "dropbox", "mediafire", "megaupload", "rapidshare", "4shared",
    "keylogger", "hackforums", "pastebin",
    "monster.com", "careerbuilder", "indeed.com", "simplyhired", "jobhuntersbible",
    "linkedin.com/jobs", "craigslist.org/job", "job-hunt", "resume",
)

COMPANY_EMAIL_DOMAIN = "dtaa.com"


# --------------------------------------------------------------------------- #
#  Labels
# --------------------------------------------------------------------------- #
def load_insiders(answers_dir: str, dataset: str = "4.2") -> pd.DataFrame:
    """Read insiders.csv from the extracted answers archive. Returns user, start, end.
    The exact columns are inspected and reported, because the layout is read at run time."""
    cands = glob.glob(os.path.join(answers_dir, "**", "insiders.csv"), recursive=True)
    if not cands:
        raise FileNotFoundError(f"insiders.csv not found under {answers_dir}")
    df = pd.read_csv(cands[0])
    df.columns = [c.strip().lower() for c in df.columns]
    if "dataset" in df.columns:
        df = df[df["dataset"].astype(str).str.strip() == str(dataset)]
    for c in ("start", "end"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], format=DATE_FMT, errors="coerce")
        else:
            df[c] = pd.NaT
    df["user"] = df["user"].astype(str).str.strip()
    return df[["user", "start", "end"] + [c for c in ("scenario", "details") if c in df.columns]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  Feature aggregation
# --------------------------------------------------------------------------- #
def _chunks(path, users, usecols):
    for ch in pd.read_csv(path, usecols=usecols, chunksize=CHUNK):
        ch = ch[ch["user"].isin(users)]
        if len(ch):
            ch = ch.copy()
            ch["date"] = pd.to_datetime(ch["date"], format=DATE_FMT, errors="coerce")
            ch["hour"] = ch["date"].dt.floor("h")
            yield ch


def _agg(parts, name):
    if not parts:
        return pd.DataFrame(columns=["user", "hour", name])
    return pd.concat(parts).groupby(["user", "hour"], as_index=False)[name].sum()


def build_hourly_features(data_dir: str, users) -> pd.DataFrame:
    users = set(users)
    p = lambda f: os.path.join(data_dir, f)

    # logon: count + logons on a PC other than the user's usual one
    parts_l, logon_rows = [], []
    for ch in _chunks(p("logon.csv"), users, ["user", "date", "pc", "activity"]):
        ch = ch[ch["activity"].str.lower() == "logon"]
        logon_rows.append(ch[["user", "hour", "pc"]])
    logon = pd.concat(logon_rows) if logon_rows else pd.DataFrame(columns=["user", "hour", "pc"])
    home = logon.groupby("user")["pc"].agg(lambda s: s.mode().iat[0] if len(s) else "")
    logon["n_logon"] = 1
    logon["n_other_pc"] = (logon["pc"] != logon["user"].map(home)).astype(int)
    f_logon = logon.groupby(["user", "hour"], as_index=False)[["n_logon", "n_other_pc"]].sum()

    # device (removable media connects)
    parts = []
    for ch in _chunks(p("device.csv"), users, ["user", "date", "activity"]):
        ch = ch[ch["activity"].str.lower() == "connect"]
        ch["n_device"] = 1
        parts.append(ch[["user", "hour", "n_device"]])
    f_dev = _agg(parts, "n_device")

    # file
    parts = []
    for ch in _chunks(p("file.csv"), users, ["user", "date"]):
        ch["n_file"] = 1
        parts.append(ch[["user", "hour", "n_file"]])
    f_file = _agg(parts, "n_file")

    # email: external recipients and attachments
    parts_e, parts_x, parts_a = [], [], []
    cols = ["user", "date", "to", "cc", "bcc", "attachments"]
    for ch in _chunks(p("email.csv"), users, cols):
        recips = ch[["to", "cc", "bcc"]].fillna("").agg(";".join, axis=1)
        ext = recips.apply(lambda s: any(a and not a.strip().lower().endswith("@" + COMPANY_EMAIL_DOMAIN)
                                         for a in s.split(";")))
        ch["n_email"] = 1
        ch["n_email_ext"] = ext.astype(int)
        ch["n_att_ext"] = ((ch["attachments"].fillna(0) > 0) & ext).astype(int)
        parts_e.append(ch[["user", "hour", "n_email", "n_email_ext", "n_att_ext"]])
    f_mail = (pd.concat(parts_e).groupby(["user", "hour"], as_index=False).sum()
              if parts_e else pd.DataFrame(columns=["user", "hour", "n_email", "n_email_ext", "n_att_ext"]))

    # http (the big one): count + risky-URL hits
    pat = "|".join(map(lambda s: s.replace(".", r"\."), RISKY_URL_KEYWORDS))
    parts = []
    for ch in _chunks(p("http.csv"), users, ["user", "date", "url"]):
        ch["n_http"] = 1
        ch["n_http_risky"] = ch["url"].str.lower().str.contains(pat, regex=True, na=False).astype(int)
        parts.append(ch[["user", "hour", "n_http", "n_http_risky"]])
    f_http = (pd.concat(parts).groupby(["user", "hour"], as_index=False).sum()
              if parts else pd.DataFrame(columns=["user", "hour", "n_http", "n_http_risky"]))

    feats = f_logon
    for f in (f_dev, f_file, f_mail, f_http):
        feats = feats.merge(f, on=["user", "hour"], how="outer")
    feats = feats.fillna(0)
    for c in feats.columns:
        if c not in ("user", "hour"):
            feats[c] = feats[c].astype(int)
    return feats.sort_values(["user", "hour"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  Signal s_i
# --------------------------------------------------------------------------- #
RISK_COLS = ["n_other_pc", "n_device", "n_file", "n_email_ext", "n_att_ext", "n_http_risky"]
# (per-excess-unit penalty, cap) for each risk column  -- HEURISTIC DEFAULTS
PENALTY = {
    "n_other_pc":   (10.0, 20.0),
    "n_device":     (18.0, 36.0),
    "n_file":       (1.5, 18.0),
    "n_email_ext":  (4.0, 16.0),
    "n_att_ext":    (8.0, 24.0),
    "n_http_risky": (15.0, 45.0),
}
BASE_SCORE = 92.0       # a normal, in-hours, in-baseline hour
OFF_HOURS_PENALTY = 14.0


def is_off_hours(ts: pd.Series) -> pd.Series:
    return (ts.dt.dayofweek >= 5) | (ts.dt.hour < 7) | (ts.dt.hour >= 19)


def compute_signal(feats: pd.DataFrame, baseline_frac: float = 0.3) -> pd.DataFrame:
    """Adds `off_hours`, per-column excess over the user's own baseline, and signal `s`."""
    df = feats.copy()
    df["off_hours"] = is_off_hours(df["hour"]).astype(int)
    df = df.sort_values(["user", "hour"]).reset_index(drop=True)

    pen = np.zeros(len(df))
    for u, idx in df.groupby("user").indices.items():
        sub = df.iloc[idx]
        k = max(1, int(len(sub) * baseline_frac))
        base = sub.iloc[:k][RISK_COLS].mean()
        for c in RISK_COLS:
            allow = np.ceil(base[c] * 1.5)           # tolerated level = 1.5 x own baseline mean
            excess = np.maximum(0, sub[c].to_numpy() - allow)
            per, cap = PENALTY[c]
            pen[idx] += np.minimum(per * excess, cap)
    pen += OFF_HOURS_PENALTY * df["off_hours"].to_numpy()
    df["s"] = np.clip(BASE_SCORE - pen, 0, 100)
    return df


# --------------------------------------------------------------------------- #
#  Labels at event level
# --------------------------------------------------------------------------- #
def attach_labels(df: pd.DataFrame, insiders: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["insider"] = df["user"].isin(set(insiders["user"])).astype(int)
    df["malicious"] = 0
    for _, r in insiders.iterrows():
        m = (df["user"] == r["user"])
        if pd.notna(r["start"]):
            m &= df["hour"] >= r["start"].floor("h")
        if pd.notna(r["end"]):
            m &= df["hour"] <= r["end"].floor("h")
        df.loc[m, "malicious"] = 1
    return df


# --------------------------------------------------------------------------- #
#  Run both engines on identical input
# --------------------------------------------------------------------------- #
def run_engines(df: pd.DataFrame, cfg: TrustConfig | None = None) -> pd.DataFrame:
    cfg = cfg or TrustConfig()
    out = []
    for u, sub in df.sort_values(["user", "hour"]).groupby("user", sort=False):
        a = AdaptiveTrustEngine(cfg).run(sub["s"].tolist())
        b = StaticBaselineEngine(cfg).run(sub["s"].tolist())
        o = sub.copy()
        o["a_trust"] = [r.trust for r in a]
        o["a_dec"] = [r.decision.value for r in a]
        o["s_trust"] = [r.trust for r in b]
        o["s_dec"] = [r.decision.value for r in b]
        out.append(o)
    return pd.concat(out).reset_index(drop=True)


# --------------------------------------------------------------------------- #
#  Evaluation
# --------------------------------------------------------------------------- #
ALARM = {"contain", "lockout"}


def evaluate(res: pd.DataFrame) -> pd.DataFrame:
    """Event-level and user-level metrics for both engines. Alarm = contain or lockout."""
    from sklearn.metrics import roc_auc_score
    rows = []
    for name, dec, trust in (("Static baseline", "s_dec", "s_trust"), ("Adaptive engine", "a_dec", "a_trust")):
        alarm = res[dec].isin(ALARM)
        y = res["malicious"].astype(bool)
        tp, fp = int((alarm & y).sum()), int((alarm & ~y).sum())
        fn, tn = int((~alarm & y).sum()), int((~alarm & ~y).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
        auc = roc_auc_score(y, 100 - res[trust]) if y.nunique() == 2 else float("nan")

        # user level + time to detection (hours from attack start to first alarm)
        u_alarm = res.assign(a=alarm).groupby("user")["a"].any()
        u_ins = res.groupby("user")["insider"].max().astype(bool)
        utp, ufp = int((u_alarm & u_ins).sum()), int((u_alarm & ~u_ins).sum())
        ufn = int((~u_alarm & u_ins).sum())
        ttd = []
        for u, sub in res[res["insider"] == 1].groupby("user"):
            mal = sub[sub["malicious"] == 1]
            if mal.empty:
                continue
            t0 = mal["hour"].min()
            hit = sub[(sub["hour"] >= t0) & sub[dec].isin(ALARM)]
            if len(hit):
                ttd.append((hit["hour"].min() - t0).total_seconds() / 3600)
        challenge = (res[dec] == "challenge")
        normal = res["insider"] == 0
        rows.append({
            "engine": name,
            "event_recall": rec, "event_precision": prec, "event_F1": f1, "event_AUC": auc,
            "insiders_caught": f"{utp}/{utp + ufn}",
            "user_recall": utp / (utp + ufn) if utp + ufn else float("nan"),
            "user_precision": utp / (utp + ufp) if utp + ufp else float("nan"),
            "normal_users_alarmed": ufp,
            "median_hours_to_detect": float(np.median(ttd)) if ttd else float("nan"),
            "false_alarm_rate_normal_events": float((alarm & normal).sum() / max(1, normal.sum())),
            "challenge_rate_normal_events": float((challenge & normal).sum() / max(1, normal.sum())),
        })
    return pd.DataFrame(rows).set_index("engine").T

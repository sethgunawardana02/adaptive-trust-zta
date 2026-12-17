"""
Demo: run the adaptive engine and the static baseline on the SAME session and
compare their behaviour. Produces a two-panel figure and a printed summary.
"""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from adaptive_trust import AdaptiveTrustEngine, StaticBaselineEngine, TrustConfig, Decision

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

def synthetic_session(seed=3):
    rng = np.random.default_rng(seed)
    s  = list(rng.normal(80, 2.5, 9))    # warm-up: earns trust
    s += list(rng.normal(58, 3, 5))      # sustained mild-suspicious cluster
    s += list(rng.normal(83, 3, 10))     # back to normal (slow recovery)
    s += list(rng.normal(26, 4, 4))      # severe anomaly burst
    s += list(rng.normal(80, 4, 13))     # attempts to recover
    return list(np.clip(np.array(s), 0, 100))

cfg = TrustConfig()
signals = synthetic_session()
adap = AdaptiveTrustEngine(cfg).run(signals)
stat = StaticBaselineEngine(cfg).run(signals)

# ---- printed summary ----
def counts(res): return {d.value: sum(r.decision is d for r in res) for d in Decision}
print("Adaptive decisions:", counts(adap))
print("Static   decisions:", counts(stat))
diverge = sum(a.decision is not b.decision for a, b in zip(adap, stat))
print(f"Events where the two disagree: {diverge}/{len(signals)}")
post = range(17, 21)  # a few events just after the severe burst
print("\nJust after the severe burst (events 18-21):")
for i in post:
    print(f"  event {i+1:>2}: signal={signals[i]:5.1f} | "
          f"adaptive={adap[i].decision.value:9s} (T={adap[i].trust:4.0f}) | "
          f"static={stat[i].decision.value}")

# ---- figure ----
COL = {Decision.ALLOW:"#37b06b", Decision.CHALLENGE:"#e0a52b",
       Decision.CONTAIN:"#d34848", Decision.LOCKOUT:"#7a1f1f"}
x = np.arange(1, len(signals)+1)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.4), height_ratios=[3, 1], sharex=True)

ax1.axhspan(cfg.tau_high,102,color="#37b06b",alpha=0.05)
ax1.axhspan(cfg.tau_low,cfg.tau_high,color="#e0a52b",alpha=0.05)
ax1.axhspan(0,cfg.tau_low,color="#d34848",alpha=0.04)
ax1.plot(x,[r.signal for r in stat],color="#aeb8c8",lw=1.3,marker="o",ms=3,label="Static snapshot s$_i$ (baseline)")
ax1.plot(x,[r.trust for r in adap],color="#2E5CFF",lw=2.6,marker="o",ms=3.4,label="Adaptive trust T$_i$")
ax1.plot(x,[r.peak for r in adap],color="#37b06b",lw=1.3,ls="--",label="Peak P$_i$")
ax1.plot(x,[r.threshold for r in adap],color="#e0902b",lw=1.3,ls="--",label="Trailing threshold \u0398$_i$")
ax1.axhline(cfg.l_hard,color="#d34848",lw=1.3,ls=":",label="Hard floor L")
ax1.set_ylabel("Trust (0\u2013100)"); ax1.set_ylim(0,104)
ax1.set_title("Adaptive engine vs static baseline on the same session",fontweight="bold")
ax1.legend(loc="lower left",fontsize=8,ncol=2,framealpha=0.95); ax1.grid(alpha=0.2)

for row,(res,lab) in enumerate([(stat,"Static"),(adap,"Adaptive")]):
    for i,r in enumerate(res):
        ax2.add_patch(plt.Rectangle((i+0.5,row),1,0.9,color=COL[r.decision]))
    ax2.text(-0.2,row+0.45,lab,ha="right",va="center",fontsize=9)
ax2.set_xlim(0.5,len(signals)+0.5); ax2.set_ylim(0,2)
ax2.set_yticks([]); ax2.set_xlabel("Event in session")
handles=[plt.Rectangle((0,0),1,1,color=COL[d]) for d in Decision]
ax2.legend(handles,[d.value for d in Decision],ncol=4,fontsize=8,loc="upper center",bbox_to_anchor=(0.5,-0.35))
plt.tight_layout()
fig.savefig("engine_comparison.png",dpi=150,bbox_inches="tight",facecolor="white")
print("\nfigure -> engine_comparison.png")

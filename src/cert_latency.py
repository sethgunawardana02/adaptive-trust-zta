"""
Decision latency and throughput of the two engines (proposal Table 3, 'Efficiency').
Measures one engine.step() call per event, single thread, pure Python, after a warm-up.
The numbers describe THIS machine and THIS implementation only; they are not a deployment claim.
Usage: python cert_latency.py [n_events]
"""
from __future__ import annotations
import platform, sys, time
import numpy as np
from adaptive_trust import StaticBaselineEngine, TrustConfig, Decision
from cert_pipeline_v2 import ReentrantAdaptiveEngine


def _cpu() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _drive(eng, x: float):
    """One step; after a lockout the session is re-entered (admin review) so the engine keeps doing real work.
    Without this, a sticky lockout turns almost every later call into a trivial early return."""
    r = eng.step(x)
    if r.decision == Decision.LOCKOUT and hasattr(eng, "reenter"):
        eng.reenter()
    return r


def measure(make_engine, scores: np.ndarray, warm: int = 20000):
    eng = make_engine()
    for s in scores[:warm]:
        _drive(eng, float(s))
    eng = make_engine()
    lat = np.empty(len(scores), dtype=np.int64)
    locked = 0
    pc = time.perf_counter_ns
    for i, s in enumerate(scores):
        x = float(s)
        t0 = pc(); r = eng.step(x); lat[i] = pc() - t0
        if r.decision == Decision.LOCKOUT:
            locked += 1
            if hasattr(eng, "reenter"):
                eng.reenter()
    t0 = time.perf_counter(); eng = make_engine()
    for s in scores:
        _drive(eng, float(s))
    wall = time.perf_counter() - t0
    us = lat / 1000.0
    return {"lockout_share": locked / len(scores), "p50_us": float(np.percentile(us, 50)), "p95_us": float(np.percentile(us, 95)),
            "p99_us": float(np.percentile(us, 99)), "max_us": float(us.max()),
            "events_per_second": len(scores) / wall}


def main(n: int = 500_000):
    rng = np.random.default_rng(0)
    # realistic mix: mostly benign high scores, occasional dips, rare deep drops
    s = np.clip(rng.normal(88, 8, n), 0, 100)
    dip = rng.random(n) < 0.02
    s[dip] = rng.uniform(5, 60, dip.sum())
    cfg = TrustConfig()
    print(f"machine: {_cpu()} | python {platform.python_version()} | events: {n}")
    engines = [("Static baseline", lambda: StaticBaselineEngine(cfg)),
               ("Adaptive engine", lambda: ReentrantAdaptiveEngine(cfg))]
    try:                                   # the time-decay benchmark is optional (added after supervisor feedback)
        from cert_benchmark import TimeDecayTrustEngine
        engines.insert(1, ("Time-decay (EWMA)", lambda: TimeDecayTrustEngine(cfg)))
    except ImportError:
        pass
    for name, mk in engines:
        r = measure(mk, s)
        print(f"{name:18s} p50 {r['p50_us']:.2f} us | p95 {r['p95_us']:.2f} us | p99 {r['p99_us']:.2f} us | "
              f"max {r['max_us']:.0f} us | {r['events_per_second']:,.0f} events/s | lockout share {r['lockout_share']:.3f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500_000)

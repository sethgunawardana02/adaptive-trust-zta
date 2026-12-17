"""
Test suite for the adaptive trust engine.
Each test validates one mechanism from the Objective 1 formalisation.
Runnable directly (python test_adaptive_trust.py) or via pytest.
"""
from adaptive_trust import (AdaptiveTrustEngine, StaticBaselineEngine,
                            TrustConfig, Decision)


def test_decay_is_faster_than_recovery():
    """Asymmetry: one equal-magnitude bad event costs more trust than a good event earns."""
    cfg = TrustConfig()
    eng = AdaptiveTrustEngine(cfg)
    for _ in range(12):            # build trust up to the ceiling
        eng.step(85)
    t_peak = eng._t
    eng.step(70 - 15)              # bad event, 15 below neutral
    loss = t_peak - eng._t
    eng2 = AdaptiveTrustEngine(cfg)
    for _ in range(12):
        eng2.step(85)
    base = eng2._t
    eng2.step(70 + 15)            # good event, 15 above neutral
    gain = eng2._t - base
    assert loss > gain, "an equal-magnitude anomaly must cost more than good conduct earns"


def test_decay_is_bounded_per_event():
    """A single non-catastrophic bad event cannot drop trust by more than d_cap."""
    cfg = TrustConfig()
    eng = AdaptiveTrustEngine(cfg)
    for _ in range(12):
        eng.step(90)
    before = eng._t
    eng.step(cfg.s_crit + 1)       # very bad but not catastrophic
    assert (before - eng._t) <= cfg.d_cap + 1e-9


def test_catastrophic_event_triggers_lockout():
    cfg = TrustConfig()
    eng = AdaptiveTrustEngine(cfg)
    eng.step(90)
    res = eng.step(cfg.s_crit - 1)  # catastrophic single event
    assert res.decision == Decision.LOCKOUT


def test_hard_floor_triggers_lockout():
    eng = AdaptiveTrustEngine()
    for _ in range(6):
        r = eng.step(25)            # sustained anomalies drive trust to the floor
    assert eng.step(25).decision == Decision.LOCKOUT


def test_lockout_is_sticky():
    """Once locked out, the session stays terminated regardless of later good events."""
    cfg = TrustConfig()
    eng = AdaptiveTrustEngine(cfg)
    eng.step(cfg.s_crit - 1)        # lockout
    for _ in range(20):
        res = eng.step(99)          # try to behave perfectly
    assert res.decision == Decision.LOCKOUT


def test_trailing_threshold_contains_beyond_static_bands():
    """
    A dip that stays ABOVE tau_low (so the static model would only 'challenge'
    or even 'allow') is still CONTAINED by the adaptive model once it falls
    below the trailing threshold (peak - d_trail). This is the memory effect.
    """
    cfg = TrustConfig()
    adap = AdaptiveTrustEngine(cfg)
    for _ in range(15):             # push peak to ~100 (trailing threshold ~75)
        adap.step(95)
    # feed a mild dip; find the moment trust sits ABOVE tau_low but BELOW the trailing line
    res = None
    for _ in range(25):
        res = adap.step(66)
        if cfg.tau_low < res.trust < res.threshold:
            break
    assert cfg.tau_low < res.trust < res.threshold, "should reach the trailing band"
    assert res.decision == Decision.CONTAIN  # contained by the trailing rule, not by tau_low


def test_tier_promotion_requires_sustained_and_consistent():
    cfg = TrustConfig()
    eng = AdaptiveTrustEngine(cfg)
    tiers = [eng.step(96).tier for _ in range(20)]
    assert max(tiers) >= 1, "sustained high, low-volatility trust should promote"
    assert tiers[0] == 0, "promotion must not be instant"


def test_tier_demotes_immediately_on_drop():
    cfg = TrustConfig()
    eng = AdaptiveTrustEngine(cfg)
    for _ in range(20):
        eng.step(96)                # reach an elevated tier
    high = eng._tier
    eng.step(45)                    # sustained drop pulls trust below the demotion line
    res = eng.step(45)
    assert high >= 1
    assert res.tier < high          # privilege revoked faster than it was granted


def test_consistency_gate_blocks_promotion():
    """High-volatility behaviour, even with high average trust, should not promote."""
    cfg = TrustConfig()
    eng = AdaptiveTrustEngine(cfg)
    seq = [98, 62, 99, 61, 97, 63, 98, 60, 99, 62, 97, 61] * 2
    tiers = [eng.step(s).tier for s in seq]
    # average trust is high-ish but jumpy -> promotion gate should keep tier at 0
    assert max(tiers) == 0


def test_ablation_memory_difference():
    """
    Core claim: after a single anomaly that then passes, the STATIC model
    restores full ALLOW immediately, while the ADAPTIVE model keeps the session
    under scrutiny (not ALLOW) for longer. Same input to both.
    """
    cfg = TrustConfig()
    signals = [90]*10 + [25, 25] + [90]*5   # a two-event incident, then back to normal
    static = StaticBaselineEngine(cfg).run(signals)
    adap = AdaptiveTrustEngine(cfg).run(signals)
    i = 12                                   # first normal event after the incident
    assert static[i].decision == Decision.ALLOW    # memoryless: instant restore to allow
    assert adap[i].decision != Decision.ALLOW      # memory: still under scrutiny


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {t.__name__}  -> {e}")
        except Exception as e:
            print(f"ERROR {t.__name__}  -> {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")

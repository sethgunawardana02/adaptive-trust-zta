"""Unit tests for the time-decay (EWMA) benchmark engine."""
import numpy as np
import pytest
from adaptive_trust import Decision, TrustConfig
from cert_benchmark import TimeDecayTrustEngine, ewma_codes


def test_starts_at_t0_and_converges_to_constant_signal():
    e = TimeDecayTrustEngine(TrustConfig(), lam=0.8)
    for _ in range(200):
        r = e.step(95.0)
    assert r.trust == pytest.approx(95.0, abs=1e-6)


def test_matches_closed_form_one_step():
    e = TimeDecayTrustEngine(TrustConfig(t0=70.0), lam=0.8)
    assert e.step(100.0).trust == pytest.approx(0.8 * 70 + 0.2 * 100)


def test_symmetric_unlike_adaptive_engine():
    up = TimeDecayTrustEngine(TrustConfig(t0=70.0), lam=0.8).step(80.0).trust - 70.0
    dn = 70.0 - TimeDecayTrustEngine(TrustConfig(t0=70.0), lam=0.8).step(60.0).trust
    assert up == pytest.approx(dn)


def test_decisions_use_static_thresholds():
    c = TrustConfig(t0=90.0)
    assert TimeDecayTrustEngine(c, lam=0.99).step(90.0).decision == Decision.ALLOW
    c = TrustConfig(t0=70.0)
    assert TimeDecayTrustEngine(c, lam=0.99).step(70.0).decision == Decision.CHALLENGE
    c = TrustConfig(t0=50.0)
    assert TimeDecayTrustEngine(c, lam=0.99).step(50.0).decision == Decision.CONTAIN


def test_single_bad_day_after_long_good_history_is_absorbed():
    e = TimeDecayTrustEngine(TrustConfig(), lam=0.8)
    for _ in range(60):
        e.step(98.0)
    r = e.step(5.0)           # one extreme day
    assert r.decision != Decision.CONTAIN   # memory absorbs it: the known lag of time-decay trust


def test_never_locks_out_and_is_bounded():
    e = TimeDecayTrustEngine(TrustConfig(), lam=0.5)
    for s in [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]:
        r = e.step(s)
        assert not r.locked and 0.0 <= r.trust <= 100.0


def test_vectorised_codes_agree_with_engine():
    rng = np.random.default_rng(1)
    s = np.clip(rng.normal(80, 25, 300), 0, 100)
    eng = TimeDecayTrustEngine(TrustConfig(), lam=0.7)
    ref = np.array([{"allow": 0, "challenge": 1, "contain": 2}[eng.step(x).decision.value] for x in s])
    got = ewma_codes([("u", s, 0, np.zeros(300))], 0.7, 60.0, 80.0)
    assert (ref == got).all()


def test_invalid_lambda_rejected():
    with pytest.raises(AssertionError):
        TimeDecayTrustEngine(TrustConfig(), lam=1.0)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))

"""
Adaptive Trust-Scoring Engine  (proof of concept)
=================================================
Project: An Adaptive Trust Scoring Framework for Zero Trust Architecture
         Inspired by Proprietary Trading Risk Management
Author : Seth Nisala Gunawardana (TP125082)

This module implements the session-level trust dynamics formalised in
Objective 1. The trust score is a STATEFUL quantity that evolves across a
session, like a monitored trading account's equity curve:

    - asymmetric update .......... fast decay, slow earn-back        (alpha < beta)
    - bounded per-event decay .... gradual loss, not collapse        (d_cap)
    - trailing max-drawdown ...... threshold trails the peak         (Theta = P - D_trail)
    - graduated privilege ........ tiers widen with sustained trust  (scaling plan)
    - consistency gate ........... erratic behaviour blocks scaling  (sigma_cap)
    - hard-breach lockout ........ terminate, not just challenge      (L_hard, s_crit)

`StaticBaselineEngine` reproduces the Jeong & Yang (2025) weighted-snapshot
decision behind the SAME interface, so a head-to-head comparison is an exact
ablation: both consume the identical per-event signal s_i; only the aggregation
across time differs.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from statistics import pstdev
from typing import Deque, Dict, Optional


# --------------------------------------------------------------------------- #
#  Decisions
# --------------------------------------------------------------------------- #
class Decision(str, Enum):
    ALLOW = "allow"          # full access, at the current privilege tier
    CHALLENGE = "challenge"  # step-up authentication (e.g. MFA)
    CONTAIN = "contain"      # block / restrict this request
    LOCKOUT = "lockout"      # terminate the session outright


def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return lo if x < lo else hi if x > hi else x


# --------------------------------------------------------------------------- #
#  Configuration  (all values are DEFAULTS, to be calibrated in Objective 4)
# --------------------------------------------------------------------------- #
@dataclass
class TrustConfig:
    # neutral reference and asymmetric update ------------------------------- #
    s_star: float = 70.0     # neutral signal level; r_i = s_i - s_star
    alpha: float = 0.30      # gain rate  (slow earn-back)
    beta: float = 0.62       # loss rate  (fast decay);  require beta > alpha
    d_cap: float = 18.0      # max trust lost per event (bounded gradual decay)
    t0: float = 70.0         # provisional trust at session start

    # trailing drawdown and hard limits ------------------------------------ #
    d_trail: float = 25.0    # trailing max drawdown from the session peak
    l_hard: float = 20.0     # hard trust floor -> lockout
    s_crit: float = 12.0     # catastrophic single-event signal -> lockout

    # decision thresholds  (matched to Jeong & Yang for a fair comparison) -- #
    tau_low: float = 60.0
    tau_high: float = 80.0

    # consistency (volatility) gate ---------------------------------------- #
    window: int = 10         # rolling window W over returns r_i
    sigma_cap: float = 15.0  # max volatility permitted for tier promotion

    # graduated privilege (scaling plan) ----------------------------------- #
    tier_up: Dict[int, float] = field(default_factory=lambda: {1: 75.0, 2: 90.0})
    tier_down: Dict[int, float] = field(default_factory=lambda: {1: 65.0, 2: 80.0})
    promote_horizon: int = 5  # H: consecutive qualifying events to promote
    max_tier: int = 2

    def validate(self) -> None:
        assert self.beta > self.alpha, "decay (beta) must exceed earn-back (alpha)"
        assert 0 <= self.tau_low <= self.tau_high <= 100
        assert self.l_hard < self.tau_low, "hard floor should sit below tau_low"
        assert self.d_cap > 0 and self.d_trail > 0


# --------------------------------------------------------------------------- #
#  Per-event result
# --------------------------------------------------------------------------- #
@dataclass
class StepResult:
    signal: float          # s_i  (the shared input)
    trust: float           # T_i  (stateful; == s_i for the static baseline)
    peak: float            # P_i  (high-water mark)
    threshold: float       # Theta_i (trailing); NaN-like -inf for baseline
    volatility: float      # sigma_i
    tier: int              # earned privilege tier
    decision: Decision
    locked: bool


# --------------------------------------------------------------------------- #
#  Adaptive engine
# --------------------------------------------------------------------------- #
class AdaptiveTrustEngine:
    """Stateful trust engine implementing the Objective 1 dynamics."""

    def __init__(self, config: Optional[TrustConfig] = None):
        self.cfg = config or TrustConfig()
        self.cfg.validate()
        self.reset()

    def reset(self) -> None:
        c = self.cfg
        self._t = c.t0
        self._peak = c.t0
        self._tier = 0
        self._promo_count = 0
        self._returns: Deque[float] = deque(maxlen=c.window)
        self._locked = False

    # -- privilege tier (scaling plan + consistency gate) ------------------ #
    def _update_tier(self, trust: float, sigma: float) -> None:
        c = self.cfg
        # immediate demotion (fast to revoke)
        while self._tier > 0 and trust < c.tier_down.get(self._tier, 0.0):
            self._tier -= 1
            self._promo_count = 0
        # gated promotion (slow to grant): sustained trust AND low volatility
        target = self._tier + 1
        if target <= c.max_tier and trust >= c.tier_up.get(target, 1e9) and sigma <= c.sigma_cap:
            self._promo_count += 1
            if self._promo_count >= c.promote_horizon:
                self._tier = target
                self._promo_count = 0
        else:
            self._promo_count = 0

    def step(self, s: float) -> StepResult:
        c = self.cfg
        s = _clip(s)

        # a terminated session stays terminated
        if self._locked:
            return StepResult(s, self._t, self._peak, self._peak - c.d_trail,
                              0.0, 0, Decision.LOCKOUT, True)

        # asymmetric, bounded update  (earn-back vs drawdown)
        r = s - c.s_star
        delta = c.alpha * r if r >= 0 else max(c.beta * r, -c.d_cap)
        self._t = _clip(self._t + delta)

        # high-water mark and trailing threshold
        self._peak = max(self._peak, self._t)
        theta = self._peak - c.d_trail

        # consistency: rolling volatility of returns
        self._returns.append(r)
        sigma = pstdev(self._returns) if len(self._returns) >= 2 else 0.0

        # privilege tier
        self._update_tier(self._t, sigma)

        # decision policy
        if s < c.s_crit or self._t < c.l_hard:
            decision = Decision.LOCKOUT
            self._locked = True
            self._tier = 0
        elif self._t < theta or self._t < c.tau_low:
            decision = Decision.CONTAIN
            self._tier = 0                      # privilege revoked while contained
        elif self._t < c.tau_high:
            decision = Decision.CHALLENGE
        else:
            decision = Decision.ALLOW

        return StepResult(s, self._t, self._peak, theta, sigma,
                          self._tier, decision, self._locked)

    def run(self, signals) -> list[StepResult]:
        return [self.step(s) for s in signals]


# --------------------------------------------------------------------------- #
#  Static baseline  (Jeong & Yang 2025 weighted snapshot)
# --------------------------------------------------------------------------- #
class StaticBaselineEngine:
    """
    Memoryless per-request decision on the SAME signal s_i:
        allow if s >= tau_high;  challenge if s >= tau_low;  else contain.
    No peak, no trailing threshold, no tier, no lockout -- which is precisely
    the set of dynamics this project adds.
    """
    def __init__(self, config: Optional[TrustConfig] = None):
        self.cfg = config or TrustConfig()

    def reset(self) -> None:
        pass

    def step(self, s: float) -> StepResult:
        c = self.cfg
        s = _clip(s)
        if s >= c.tau_high:
            d = Decision.ALLOW
        elif s >= c.tau_low:
            d = Decision.CHALLENGE
        else:
            d = Decision.CONTAIN
        return StepResult(s, s, s, float("-inf"), 0.0, 0, d, False)

    def run(self, signals) -> list[StepResult]:
        return [self.step(s) for s in signals]

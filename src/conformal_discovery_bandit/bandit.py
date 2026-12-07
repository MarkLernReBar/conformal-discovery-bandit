"""Closed-loop multi-channel discovery bandit, dead-band SPRT sequential log-odds funnel,
and Best-of-K diversity-capped utility selector.

All routines rely strictly on the Python 3.11+ standard library.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

ARM_ROSTERS = "A_rosters"
ARM_SCALE_QUERIES = "B_scale_queries"
ARM_REGISTRIES = "C_registries"
ARM_EXEMPLARS = "D_exemplars"

DEFAULT_BASE_ARMS: tuple[str, ...] = (
    ARM_ROSTERS,
    ARM_SCALE_QUERIES,
    ARM_REGISTRIES,
)
DEFAULT_DISCOVERY_ARMS: tuple[str, ...] = (
    ARM_ROSTERS,
    ARM_SCALE_QUERIES,
    ARM_REGISTRIES,
    ARM_EXEMPLARS,
)

DEFAULT_EXEMPLAR_MIN_SCORE = 0.92
DEFAULT_EXEMPLAR_MIN_COUNT = 5
DEFAULT_EXEMPLAR_BUDGET_CAP = 0.35
DEFAULT_EXPLORATION_FLOOR = 0.20

BanditStrategy = Literal["ucb", "thompson"]
SprtVerdict = Literal["accept", "reject", "continue"]


# ─── 1. Closed-Loop Multi-Channel Discovery Bandit ──────────────────────────


@dataclass
class ArmStats:
    """Per-channel Beta-Bernoulli yield statistics."""

    arm: str
    evaluated: int = 0
    admitted: int = 0
    alpha_prior: float = 1.0
    beta_prior: float = 1.0

    @property
    def alpha(self) -> float:
        return self.alpha_prior + max(0, self.admitted)

    @property
    def beta(self) -> float:
        rejected = max(0, self.evaluated - self.admitted)
        return self.beta_prior + rejected

    @property
    def posterior_mean(self) -> float:
        denom = self.alpha + self.beta
        return (self.alpha / denom) if denom > 0.0 else 0.5

    @property
    def empirical_yield(self) -> float:
        return (self.admitted / self.evaluated) if self.evaluated > 0 else 0.0

    def ucb_score(self, total_evaluated: int, *, exploration_c: float = 0.75) -> float:
        """Beta posterior mean plus Upper Confidence Bound exploration bonus."""
        n_total = max(2, total_evaluated + 1)
        bonus = exploration_c * math.sqrt(math.log(n_total) / (self.evaluated + 1.0))
        return self.posterior_mean + bonus

    def sample_thompson(self, rng: random.Random) -> float:
        return rng.betavariate(self.alpha, self.beta)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "evaluated": self.evaluated,
            "admitted": self.admitted,
            "empirical_yield": round(self.empirical_yield, 4),
            "posterior_mean": round(self.posterior_mean, 4),
            "alpha": round(self.alpha, 3),
            "beta": round(self.beta, 3),
        }


def select_bootstrap_exemplars(
    survivors: Sequence[Mapping[str, Any]],
    *,
    min_score: float = DEFAULT_EXEMPLAR_MIN_SCORE,
    min_count: int = DEFAULT_EXEMPLAR_MIN_COUNT,
) -> tuple[list[dict[str, Any]], bool]:
    """Select Round-1 highest-posterior survivors to unlock exemplar mining.

    Returns ``(exemplars, is_ready)`` where ``is_ready`` is True only when at least
    ``min_count`` unique non-excluded survivors achieve posterior score ``>= min_score``.
    """
    if min_count < 1:
        raise ValueError(f"min_count must be >= 1; got {min_count!r}")
    eligible: list[tuple[float, dict[str, Any]]] = []
    seen_keys: set[str] = set()
    for idx, row in enumerate(survivors):
        if bool(row.get("hard_excluded", False)):
            continue
        raw_p = row.get("score")
        if raw_p is None:
            raw_p = row.get("p_fit")
        if raw_p is None:
            raw_p = row.get("fit_posterior")
        if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float)):
            continue
        p_fit = float(raw_p)
        if not math.isfinite(p_fit) or p_fit < min_score:
            continue
        dedupe_key = str(
            row.get("entity_id")
            or row.get("id")
            or row.get("domain")
            or row.get("name")
            or f"row_{idx}"
        ).strip().lower()
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        eligible.append((p_fit, dict(row)))

    eligible.sort(
        key=lambda pair: (
            -pair[0],
            str(pair[1].get("entity_id") or pair[1].get("id") or ""),
        )
    )
    exemplars = [item for _, item in eligible]
    return exemplars, len(exemplars) >= min_count


def _allocate_largest_remainder(
    total: int,
    weights: Mapping[str, float],
    order: Sequence[str],
) -> dict[str, int]:
    """Deterministic largest-remainder integer allocation summing exactly to ``total``."""
    out = {k: 0 for k in order}
    if total <= 0 or not order:
        return out
    clean_w = {k: max(0.0, float(weights.get(k, 0.0))) for k in order}
    sum_w = sum(clean_w.values())
    if sum_w <= 0.0:
        clean_w = {k: 1.0 for k in order}
        sum_w = float(len(order))

    exact = {k: (total * clean_w[k] / sum_w) for k in order}
    floors = {k: int(math.floor(v)) for k, v in exact.items()}
    rem = total - sum(floors.values())
    ranked = sorted(
        order,
        key=lambda k: (-(exact[k] - floors[k]), -clean_w[k], order.index(k)),
    )
    for key in ranked[:rem]:
        floors[key] += 1
    return floors


class ChannelDiscoveryBandit:
    """Closed-loop multi-channel Beta/UCB + Thompson bandit with atomic rejection histograms."""

    def __init__(
        self,
        *,
        base_arms: Sequence[str] = DEFAULT_BASE_ARMS,
        exemplar_arm: str | None = ARM_EXEMPLARS,
        exploration_c: float = 0.75,
        exemplar_budget_cap: float = DEFAULT_EXEMPLAR_BUDGET_CAP,
        exploration_floor: float = DEFAULT_EXPLORATION_FLOOR,
        alpha_prior: float = 1.0,
        beta_prior: float = 1.0,
        seed: int | None = None,
    ) -> None:
        cleaned_base = tuple(dict.fromkeys(str(a).strip() for a in base_arms if str(a).strip()))
        if not cleaned_base:
            raise ValueError("base_arms must contain at least one non-empty arm name")
        if exemplar_arm is not None:
            ex_clean = str(exemplar_arm).strip()
            if not ex_clean:
                raise ValueError("exemplar_arm must be non-empty when provided")
            if ex_clean in cleaned_base:
                raise ValueError(f"exemplar_arm {ex_clean!r} cannot also appear in base_arms")
            all_arms = (*cleaned_base, ex_clean)
        else:
            ex_clean = None
            all_arms = cleaned_base

        if exploration_c < 0.0 or not math.isfinite(exploration_c):
            raise ValueError(f"exploration_c must be finite and >= 0; got {exploration_c!r}")
        if not (0.0 <= exploration_floor <= 0.80):
            raise ValueError(
                f"exploration_floor must lie in [0.0, 0.80]; got {exploration_floor!r}"
            )
        if not (0.0 <= exemplar_budget_cap <= 1.0):
            raise ValueError(
                f"exemplar_budget_cap must lie in [0.0, 1.0]; got {exemplar_budget_cap!r}"
            )
        if alpha_prior <= 0.0 or beta_prior <= 0.0:
            raise ValueError("alpha_prior and beta_prior must be > 0")

        self.base_arms: tuple[str, ...] = cleaned_base
        self.exemplar_arm: str | None = ex_clean
        self.arm_order: tuple[str, ...] = all_arms
        self.exploration_c = float(exploration_c)
        self.exemplar_budget_cap = float(exemplar_budget_cap)
        self.exploration_floor = float(exploration_floor)
        self._rng = random.Random(seed)
        self.arms: dict[str, ArmStats] = {
            arm: ArmStats(arm=arm, alpha_prior=alpha_prior, beta_prior=beta_prior)
            for arm in all_arms
        }
        self.rejection_histogram: Counter[str] = Counter()
        self.arm_rejection_histograms: dict[str, Counter[str]] = {
            arm: Counter() for arm in all_arms
        }
        self.bootstrap_exemplars: list[dict[str, Any]] = []
        self._exemplar_min_count: int = DEFAULT_EXEMPLAR_MIN_COUNT

    @property
    def total_evaluated(self) -> int:
        return sum(stat.evaluated for stat in self.arms.values())

    @property
    def total_admitted(self) -> int:
        return sum(stat.admitted for stat in self.arms.values())

    @property
    def has_ready_exemplars(self) -> bool:
        return (
            self.exemplar_arm is not None
            and len(self.bootstrap_exemplars) >= self._exemplar_min_count
        )

    def update_bootstrap_exemplars(
        self,
        survivors: Sequence[Mapping[str, Any]],
        *,
        min_score: float = DEFAULT_EXEMPLAR_MIN_SCORE,
        min_count: int = DEFAULT_EXEMPLAR_MIN_COUNT,
    ) -> bool:
        """Bootstrap the exemplar arm from Round-1 high-posterior survivors."""
        self._exemplar_min_count = max(1, int(min_count))
        exemplars, ready = select_bootstrap_exemplars(
            survivors,
            min_score=min_score,
            min_count=self._exemplar_min_count,
        )
        self.bootstrap_exemplars = exemplars if ready else []
        return ready

    def record_outcome(
        self,
        arm: str,
        *,
        admitted: bool,
        rejection_reasons: Sequence[str] | None = None,
        rejection_reason: str | None = None,
    ) -> None:
        """Record one candidate evaluation for ``arm`` and increment atomic rejection codes."""
        if arm not in self.arms:
            raise ValueError(f"Unknown discovery arm {arm!r}; expected one of {self.arm_order}")
        stat = self.arms[arm]
        stat.evaluated += 1
        if admitted:
            stat.admitted += 1
            return

        reasons: list[str] = []
        if rejection_reasons:
            reasons.extend(str(code).strip() for code in rejection_reasons if str(code).strip())
        if rejection_reason and str(rejection_reason).strip():
            reasons.append(str(rejection_reason).strip())
        for code in reasons:
            self.rejection_histogram[code] += 1
            self.arm_rejection_histograms[arm][code] += 1

    def record_batch(
        self,
        arm: str,
        *,
        evaluated: int,
        admitted: int,
        rejection_reasons: Mapping[str, int] | Sequence[str] | None = None,
    ) -> None:
        """Record batch yield statistics and atomic rejection counts for ``arm``."""
        if arm not in self.arms:
            raise ValueError(f"Unknown discovery arm {arm!r}; expected one of {self.arm_order}")
        if evaluated < 0 or admitted < 0 or admitted > evaluated:
            raise ValueError(
                f"Invalid batch counts: evaluated={evaluated}, admitted={admitted}"
            )
        stat = self.arms[arm]
        stat.evaluated += evaluated
        stat.admitted += admitted
        if isinstance(rejection_reasons, Mapping):
            for code, count in rejection_reasons.items():
                cleaned = str(code).strip()
                if cleaned and count > 0:
                    self.rejection_histogram[cleaned] += int(count)
                    self.arm_rejection_histograms[arm][cleaned] += int(count)
        elif rejection_reasons:
            for code in rejection_reasons:
                cleaned = str(code).strip()
                if cleaned:
                    self.rejection_histogram[cleaned] += 1
                    self.arm_rejection_histograms[arm][cleaned] += 1

    def top_rejection_reasons(self, top_k: int = 5) -> list[tuple[str, int]]:
        """Return the ``top_k`` atomic rejection codes sorted by frequency descending."""
        return self.rejection_histogram.most_common(max(1, int(top_k)))

    def winning_arms(self, *, top_k: int = 2, include_unexplored: bool = False) -> list[str]:
        """Return highest-yield arms ordered by posterior mean, then admitted count."""
        candidates = [
            stat
            for stat in self.arms.values()
            if include_unexplored or stat.evaluated > 0
        ]
        if not candidates:
            return list(self.base_arms[: max(1, top_k)])
        candidates.sort(
            key=lambda s: (-s.posterior_mean, -s.admitted, self.arm_order.index(s.arm))
        )
        return [s.arm for s in candidates[: max(1, top_k)]]

    def select_arm(
        self,
        *,
        strategy: BanditStrategy = "ucb",
        include_exemplar: bool | None = None,
    ) -> str:
        """Select a single discovery channel while preserving floor exploration and exemplar cap."""
        use_exemplar = (
            self.has_ready_exemplars if include_exemplar is None else bool(include_exemplar)
        )
        active: list[str] = list(self.base_arms)
        if use_exemplar and self.exemplar_arm is not None:
            active.append(self.exemplar_arm)

        # Cold-start warm-up: visit every active arm at least once before exploiting.
        unseen = [arm for arm in active if self.arms[arm].evaluated == 0]
        if unseen:
            return unseen[0]

        total = self.total_evaluated
        next_total = total + 1

        # Enforce per-base-arm exploration floor so weak early variance cannot starve a channel.
        min_base_share = self.exploration_floor / len(self.base_arms)
        starved = [
            arm
            for arm in self.base_arms
            if (self.arms[arm].evaluated / next_total) < min_base_share
        ]
        if starved:
            starved.sort(key=lambda a: (self.arms[a].evaluated, self.base_arms.index(a)))
            return starved[0]

        # Enforce exemplar share cap.
        eligible = list(active)
        if (
            self.exemplar_arm is not None
            and self.exemplar_arm in eligible
            and ((self.arms[self.exemplar_arm].evaluated + 1) / next_total)
            > self.exemplar_budget_cap
        ):
            eligible.remove(self.exemplar_arm)

        scored: list[tuple[float, int, str]] = []
        for arm in eligible:
            stat = self.arms[arm]
            score = (
                stat.sample_thompson(self._rng)
                if strategy == "thompson"
                else stat.ucb_score(total, exploration_c=self.exploration_c)
            )
            scored.append((score, -self.arm_order.index(arm), arm))
        scored.sort(reverse=True)
        return scored[0][2]

    def allocate_round_quotas(
        self,
        total_slots: int,
        round_idx: int,
        *,
        has_exemplars: bool | None = None,
        strategy: BanditStrategy = "ucb",
    ) -> dict[str, int]:
        """Allocate exact integer per-arm discovery slots summing to ``total_slots``.

        Invariants:
        - Round 1 (``round_idx <= 1``): balanced across base arms (exemplar arm = 0).
        - Round 2+: reserves at least ``exploration_floor`` across base arms, shifts the
          remaining budget toward high-yield arms via UCB or Thompson sampling, and caps
          the exemplar arm strictly at ``floor(exemplar_budget_cap * total_slots)``.
        """
        if total_slots < 0:
            raise ValueError(f"total_slots must be >= 0; got {total_slots!r}")
        alloc: dict[str, int] = {arm: 0 for arm in self.arm_order}
        if total_slots == 0:
            return alloc

        if round_idx <= 1:
            base_share = total_slots // len(self.base_arms)
            rem = total_slots % len(self.base_arms)
            for idx, arm in enumerate(self.base_arms):
                alloc[arm] = base_share + (1 if idx < rem else 0)
            return alloc

        explore_total = min(total_slots, math.ceil(self.exploration_floor * total_slots))
        if total_slots >= len(self.base_arms) * 3:
            explore_total = min(total_slots, max(len(self.base_arms), explore_total))
        base_by_need = sorted(
            self.base_arms,
            key=lambda a: (self.arms[a].evaluated, self.base_arms.index(a)),
        )
        exp_base = explore_total // len(self.base_arms)
        exp_rem = explore_total % len(self.base_arms)
        for idx, arm in enumerate(base_by_need):
            alloc[arm] += exp_base + (1 if idx < exp_rem else 0)

        remaining = total_slots - sum(alloc.values())
        if remaining <= 0:
            return alloc

        use_exemplars = (
            self.has_ready_exemplars if has_exemplars is None else bool(has_exemplars)
        )
        active_arms: list[str] = list(self.base_arms)
        if use_exemplars and self.exemplar_arm is not None:
            active_arms.append(self.exemplar_arm)

        total_eval = self.total_evaluated
        raw_scores: dict[str, float] = {}
        for arm in active_arms:
            stat = self.arms[arm]
            score = (
                stat.sample_thompson(self._rng)
                if strategy == "thompson"
                else stat.ucb_score(total_eval, exploration_c=self.exploration_c)
            )
            raw_scores[arm] = max(1e-4, score) ** 2

        if (
            use_exemplars
            and self.exemplar_arm is not None
            and self.arms[self.exemplar_arm].evaluated == 0
        ):
            base_mean = sum(raw_scores[a] for a in self.base_arms) / len(self.base_arms)
            raw_scores[self.exemplar_arm] = max(raw_scores[self.exemplar_arm], base_mean)

        exploit = _allocate_largest_remainder(remaining, raw_scores, active_arms)

        if use_exemplars and self.exemplar_arm is not None:
            max_ex = int(math.floor(self.exemplar_budget_cap * total_slots))
            if exploit[self.exemplar_arm] > max_ex:
                overflow = exploit[self.exemplar_arm] - max_ex
                exploit[self.exemplar_arm] = max_ex
                base_weights = {a: raw_scores[a] for a in self.base_arms}
                extra_base = _allocate_largest_remainder(overflow, base_weights, self.base_arms)
                for arm in self.base_arms:
                    exploit[arm] += extra_base[arm]

        for arm in active_arms:
            alloc[arm] += exploit[arm]
        return alloc

    def summary(self) -> dict[str, Any]:
        return {
            "total_evaluated": self.total_evaluated,
            "total_admitted": self.total_admitted,
            "arms": {arm: stat.to_dict() for arm, stat in self.arms.items()},
            "rejection_histogram": dict(self.rejection_histogram.most_common()),
            "bootstrap_exemplars_count": len(self.bootstrap_exemplars),
            "has_ready_exemplars": self.has_ready_exemplars,
        }


# ─── 2. Dead-Band Sequential Probability Ratio Test (SPRT) Funnel ───────────


def update_log_odds(
    prior_log_odds: float,
    p_met: float,
    p_viol: float,
    p_not_stated: float,
    *,
    dead_band: float = 0.60,
    eps: float = 1e-3,
    max_step: float = 4.0,
) -> float:
    """Dead-band sequential log-odds update.

    Contributes exact ``Delta-L = 0`` whenever ``p_not_stated >= dead_band`` so silent
    or uninformative observations never penalize a valid candidate. Outside the dead band,
    updates via clamped ``log(p_met / p_viol)``.
    """
    prior = float(prior_log_odds)
    if float(p_not_stated) >= float(dead_band):
        return prior
    floor = max(1e-6, min(0.25, float(eps)))
    pm = min(1.0 - floor, max(floor, float(p_met)))
    pv = min(1.0 - floor, max(floor, float(p_viol)))
    delta = math.log(pm / pv)
    cap = max(0.1, float(max_step))
    delta = max(-cap, min(cap, delta))
    return prior + delta


@dataclass(frozen=True)
class SprtResult:
    """Outcome of running a dead-band sequential log-odds funnel over observations."""

    log_odds: float
    posterior_probability: float
    verdict: SprtVerdict
    steps_evaluated: int
    dead_band_skips: int
    stopped_early: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_odds": round(self.log_odds, 6),
            "posterior_probability": round(self.posterior_probability, 6),
            "verdict": self.verdict,
            "steps_evaluated": self.steps_evaluated,
            "dead_band_skips": self.dead_band_skips,
            "stopped_early": self.stopped_early,
        }


@dataclass(frozen=True)
class SprtFunnel:
    """Dead-band Sequential Probability Ratio Test (SPRT) triage funnel."""

    dead_band: float = 0.60
    eps: float = 1e-3
    max_step: float = 4.0
    upper_threshold: float = 2.2
    lower_threshold: float = -2.2

    def __post_init__(self) -> None:
        if not (0.0 < self.dead_band <= 1.0):
            raise ValueError(f"dead_band must lie in (0, 1]; got {self.dead_band!r}")
        if not (0.0 < self.eps < 0.5):
            raise ValueError(f"eps must lie in (0, 0.5); got {self.eps!r}")
        if self.max_step <= 0.0 or not math.isfinite(self.max_step):
            raise ValueError(f"max_step must be finite and > 0; got {self.max_step!r}")
        if self.lower_threshold >= self.upper_threshold:
            raise ValueError(
                f"lower_threshold ({self.lower_threshold}) must be < "
                f"upper_threshold ({self.upper_threshold})"
            )

    @classmethod
    def from_error_rates(
        cls,
        *,
        alpha: float = 0.05,
        beta: float = 0.10,
        dead_band: float = 0.60,
        eps: float = 1e-3,
        max_step: float = 4.0,
    ) -> SprtFunnel:
        """Build Wald thresholds ``log((1 - beta) / alpha)`` and ``log(beta / (1 - alpha))``."""
        if not (0.0 < alpha < 0.5) or not (0.0 < beta < 0.5):
            raise ValueError(f"alpha and beta must lie in (0, 0.5); got alpha={alpha}, beta={beta}")
        upper = math.log((1.0 - beta) / alpha)
        lower = math.log(beta / (1.0 - alpha))
        return cls(
            dead_band=dead_band,
            eps=eps,
            max_step=max_step,
            upper_threshold=upper,
            lower_threshold=lower,
        )

    @staticmethod
    def prior_from_probability(p: float, *, eps: float = 1e-3) -> float:
        clamped = min(1.0 - eps, max(eps, float(p)))
        return math.log(clamped / (1.0 - clamped))

    @staticmethod
    def posterior_probability(log_odds: float) -> float:
        clamped = max(-30.0, min(30.0, float(log_odds)))
        return 1.0 / (1.0 + math.exp(-clamped))

    def update(
        self,
        prior_log_odds: float,
        p_met: float,
        p_viol: float,
        p_not_stated: float,
        *,
        dead_band: float | None = None,
    ) -> float:
        db = self.dead_band if dead_band is None else float(dead_band)
        return update_log_odds(
            prior_log_odds,
            p_met,
            p_viol,
            p_not_stated,
            dead_band=db,
            eps=self.eps,
            max_step=self.max_step,
        )

    def decide(self, log_odds: float) -> SprtVerdict:
        if log_odds >= self.upper_threshold:
            return "accept"
        if log_odds <= self.lower_threshold:
            return "reject"
        return "continue"

    def evaluate_sequence(
        self,
        prior_log_odds: float,
        observations: Sequence[tuple[float, float, float]],
    ) -> SprtResult:
        """Sequentially update over ``(p_met, p_viol, p_not_stated)`` tuples, stopping on hit."""
        cur = float(prior_log_odds)
        steps = 0
        skips = 0
        total_obs = len(observations)
        for p_met, p_viol, p_not_stated in observations:
            if float(p_not_stated) >= self.dead_band:
                skips += 1
            cur = self.update(cur, p_met, p_viol, p_not_stated)
            steps += 1
            verdict = self.decide(cur)
            if verdict != "continue":
                return SprtResult(
                    log_odds=cur,
                    posterior_probability=self.posterior_probability(cur),
                    verdict=verdict,
                    steps_evaluated=steps,
                    dead_band_skips=skips,
                    stopped_early=(steps < total_obs),
                )
        return SprtResult(
            log_odds=cur,
            posterior_probability=self.posterior_probability(cur),
            verdict=self.decide(cur),
            steps_evaluated=steps,
            dead_band_skips=skips,
            stopped_early=False,
        )


# ─── 3. Best-of-K Diversity-Capped Utility Selector ─────────────────────────


def _clamp01(value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        return 0.0
    return min(1.0, max(0.0, val))


def compute_candidate_utility(
    p_fit: float,
    p_scale_proven: float,
    field_fill: float,
    expected_tier: float,
) -> float:
    """Compute candidate utility: ``p_fit * p_scale_proven * (0.60 + 0.25*fill + 0.15*tier)``."""
    return (
        _clamp01(p_fit)
        * _clamp01(p_scale_proven)
        * (0.60 + 0.25 * _clamp01(field_fill) + 0.15 * _clamp01(expected_tier))
    )


def compute_eval_pool_size(target: int) -> int:
    """Compute evaluation pool size ``K`` for small-pilot oversampling vs streaming regimes."""
    t = max(0, int(target))
    if t == 0:
        return 0
    if t <= 30:
        return min(t + 10, math.ceil(1.5 * t))
    if t >= 50:
        return t
    extra = round((50 - t) * 10 / 20)
    return t + max(0, int(extra))


def _normalize_source_key(candidate: Mapping[str, Any]) -> str:
    raw = str(
        candidate.get("source_key")
        or candidate.get("roster_url")
        or candidate.get("source_url")
        or ""
    ).strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    if parts.scheme and parts.hostname:
        return urlunsplit(
            (parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/") or "/", "", "")
        )
    return raw.lower().rstrip("/")


def select_best_of_k(
    candidates: Sequence[Mapping[str, Any]],
    *,
    target: int,
    min_utility: float = 0.40,
    max_source_share: float = 0.35,
    allow_backfill: bool = False,
) -> list[dict[str, Any]]:
    """Rank verified candidates by utility with a per-source diversity cap.

    Deduplicates candidates by ``entity_id`` / ``id`` / ``domain``, drops entries below
    ``min_utility`` or with ``hard_excluded=True``, and caps each source at
    ``max(1, floor(max_source_share * target))`` unless ``allow_backfill=True``.
    """
    limit = max(0, int(target))
    if limit == 0 or not candidates:
        return []
    if not (0.0 < max_source_share <= 1.0):
        raise ValueError(f"max_source_share must lie in (0, 1]; got {max_source_share!r}")

    scored: dict[str, tuple[float, dict[str, Any]]] = {}
    for idx, row in enumerate(candidates):
        if bool(row.get("hard_excluded", False)):
            continue
        has_components = all(
            row.get(k) is not None
            for k in ("p_fit", "p_scale_proven", "field_fill", "expected_tier")
        )
        if has_components:
            util = compute_candidate_utility(
                float(row["p_fit"]),
                float(row["p_scale_proven"]),
                float(row["field_fill"]),
                float(row["expected_tier"]),
            )
        elif row.get("utility") is not None:
            util = _clamp01(float(row["utility"]))
        else:
            util = compute_candidate_utility(
                float(row.get("p_fit", 0.0)),
                float(row.get("p_scale_proven", 0.0)),
                float(row.get("field_fill", 0.0)),
                float(row.get("expected_tier", 0.0)),
            )
        if util < float(min_utility):
            continue

        dedupe_key = str(
            row.get("entity_id") or row.get("id") or row.get("domain") or f"row_{idx}"
        ).strip().lower()
        copy_row = dict(row)
        copy_row["utility"] = round(util, 6)
        prev = scored.get(dedupe_key)
        if prev is None or util > prev[0]:
            scored[dedupe_key] = (util, copy_row)

    ranked = sorted(scored.items(), key=lambda item: (-item[1][0], item[0]))
    per_source_cap = max(1, int(math.floor(float(max_source_share) * limit)))
    source_counts: Counter[str] = Counter()
    selected: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []

    for _, (_, item) in ranked:
        if len(selected) >= limit:
            break
        source_key = _normalize_source_key(item)
        if source_key and source_counts[source_key] >= per_source_cap:
            deferred.append(item)
            continue
        if source_key:
            source_counts[source_key] += 1
        selected.append(item)

    if allow_backfill and len(selected) < limit and deferred:
        for item in deferred:
            if len(selected) >= limit:
                break
            selected.append(item)

    return selected

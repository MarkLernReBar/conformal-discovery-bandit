"""Cold-start finite-sample conformal threshold calibration, label-free 3-way pilot diagnostics,
and robust cohort 10x ratio outlier shielding.

All routines rely strictly on the Python 3.11+ standard library.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

_NUMBER_RE = re.compile(
    r"^\s*[\$~approx\s]*([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)"
    r"\s*([kKmMbB])?\s*\+?\s*$"
)
_SUFFIX_MULT: dict[str, float] = {"k": 1e3, "m": 1e6, "b": 1e9}

DEFAULT_RATIO_PAIRS: tuple[tuple[str, str], ...] = (
    ("revenue", "employees"),
    ("units", "employees"),
    ("volume", "employees"),
    ("locations", "employees"),
)

PilotHealthKind = Literal[
    "healthy",
    "insufficient_pilot",
    "ambiguous_collapse",
    "negative_collapse",
    "positive_collapse",
]

PredicateDiagnosisKind = Literal[
    "healthy",
    "symbolic_binding_mismatch",
    "retrieval_starvation",
    "genuinely_unobservable",
    "needs_diagnostic_probe",
    "marginal_coverage",
]

UnknownPolicy = Literal["neutral", "conservative", "exclude"]


def shannon_entropy(probs: Mapping[str, float] | Sequence[float]) -> float:
    """Natural-log Shannon entropy ``H(p) = -sum p_i ln(p_i)`` over positive weights."""
    raw = list(probs.values()) if isinstance(probs, Mapping) else list(probs)
    vals = [
        float(v)
        for v in raw
        if isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(float(v))
        and float(v) > 0.0
    ]
    total = sum(vals)
    if total <= 0.0:
        return 0.0
    entropy = 0.0
    for val in vals:
        p = val / total
        if p > 0.0:
            entropy -= p * math.log(p)
    return max(0.0, entropy)


def wilson_lower_bound(successes: int, trials: int, *, z: float = 1.28155) -> float:
    """One-sided Wilson score lower bound (default ``z=1.28155`` for 90% confidence)."""
    if trials <= 0 or successes <= 0:
        return 0.0
    bounded = min(successes, trials)
    p_hat = bounded / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = p_hat + z2 / (2.0 * trials)
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * trials)) / trials)
    return max(0.0, (center - margin) / denom)


def _parse_labeled_scores(
    labeled_scores: Sequence[tuple[float, bool] | Mapping[str, Any]],
) -> list[tuple[float, bool]]:
    parsed: list[tuple[float, bool]] = []
    for row in labeled_scores:
        raw_score: Any
        raw_pos: Any
        if isinstance(row, Mapping):
            raw_score = row.get("score")
            raw_pos = row.get("is_positive")
        elif isinstance(row, (tuple, list)) and len(row) >= 2:
            raw_score, raw_pos = row[0], row[1]
        else:
            continue
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            continue
        score = float(raw_score)
        if not math.isfinite(score):
            continue
        parsed.append((score, bool(raw_pos)))
    return parsed


def compute_brier_score(
    labeled_scores: Sequence[tuple[float, bool] | Mapping[str, Any]],
) -> float:
    """Mean squared probability error ``mean((p - y)^2)`` over ``[0.0, 1.0]``."""
    rows = _parse_labeled_scores(labeled_scores)
    if not rows:
        return 0.0
    total = 0.0
    for score, is_pos in rows:
        clamped = min(1.0, max(0.0, score))
        total += (clamped - (1.0 if is_pos else 0.0)) ** 2
    return round(total / len(rows), 6)


def compute_ece(
    labeled_scores: Sequence[tuple[float, bool] | Mapping[str, Any]],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE), Brier score, and reliability bins."""
    rows = _parse_labeled_scores(labeled_scores)
    bins_count = max(2, min(50, int(n_bins)))
    if not rows:
        return {"ece": 0.0, "brier": 0.0, "n": 0, "bins": []}

    buckets: list[list[tuple[float, float]]] = [[] for _ in range(bins_count)]
    for score, is_pos in rows:
        clamped = min(1.0, max(0.0, score))
        idx = min(bins_count - 1, int(clamped * bins_count))
        buckets[idx].append((clamped, 1.0 if is_pos else 0.0))

    total_n = len(rows)
    ece = 0.0
    bin_summaries: list[dict[str, Any]] = []
    for idx, bucket in enumerate(buckets):
        if not bucket:
            continue
        lo = round(idx / bins_count, 4)
        hi = round((idx + 1) / bins_count, 4)
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        gap = abs(avg_conf - avg_acc)
        ece += (len(bucket) / total_n) * gap
        bin_summaries.append(
            {
                "bin": f"[{lo:.2f},{hi:.2f})",
                "count": len(bucket),
                "avg_confidence": round(avg_conf, 4),
                "empirical_accuracy": round(avg_acc, 4),
                "abs_gap": round(gap, 4),
            }
        )

    return {
        "ece": round(ece, 6),
        "brier": compute_brier_score(rows),
        "n": total_n,
        "bins": bin_summaries,
    }


# ─── 1. Finite-Sample Conformal / Neyman-Pearson Threshold Calibration ──────


@dataclass(frozen=True)
class ThresholdCalibration:
    """Calibrated admission threshold and finite-sample precision/FDR diagnostics."""

    tau_admit: float
    tau_reject: float
    target_precision: float
    target_fdr: float
    empirical_precision: float
    conservative_precision: float
    conservative_fdr: float
    wilson_lower_bound: float
    recall: float
    sample_size: int
    admitted_count: int
    calibrated: bool
    bound_met: bool
    fallback_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tau_admit": round(self.tau_admit, 6),
            "tau_reject": round(self.tau_reject, 6),
            "target_precision": round(self.target_precision, 6),
            "target_fdr": round(self.target_fdr, 6),
            "empirical_precision": round(self.empirical_precision, 6),
            "conservative_precision": round(self.conservative_precision, 6),
            "conservative_fdr": round(self.conservative_fdr, 6),
            "wilson_lower_bound": round(self.wilson_lower_bound, 6),
            "recall": round(self.recall, 6),
            "sample_size": self.sample_size,
            "admitted_count": self.admitted_count,
            "calibrated": self.calibrated,
            "bound_met": self.bound_met,
            "fallback_reason": self.fallback_reason,
        }


def calibrate_tau_admit(
    labeled_scores: Sequence[tuple[float, bool] | Mapping[str, Any]],
    *,
    target_precision: float = 0.90,
    default_tau_admit: float = 0.70,
    default_tau_reject: float = 0.80,
    min_samples: int = 6,
    rejection_scores: Sequence[tuple[float, bool] | Mapping[str, Any]] | None = None,
) -> ThresholdCalibration:
    """Calibrate admission threshold ``tau_admit`` under a finite-sample conservative FDR bound.

    For every candidate threshold ``tau``, let ``k`` be the admitted count and ``tp`` the
    admitted positives (``fp = k - tp``). The split-conformal finite-sample ``(k + 1)``
    correction computes:

    - ``conservative_precision = tp / (k + 1)``
    - ``conservative_fdr = (fp + 1) / (k + 1) = 1 - conservative_precision``

    Among thresholds satisfying ``conservative_precision >= target_precision``, this returns
    the threshold maximizing recall (breaking equal-recall ties by choosing the highest
    threshold for the cleanest margin against false positives). When ``n < min_samples``
    or no positive examples exist, it falls back safely to ``default_tau_admit``.
    """
    if (
        isinstance(target_precision, bool)
        or not math.isfinite(target_precision)
        or not (0.0 < float(target_precision) < 1.0)
    ):
        raise ValueError(f"target_precision must lie strictly in (0, 1); got {target_precision!r}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be >= 1; got {min_samples!r}")

    target_p = float(target_precision)
    target_fdr = 1.0 - target_p
    rows = _parse_labeled_scores(labeled_scores)
    n = len(rows)

    tau_reject_cal = float(default_tau_reject)
    if rejection_scores is not None:
        rej_parsed = _parse_labeled_scores(rejection_scores)
        if len(rej_parsed) >= min_samples:
            rej_cal = calibrate_tau_admit(
                rej_parsed,
                target_precision=target_p,
                default_tau_admit=default_tau_reject,
                default_tau_reject=default_tau_reject,
                min_samples=min_samples,
            )
            if rej_cal.calibrated:
                tau_reject_cal = rej_cal.tau_admit

    if n < min_samples:
        return ThresholdCalibration(
            tau_admit=float(default_tau_admit),
            tau_reject=tau_reject_cal,
            target_precision=target_p,
            target_fdr=target_fdr,
            empirical_precision=0.0,
            conservative_precision=0.0,
            conservative_fdr=1.0,
            wilson_lower_bound=0.0,
            recall=0.0,
            sample_size=n,
            admitted_count=0,
            calibrated=False,
            bound_met=False,
            fallback_reason=f"insufficient_samples:{n}<{min_samples}",
        )

    total_pos = sum(1 for _, is_pos in rows if is_pos)
    if total_pos == 0:
        return ThresholdCalibration(
            tau_admit=float(default_tau_admit),
            tau_reject=tau_reject_cal,
            target_precision=target_p,
            target_fdr=target_fdr,
            empirical_precision=0.0,
            conservative_precision=0.0,
            conservative_fdr=1.0,
            wilson_lower_bound=0.0,
            recall=0.0,
            sample_size=n,
            admitted_count=0,
            calibrated=False,
            bound_met=False,
            fallback_reason="no_positive_examples",
        )

    unique_scores = sorted({s for s, _ in rows})
    candidates: list[float] = list(unique_scores)
    for left, right in zip(unique_scores, unique_scores[1:], strict=False):
        candidates.append((left + right) / 2.0)
    candidates = sorted(set(candidates))

    stats_list: list[tuple[float, int, int, float, float, float, float]] = []
    for tau in candidates:
        admitted = [is_pos for s, is_pos in rows if s >= tau]
        k = len(admitted)
        if k == 0:
            continue
        tp = sum(1 for is_pos in admitted if is_pos)
        emp_p = tp / k
        cons_p = tp / (k + 1.0)
        w_lb = wilson_lower_bound(tp, k)
        rec = tp / total_pos
        stats_list.append((tau, k, tp, emp_p, cons_p, w_lb, rec))

    meeting_bound = [st for st in stats_list if st[4] >= target_p - 1e-12]
    if meeting_bound:
        best_recall = max(st[6] for st in meeting_bound)
        top_recall = [st for st in meeting_bound if st[6] == best_recall]
        chosen = max(top_recall, key=lambda st: st[0])
        tau, k, _tp, emp_p, cons_p, w_lb, rec = chosen
        return ThresholdCalibration(
            tau_admit=round(tau, 6),
            tau_reject=tau_reject_cal,
            target_precision=target_p,
            target_fdr=target_fdr,
            empirical_precision=emp_p,
            conservative_precision=cons_p,
            conservative_fdr=1.0 - cons_p,
            wilson_lower_bound=w_lb,
            recall=rec,
            sample_size=n,
            admitted_count=k,
            calibrated=True,
            bound_met=True,
            fallback_reason="",
        )

    # Tiny-sample conservative fallback when max attainable tp / (k + 1) < target_precision.
    min_admit_k = min(2, total_pos)
    meeting_empirical = [
        st for st in stats_list if st[3] >= target_p - 1e-12 and st[1] >= min_admit_k
    ]
    pool = meeting_empirical if meeting_empirical else stats_list
    best_metric = max((st[4], st[3], st[6]) for st in pool)
    tied = [st for st in pool if (st[4], st[3], st[6]) == best_metric]
    best = max(tied, key=lambda st: st[0])
    tau, k, _tp, emp_p, cons_p, w_lb, rec = best
    final_tau = tau if emp_p >= target_p - 1e-12 else max(tau, float(default_tau_admit))
    return ThresholdCalibration(
        tau_admit=round(final_tau, 6),
        tau_reject=tau_reject_cal,
        target_precision=target_p,
        target_fdr=target_fdr,
        empirical_precision=emp_p,
        conservative_precision=cons_p,
        conservative_fdr=1.0 - cons_p,
        wilson_lower_bound=w_lb,
        recall=rec,
        sample_size=n,
        admitted_count=k,
        calibrated=True,
        bound_met=False,
        fallback_reason="finite_sample_bound_unattainable_used_best_conservative",
    )


# ─── 2. Label-Free 3-Way Pilot Separation & Predicate Diagnostics ───────────


@dataclass(frozen=True)
class PilotSeparationReport:
    """Label-free 3-way pilot score-mass health report before full budget commitment."""

    pilot_size: int
    positive_mass: float
    ambiguous_mass: float
    negative_mass: float
    positive_count: int
    ambiguous_count: int
    negative_count: int
    low_threshold: float
    high_threshold: float
    mass_entropy: float
    separation_gap: float
    health: PilotHealthKind
    safe_to_scale: bool
    recommended_action: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pilot_size": self.pilot_size,
            "positive_mass": round(self.positive_mass, 4),
            "ambiguous_mass": round(self.ambiguous_mass, 4),
            "negative_mass": round(self.negative_mass, 4),
            "positive_count": self.positive_count,
            "ambiguous_count": self.ambiguous_count,
            "negative_count": self.negative_count,
            "low_threshold": self.low_threshold,
            "high_threshold": self.high_threshold,
            "mass_entropy": round(self.mass_entropy, 4),
            "separation_gap": round(self.separation_gap, 4),
            "health": self.health,
            "safe_to_scale": self.safe_to_scale,
            "recommended_action": self.recommended_action,
        }


def diagnose_pilot_separation(
    scores: Sequence[float],
    *,
    low_threshold: float = 0.35,
    high_threshold: float = 0.65,
    min_pilot_size: int = 15,
    max_ambiguous_mass: float = 0.50,
    min_positive_mass: float = 0.05,
    min_negative_mass: float = 0.05,
) -> PilotSeparationReport:
    """Measure label-free 3-way probability-mass health on a cold-start pilot cohort.

    Partitions finite scores in ``[0, 1]`` into three regions:

    - negative mass: ``score <= low_threshold``
    - ambiguous mass: ``low_threshold < score < high_threshold``
    - positive mass: ``score >= high_threshold``

    Flags ``ambiguous_collapse``, ``negative_collapse``, ``positive_collapse``, or
    ``insufficient_pilot`` before scaling pipeline spend.
    """
    if not (0.0 < low_threshold < high_threshold < 1.0):
        raise ValueError(
            "Thresholds must satisfy 0.0 < low_threshold < high_threshold < 1.0; "
            f"got low={low_threshold!r}, high={high_threshold!r}"
        )
    if min_pilot_size < 1:
        raise ValueError(f"min_pilot_size must be >= 1; got {min_pilot_size!r}")

    clean = [
        min(1.0, max(0.0, float(s)))
        for s in scores
        if isinstance(s, (int, float)) and not isinstance(s, bool) and math.isfinite(float(s))
    ]
    n = len(clean)
    pos_scores = [s for s in clean if s >= high_threshold]
    neg_scores = [s for s in clean if s <= low_threshold]
    amb_scores = [s for s in clean if low_threshold < s < high_threshold]

    pos_n = len(pos_scores)
    amb_n = len(amb_scores)
    neg_n = len(neg_scores)

    pos_mass = (pos_n / n) if n > 0 else 0.0
    amb_mass = (amb_n / n) if n > 0 else 0.0
    neg_mass = (neg_n / n) if n > 0 else 0.0
    entropy = shannon_entropy([pos_mass, amb_mass, neg_mass]) if n > 0 else 0.0
    sep_gap = (
        (sum(pos_scores) / pos_n) - (sum(neg_scores) / neg_n)
        if pos_n > 0 and neg_n > 0
        else 0.0
    )

    health: PilotHealthKind
    action: str
    if n < min_pilot_size:
        health = "insufficient_pilot"
        action = f"collect_more_pilot_samples:{n}<{min_pilot_size}"
    elif amb_mass >= max_ambiguous_mass:
        health = "ambiguous_collapse"
        action = "halt_scale_and_inspect_feature_or_prompt_discriminability"
    elif pos_mass < min_positive_mass:
        health = "negative_collapse"
        action = "halt_scale_and_diagnose_channel_or_predicate_starvation"
    elif neg_mass < min_negative_mass:
        health = "positive_collapse"
        action = "halt_scale_and_tighten_overly_permissive_rubric"
    else:
        health = "healthy"
        action = "proceed_to_scaled_discovery"

    return PilotSeparationReport(
        pilot_size=n,
        positive_mass=pos_mass,
        ambiguous_mass=amb_mass,
        negative_mass=neg_mass,
        positive_count=pos_n,
        ambiguous_count=amb_n,
        negative_count=neg_n,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
        mass_entropy=entropy,
        separation_gap=sep_gap,
        health=health,
        safe_to_scale=(health == "healthy"),
        recommended_action=action,
    )


@dataclass(frozen=True)
class PredicateDiagnostic:
    """Root-cause diagnosis for one starved or healthy predicate over a pilot batch."""

    predicate_id: str
    diagnosis: PredicateDiagnosisKind
    recommended_action: str
    symbolic_met_rate: float
    semantic_met_rate: float
    probe_tested: int = 0
    probe_recovered: int = 0
    probe_not_stated: int = 0
    auto_apply_safe: bool = False
    rule_weakened: bool = False
    applied_policy: str | None = None
    retrieval_boost_multiplier: float = 1.0
    open_decision: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "predicate_id": self.predicate_id,
            "diagnosis": self.diagnosis,
            "recommended_action": self.recommended_action,
            "symbolic_met_rate": round(self.symbolic_met_rate, 4),
            "semantic_met_rate": round(self.semantic_met_rate, 4),
            "probe_tested": self.probe_tested,
            "probe_recovered": self.probe_recovered,
            "probe_not_stated": self.probe_not_stated,
            "auto_apply_safe": self.auto_apply_safe,
            "rule_weakened": self.rule_weakened,
            "retrieval_boost_multiplier": self.retrieval_boost_multiplier,
        }
        if self.applied_policy is not None:
            out["applied_policy"] = self.applied_policy
        if self.open_decision is not None:
            out["open_decision"] = self.open_decision
        return out


@dataclass
class PilotPredicateReport:
    """Aggregate 3-way predicate starvation diagnosis without weakening criteria."""

    pilot_size: int
    skipped: bool = False
    reason: str = ""
    diagnostics: list[PredicateDiagnostic] = field(default_factory=list)
    open_decisions: list[dict[str, Any]] = field(default_factory=list)
    auto_switch_to_semantic: list[str] = field(default_factory=list)
    retrieval_boost_predicates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pilot_size": self.pilot_size,
            "skipped": self.skipped,
            "reason": self.reason,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "open_decisions": list(self.open_decisions),
            "auto_switch_to_semantic": list(self.auto_switch_to_semantic),
            "retrieval_boost_predicates": list(self.retrieval_boost_predicates),
        }


def diagnose_pilot_predicates(
    predicate_stats: Sequence[Mapping[str, Any]],
    *,
    pilot_size: int,
    unknown_policy: UnknownPolicy = "neutral",
    min_pilot_size: int = 15,
    starved_threshold: float = 0.15,
    semantic_healthy_threshold: float = 0.25,
) -> PilotPredicateReport:
    """Separate predicate starvation into binding mismatch, retrieval gap, or unobservability.

    Never weakens a criterion silently:
    1. ``symbolic_binding_mismatch``: symbolic hit rate ``< 0.15`` while semantic rate ``>= 0.25``.
    2. ``retrieval_starvation``: both ``< 0.15`` and probe recovers ``>= 2`` (or ``>= 40%``).
    3. ``genuinely_unobservable``: both ``< 0.15`` and probe stays ``not_stated`` ``>= 4``
       (or ``>= 80%``), emitting an explicit ``open_decision`` with ``rule_weakened=False``.
    """
    n_pilot = max(0, int(pilot_size))
    if n_pilot < max(1, int(min_pilot_size)):
        return PilotPredicateReport(
            pilot_size=n_pilot,
            skipped=True,
            reason=f"pilot_size_below_minimum:{n_pilot}<{min_pilot_size}",
        )

    report = PilotPredicateReport(pilot_size=n_pilot)
    for entry in predicate_stats:
        pid = str(entry.get("predicate_id") or entry.get("id") or "").strip()
        if not pid:
            continue
        ptext = str(entry.get("predicate_text") or entry.get("text") or pid).strip()
        sym_rate = min(1.0, max(0.0, float(entry.get("symbolic_met_rate", 0.0))))
        sem_rate = min(1.0, max(0.0, float(entry.get("semantic_met_rate", 0.0))))
        probe_tested = max(0, int(entry.get("probe_tested", 0) or 0))
        probe_recovered = max(0, int(entry.get("probe_recovered", 0) or 0))
        probe_not_stated = max(0, int(entry.get("probe_not_stated", 0) or 0))

        if sym_rate >= starved_threshold:
            report.diagnostics.append(
                PredicateDiagnostic(
                    predicate_id=pid,
                    diagnosis="healthy",
                    recommended_action="keep_symbolic_binding",
                    symbolic_met_rate=sym_rate,
                    semantic_met_rate=sem_rate,
                    probe_tested=probe_tested,
                    probe_recovered=probe_recovered,
                    probe_not_stated=probe_not_stated,
                    auto_apply_safe=True,
                    rule_weakened=False,
                )
            )
            continue

        if sem_rate >= semantic_healthy_threshold:
            report.auto_switch_to_semantic.append(pid)
            report.diagnostics.append(
                PredicateDiagnostic(
                    predicate_id=pid,
                    diagnosis="symbolic_binding_mismatch",
                    recommended_action="switch_to_semantic_predicate",
                    symbolic_met_rate=sym_rate,
                    semantic_met_rate=sem_rate,
                    probe_tested=probe_tested,
                    probe_recovered=probe_recovered,
                    probe_not_stated=probe_not_stated,
                    auto_apply_safe=True,
                    rule_weakened=False,
                )
            )
            continue

        if sem_rate < starved_threshold:
            if probe_tested > 0 and (
                probe_recovered >= 2
                or (probe_tested >= 5 and probe_recovered / probe_tested >= 0.40)
            ):
                report.retrieval_boost_predicates.append(pid)
                report.diagnostics.append(
                    PredicateDiagnostic(
                        predicate_id=pid,
                        diagnosis="retrieval_starvation",
                        recommended_action="boost_retrieval_priority",
                        symbolic_met_rate=sym_rate,
                        semantic_met_rate=sem_rate,
                        probe_tested=probe_tested,
                        probe_recovered=probe_recovered,
                        probe_not_stated=probe_not_stated,
                        auto_apply_safe=True,
                        rule_weakened=False,
                        retrieval_boost_multiplier=2.0,
                    )
                )
            elif probe_tested > 0 and (
                probe_not_stated >= 4
                or (probe_tested >= 5 and probe_not_stated / probe_tested >= 0.80)
            ):
                open_dec: dict[str, Any] = {
                    "kind": "genuinely_unobservable_predicate",
                    "predicate_id": pid,
                    "predicate_text": ptext,
                    "pilot_size": n_pilot,
                    "symbolic_met_rate": round(sym_rate, 4),
                    "semantic_met_rate": round(sem_rate, 4),
                    "probe_tested": probe_tested,
                    "probe_recovered": probe_recovered,
                    "probe_not_stated": probe_not_stated,
                    "applied_policy": unknown_policy,
                    "rule_weakened": False,
                }
                report.open_decisions.append(open_dec)
                report.diagnostics.append(
                    PredicateDiagnostic(
                        predicate_id=pid,
                        diagnosis="genuinely_unobservable",
                        recommended_action=f"apply_unknown_policy:{unknown_policy}",
                        symbolic_met_rate=sym_rate,
                        semantic_met_rate=sem_rate,
                        probe_tested=probe_tested,
                        probe_recovered=probe_recovered,
                        probe_not_stated=probe_not_stated,
                        auto_apply_safe=False,
                        rule_weakened=False,
                        applied_policy=unknown_policy,
                        open_decision=open_dec,
                    )
                )
            else:
                report.diagnostics.append(
                    PredicateDiagnostic(
                        predicate_id=pid,
                        diagnosis="needs_diagnostic_probe",
                        recommended_action="run_targeted_diagnostic_probe",
                        symbolic_met_rate=sym_rate,
                        semantic_met_rate=sem_rate,
                        probe_tested=probe_tested,
                        probe_recovered=probe_recovered,
                        probe_not_stated=probe_not_stated,
                        auto_apply_safe=False,
                        rule_weakened=False,
                    )
                )
            continue

        report.diagnostics.append(
            PredicateDiagnostic(
                predicate_id=pid,
                diagnosis="marginal_coverage",
                recommended_action="prefer_semantic_predicate_and_monitor",
                symbolic_met_rate=sym_rate,
                semantic_met_rate=sem_rate,
                probe_tested=probe_tested,
                probe_recovered=probe_recovered,
                probe_not_stated=probe_not_stated,
                auto_apply_safe=False,
                rule_weakened=False,
            )
        )

    return report


# ─── 3. Cohort 10x Ratio Outlier Shield ─────────────────────────────────────


@dataclass(frozen=True)
class CohortRatioOutlier:
    """One upper ratio outlier quarantined for parent-vs-subsidiary or unit-bleed re-audit."""

    entity_id: str
    entity_name: str
    numerator_key: str
    denominator_key: str
    numerator_value: float
    denominator_value: float
    ratio: float
    cohort_median_ratio: float
    cohort_mad: float
    ratio_to_median: float
    modified_z_score: float | None
    cohort_size: int
    recommended_action: str = "quarantine_for_entity_scope_reaudit"

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "entity_name": self.entity_name,
            "pair": f"{self.numerator_key}/{self.denominator_key}",
            "numerator_key": self.numerator_key,
            "denominator_key": self.denominator_key,
            "numerator_value": self.numerator_value,
            "denominator_value": self.denominator_value,
            "ratio": round(self.ratio, 4),
            "cohort_median_ratio": round(self.cohort_median_ratio, 4),
            "cohort_mad": round(self.cohort_mad, 4),
            "ratio_to_median": round(self.ratio_to_median, 3),
            "modified_z_score": (
                round(self.modified_z_score, 3) if self.modified_z_score is not None else None
            ),
            "cohort_size": self.cohort_size,
            "recommended_action": self.recommended_action,
        }


@dataclass(frozen=True)
class CohortRatioStats:
    """Raw vs shielded cohort ratio summary for one numeric metric pair."""

    pair: str
    cohort_size: int
    raw_mean: float
    shielded_mean: float
    cohort_median: float
    cohort_mad: float
    outlier_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair": self.pair,
            "cohort_size": self.cohort_size,
            "raw_mean": round(self.raw_mean, 4),
            "shielded_mean": round(self.shielded_mean, 4),
            "cohort_median": round(self.cohort_median, 4),
            "cohort_mad": round(self.cohort_mad, 4),
            "outlier_count": self.outlier_count,
        }


@dataclass(frozen=True)
class CohortOutlierShieldReport:
    """Result of shielding a cohort against >=10x ratio outliers."""

    outliers: tuple[CohortRatioOutlier, ...]
    clean_records: tuple[dict[str, Any], ...]
    quarantined_ids: frozenset[str]
    pair_stats: dict[str, CohortRatioStats]

    def to_dict(self) -> dict[str, Any]:
        return {
            "outlier_count": len(self.outliers),
            "quarantined_ids": sorted(self.quarantined_ids),
            "clean_count": len(self.clean_records),
            "outliers": [o.to_dict() for o in self.outliers],
            "pair_stats": {k: v.to_dict() for k, v in self.pair_stats.items()},
        }


def _parse_positive_scalar(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) and val > 0.0 else None
    if isinstance(raw, str):
        match = _NUMBER_RE.match(raw)
        if not match:
            return None
        num = float(match.group(1).replace(",", ""))
        suffix = (match.group(2) or "").lower()
        val = num * _SUFFIX_MULT.get(suffix, 1.0)
        return val if math.isfinite(val) and val > 0.0 else None
    return None


def _extract_record_numeric(record: Mapping[str, Any], key: str) -> float | None:
    if key in record:
        val = _parse_positive_scalar(record.get(key))
        if val is not None:
            return val
    fields = record.get("fields")
    if isinstance(fields, Mapping) and key in fields:
        cell = fields.get(key)
        if isinstance(cell, Mapping):
            status = str(cell.get("status") or "supported").lower()
            if status in {"supported", "estimated", ""}:
                return _parse_positive_scalar(cell.get("value"))
            return None
        return _parse_positive_scalar(cell)
    return None


def shield_cohort_outliers(
    records: Sequence[Mapping[str, Any]],
    *,
    ratio_pairs: Sequence[tuple[str, str]] = DEFAULT_RATIO_PAIRS,
    min_cohort_size: int = 10,
    multiplier_threshold: float = 10.0,
) -> CohortOutlierShieldReport:
    """Compute robust median/MAD ratios and quarantine ``>= multiplier_threshold`` outliers.

    Prevents a single giant outlier record (such as parent-company revenue attached to a
    12-person branch) from distorting downstream cohort means and sizing heuristics.
    """
    if min_cohort_size < 1:
        raise ValueError(f"min_cohort_size must be >= 1; got {min_cohort_size!r}")
    if not math.isfinite(multiplier_threshold) or multiplier_threshold <= 1.0:
        raise ValueError(
            f"multiplier_threshold must be finite and > 1.0; got {multiplier_threshold!r}"
        )

    outliers: list[CohortRatioOutlier] = []
    quarantined: set[str] = set()
    pair_stats: dict[str, CohortRatioStats] = {}

    indexed_records: list[tuple[str, str, Mapping[str, Any]]] = []
    for idx, rec in enumerate(records):
        if bool(rec.get("hard_excluded", False)):
            continue
        eid = str(rec.get("entity_id") or rec.get("id") or rec.get("domain") or f"rec_{idx}")
        ename = str(rec.get("name") or eid)
        indexed_records.append((eid, ename, rec))

    for num_key, den_key in ratio_pairs:
        observations: list[tuple[str, str, float, float, float]] = []
        for eid, ename, rec in indexed_records:
            num_val = _extract_record_numeric(rec, num_key)
            den_val = _extract_record_numeric(rec, den_key)
            if num_val is None or den_val is None or den_val <= 0.0:
                continue
            ratio = num_val / den_val
            if not math.isfinite(ratio) or ratio <= 0.0:
                continue
            observations.append((eid, ename, num_val, den_val, ratio))

        if len(observations) < min_cohort_size:
            continue

        ratios = [obs[4] for obs in observations]
        median_ratio = statistics.median(ratios)
        if median_ratio <= 0.0:
            continue
        mad = statistics.median([abs(r - median_ratio) for r in ratios])

        pair_outliers: list[CohortRatioOutlier] = []
        shielded_ratios: list[float] = []
        for eid, ename, num_val, den_val, ratio in observations:
            ratio_to_med = ratio / median_ratio
            if ratio_to_med >= multiplier_threshold:
                mod_z = (0.6745 * (ratio - median_ratio) / mad) if mad > 0.0 else None
                quarantined.add(eid)
                pair_outliers.append(
                    CohortRatioOutlier(
                        entity_id=eid,
                        entity_name=ename,
                        numerator_key=num_key,
                        denominator_key=den_key,
                        numerator_value=num_val,
                        denominator_value=den_val,
                        ratio=ratio,
                        cohort_median_ratio=median_ratio,
                        cohort_mad=mad,
                        ratio_to_median=ratio_to_med,
                        modified_z_score=mod_z,
                        cohort_size=len(observations),
                    )
                )
            else:
                shielded_ratios.append(ratio)

        outliers.extend(pair_outliers)
        pair_label = f"{num_key}/{den_key}"
        raw_mean = sum(ratios) / len(ratios)
        shielded_mean = (
            (sum(shielded_ratios) / len(shielded_ratios)) if shielded_ratios else median_ratio
        )
        pair_stats[pair_label] = CohortRatioStats(
            pair=pair_label,
            cohort_size=len(observations),
            raw_mean=raw_mean,
            shielded_mean=shielded_mean,
            cohort_median=median_ratio,
            cohort_mad=mad,
            outlier_count=len(pair_outliers),
        )

    outliers.sort(key=lambda o: (-o.ratio_to_median, o.entity_id, o.numerator_key))
    clean_records = tuple(
        dict(rec) for eid, _, rec in indexed_records if eid not in quarantined
    )
    return CohortOutlierShieldReport(
        outliers=tuple(outliers),
        clean_records=clean_records,
        quarantined_ids=frozenset(quarantined),
        pair_stats=pair_stats,
    )

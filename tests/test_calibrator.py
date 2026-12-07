"""Behavioral tests for conformal threshold calibration, pilot diagnostics, and outlier shield."""

from __future__ import annotations

import math

import pytest

from conformal_discovery_bandit import (
    calibrate_tau_admit,
    compute_brier_score,
    compute_ece,
    diagnose_pilot_predicates,
    diagnose_pilot_separation,
    shannon_entropy,
    shield_cohort_outliers,
    wilson_lower_bound,
)

# ─── Finite-Sample Conformal / Neyman-Pearson Calibration ───────────────────


def test_calibrate_tau_admit_meets_exact_finite_sample_bound() -> None:
    rows = [
        (0.95, True), (0.92, True), (0.90, True), (0.88, True), (0.86, True),
        (0.84, True), (0.82, True), (0.80, True), (0.78, True), (0.76, True),
        (0.72, False), (0.65, False), (0.50, False), (0.30, False),
    ]
    cal = calibrate_tau_admit(rows, target_precision=0.90)
    assert cal.calibrated is True
    assert cal.bound_met is True
    assert cal.admitted_count == 10
    assert cal.empirical_precision == pytest.approx(1.0)
    # Exact finite-sample (k + 1) bound: 10 / 11 = 0.90909...
    assert cal.conservative_precision == pytest.approx(10 / 11)
    assert cal.conservative_fdr == pytest.approx(1 / 11)
    assert cal.conservative_precision + cal.conservative_fdr == pytest.approx(1.0)
    assert cal.recall == pytest.approx(1.0)
    assert 0.72 < cal.tau_admit <= 0.76


def test_calibrate_tau_admit_monotonic_in_target_precision() -> None:
    rows = [
        (0.97, True), (0.95, True), (0.93, True), (0.91, True), (0.89, True),
        (0.87, True), (0.85, True), (0.83, True), (0.81, True), (0.79, True),
        (0.77, False), (0.74, True), (0.71, True), (0.68, False), (0.62, True),
        (0.55, False), (0.48, False), (0.40, False), (0.32, False), (0.20, False),
    ]
    targets = [0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
    taus = [calibrate_tau_admit(rows, target_precision=t).tau_admit for t in targets]
    assert taus == sorted(taus)
    assert taus[-1] > taus[0]


def test_calibrate_tau_admit_handles_empty_input() -> None:
    cal = calibrate_tau_admit([], target_precision=0.90, default_tau_admit=0.73)
    assert cal.calibrated is False
    assert cal.bound_met is False
    assert cal.sample_size == 0
    assert cal.tau_admit == pytest.approx(0.73)
    assert cal.fallback_reason == "insufficient_samples:0<6"


def test_calibrate_tau_admit_tiny_sample_conservative_fallback() -> None:
    # Only 4 samples (< default min_samples=6) falls back cleanly to default_tau_admit.
    tiny = [(0.91, True), (0.88, True), (0.85, True), (0.30, False)]
    cal_default = calibrate_tau_admit(tiny, default_tau_admit=0.72)
    assert cal_default.calibrated is False
    assert cal_default.tau_admit == pytest.approx(0.72)

    # With min_samples=4, max conservative precision is 3/4 = 0.75 < 0.90 -> bound_met=False.
    cal_relaxed = calibrate_tau_admit(tiny, target_precision=0.90, min_samples=4)
    assert cal_relaxed.calibrated is True
    assert cal_relaxed.bound_met is False
    assert cal_relaxed.conservative_precision == pytest.approx(3 / 4)
    assert "unattainable" in cal_relaxed.fallback_reason


def test_calibrate_tau_admit_handles_zero_positives() -> None:
    rows = [(0.8, False), (0.7, False), (0.6, False), (0.5, False), (0.4, False), (0.3, False)]
    cal = calibrate_tau_admit(rows, default_tau_admit=0.75)
    assert cal.calibrated is False
    assert cal.bound_met is False
    assert cal.tau_admit == pytest.approx(0.75)
    assert cal.fallback_reason == "no_positive_examples"


def test_calibrate_tau_admit_accepts_mappings_and_ignores_non_finite() -> None:
    rows = [
        {"score": 0.95, "is_positive": True},
        {"score": 0.90, "is_positive": True},
        {"score": 0.85, "is_positive": True},
        {"score": 0.80, "is_positive": True},
        {"score": 0.75, "is_positive": True},
        {"score": 0.70, "is_positive": True},
        {"score": 0.65, "is_positive": True},
        {"score": 0.60, "is_positive": True},
        {"score": 0.55, "is_positive": True},
        {"score": 0.50, "is_positive": True},
        {"score": float("nan"), "is_positive": False},
        {"score": float("inf"), "is_positive": False},
        {"score": True, "is_positive": False},
        {"score": 0.20, "is_positive": False},
    ]
    cal = calibrate_tau_admit(rows, target_precision=0.90)
    assert cal.sample_size == 11
    assert cal.bound_met is True
    assert cal.to_dict()["bound_met"] is True


def test_calibrate_tau_admit_also_calibrates_rejection_threshold() -> None:
    admit_rows = [(0.90 - i * 0.01, True) for i in range(10)] + [(0.20, False)]
    reject_rows = [(0.95 - i * 0.01, True) for i in range(10)] + [(0.30, False)]
    cal = calibrate_tau_admit(admit_rows, rejection_scores=reject_rows, target_precision=0.90)
    assert cal.calibrated is True
    assert 0.30 < cal.tau_reject <= 0.86


def test_calibrate_tau_admit_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        calibrate_tau_admit([(0.9, True)], target_precision=1.0)
    with pytest.raises(ValueError):
        calibrate_tau_admit([(0.9, True)], target_precision=0.0)
    with pytest.raises(ValueError):
        calibrate_tau_admit([(0.9, True)], min_samples=0)


def test_calibration_helper_metrics() -> None:
    assert shannon_entropy([0.5, 0.5]) == pytest.approx(math.log(2))
    assert shannon_entropy([]) == 0.0
    assert wilson_lower_bound(0, 10) == 0.0
    assert 0.5 < wilson_lower_bound(9, 10) < 0.9
    brier = compute_brier_score([(0.9, True), (0.1, False)])
    assert brier == pytest.approx(0.01)
    ece = compute_ece([(0.9, True), (0.85, True), (0.1, False), (0.15, False)], n_bins=5)
    assert ece["n"] == 4
    assert 0.0 <= ece["ece"] <= 1.0


# ─── Label-Free 3-Way Pilot Diagnostics ─────────────────────────────────────


def test_diagnose_pilot_separation_healthy_bimodal_cohort() -> None:
    scores = [
        0.92, 0.88, 0.85, 0.81, 0.76, 0.70, 0.50, 0.48,
        0.25, 0.20, 0.18, 0.15, 0.12, 0.09, 0.06,
    ]
    rep = diagnose_pilot_separation(scores)
    assert rep.health == "healthy"
    assert rep.safe_to_scale is True
    assert rep.positive_count == 6
    assert rep.ambiguous_count == 2
    assert rep.negative_count == 7
    assert rep.positive_mass + rep.ambiguous_mass + rep.negative_mass == pytest.approx(1.0)
    assert rep.separation_gap > 0.60


def test_diagnose_pilot_separation_detects_ambiguous_collapse() -> None:
    scores = [
        0.48, 0.50, 0.52, 0.51, 0.49, 0.45, 0.55, 0.53,
        0.47, 0.50, 0.85, 0.80, 0.15, 0.12, 0.46,
    ]
    rep = diagnose_pilot_separation(scores)
    assert rep.health == "ambiguous_collapse"
    assert rep.safe_to_scale is False
    assert rep.ambiguous_mass >= 0.50


def test_diagnose_pilot_separation_detects_negative_and_positive_collapse() -> None:
    all_low = [0.05 + i * 0.01 for i in range(16)]
    neg_rep = diagnose_pilot_separation(all_low)
    assert neg_rep.health == "negative_collapse"
    assert neg_rep.safe_to_scale is False

    all_high = [0.75 + i * 0.01 for i in range(16)]
    pos_rep = diagnose_pilot_separation(all_high)
    assert pos_rep.health == "positive_collapse"
    assert pos_rep.safe_to_scale is False


def test_diagnose_pilot_separation_insufficient_and_invalid_bounds() -> None:
    small = diagnose_pilot_separation([0.9, 0.1, 0.8, 0.2], min_pilot_size=15)
    assert small.health == "insufficient_pilot"
    assert small.safe_to_scale is False

    with pytest.raises(ValueError):
        diagnose_pilot_separation([0.5], low_threshold=0.7, high_threshold=0.6)


def test_diagnose_pilot_predicates_separates_three_starvation_modes() -> None:
    skipped = diagnose_pilot_predicates([], pilot_size=10, min_pilot_size=15)
    assert skipped.skipped is True

    report = diagnose_pilot_predicates(
        [
            {"predicate_id": "p_ok", "symbolic_met_rate": 0.45, "semantic_met_rate": 0.50},
            {"predicate_id": "p_bind", "symbolic_met_rate": 0.05, "semantic_met_rate": 0.40},
            {
                "predicate_id": "p_ret",
                "symbolic_met_rate": 0.02,
                "semantic_met_rate": 0.04,
                "probe_tested": 5,
                "probe_recovered": 3,
                "probe_not_stated": 2,
            },
            {
                "predicate_id": "p_unobs",
                "predicate_text": "Private margin disclosed",
                "symbolic_met_rate": 0.0,
                "semantic_met_rate": 0.02,
                "probe_tested": 5,
                "probe_recovered": 0,
                "probe_not_stated": 5,
            },
            {"predicate_id": "p_need_probe", "symbolic_met_rate": 0.0, "semantic_met_rate": 0.05},
            {"predicate_id": "p_marginal", "symbolic_met_rate": 0.10, "semantic_met_rate": 0.20},
        ],
        pilot_size=20,
        unknown_policy="conservative",
    )
    by_id = {d.predicate_id: d for d in report.diagnostics}
    assert by_id["p_ok"].diagnosis == "healthy"
    assert by_id["p_bind"].diagnosis == "symbolic_binding_mismatch"
    assert by_id["p_ret"].diagnosis == "retrieval_starvation"
    assert by_id["p_unobs"].diagnosis == "genuinely_unobservable"
    assert by_id["p_unobs"].rule_weakened is False
    assert by_id["p_unobs"].applied_policy == "conservative"
    assert by_id["p_need_probe"].diagnosis == "needs_diagnostic_probe"
    assert by_id["p_marginal"].diagnosis == "marginal_coverage"
    assert report.auto_switch_to_semantic == ["p_bind"]
    assert report.retrieval_boost_predicates == ["p_ret"]
    assert len(report.open_decisions) == 1


# ─── Cohort 10x Ratio Outlier Shield ────────────────────────────────────────


def test_shield_cohort_outliers_quarantines_giant_ratio_bleed() -> None:
    records = [
        {"entity_id": f"firm-{i}", "revenue": 150_000 * (20 + i * 2), "employees": 20 + i * 2}
        for i in range(1, 12)
    ]
    records.append(
        {
            "entity_id": "firm-bleed",
            "name": "Local Branch With Parent Revenue",
            "revenue": "$450M",
            "employees": "15",
        }
    )

    rep = shield_cohort_outliers(records, ratio_pairs=[("revenue", "employees")])
    assert rep.quarantined_ids == frozenset({"firm-bleed"})
    assert len(rep.outliers) == 1
    assert len(rep.clean_records) == 11
    outlier = rep.outliers[0]
    assert outlier.entity_id == "firm-bleed"
    assert outlier.ratio_to_median == pytest.approx(200.0)
    stats = rep.pair_stats["revenue/employees"]
    assert stats.raw_mean > stats.shielded_mean * 10.0
    assert stats.shielded_mean == pytest.approx(150_000.0)


def test_shield_cohort_outliers_handles_nested_fields_and_small_cohorts() -> None:
    small_records = [
        {
            "entity_id": f"s-{i}",
            "fields": {"units": {"value": 100, "status": "supported"}, "employees": 10},
        }
        for i in range(5)
    ]
    rep_small = shield_cohort_outliers(
        small_records, ratio_pairs=[("units", "employees")], min_cohort_size=10
    )
    assert rep_small.outliers == ()
    assert rep_small.pair_stats == {}

    records = [
        {
            "entity_id": f"c-{i}",
            "fields": {
                "units": {"value": f"{100 + i * 5}", "status": "supported"},
                "employees": {"value": 10, "status": "estimated"},
            },
        }
        for i in range(10)
    ]
    records.append(
        {
            "entity_id": "c-giant",
            "fields": {
                "units": {"value": "20k", "status": "supported"},
                "employees": {"value": 10, "status": "supported"},
            },
        }
    )
    rep = shield_cohort_outliers(records, ratio_pairs=[("units", "employees")])
    assert rep.quarantined_ids == frozenset({"c-giant"})
    assert rep.outliers[0].modified_z_score is not None
    assert rep.outliers[0].modified_z_score > 10.0


def test_shield_cohort_outliers_ignores_excluded_and_validates_args() -> None:
    records = [
        {"entity_id": f"e-{i}", "revenue": 100_000, "employees": 1} for i in range(10)
    ]
    records.append(
        {"entity_id": "e-excl", "revenue": 100_000_000, "employees": 1, "hard_excluded": True}
    )
    rep = shield_cohort_outliers(records, ratio_pairs=[("revenue", "employees")])
    assert rep.outliers == ()
    assert len(rep.clean_records) == 10

    with pytest.raises(ValueError):
        shield_cohort_outliers(records, min_cohort_size=0)
    with pytest.raises(ValueError):
        shield_cohort_outliers(records, multiplier_threshold=1.0)


def test_calibrate_tau_admit_all_positives_enforces_n_plus_1_correction() -> None:
    # 8 pure positives -> 8 / 9 = 0.8889 < 0.90 (cannot claim 90% finite-sample bound).
    eight_pos = [(0.80 + i * 0.02, True) for i in range(8)]
    cal8 = calibrate_tau_admit(eight_pos, target_precision=0.90)
    assert cal8.empirical_precision == pytest.approx(1.0)
    assert cal8.conservative_precision == pytest.approx(8 / 9)
    assert cal8.bound_met is False

    # 9 pure positives -> 9 / 10 = 0.90 >= 0.90 (exact finite-sample bound met).
    nine_pos = [(0.80 + i * 0.02, True) for i in range(9)]
    cal9 = calibrate_tau_admit(nine_pos, target_precision=0.90)
    assert cal9.conservative_precision == pytest.approx(0.90)
    assert cal9.bound_met is True


def test_calibrate_tau_admit_tied_scores_and_infeasible_empirical_floor() -> None:
    # All candidates mixed at identical scores so empirical precision stays 50% < 90%.
    tied = [(0.50, True), (0.50, False)] * 5
    cal = calibrate_tau_admit(tied, target_precision=0.90, default_tau_admit=0.74)
    assert cal.calibrated is True
    assert cal.bound_met is False
    assert cal.tau_admit >= 0.74


def test_diagnose_pilot_separation_clamps_bounds_and_skips_nan() -> None:
    scores = [1.5, 0.9, 0.85, 0.8, 0.75, 0.5, 0.45, -0.3, 0.1, 0.12, 0.15, 0.18, 0.2, 0.22, 0.25]
    scores_with_nan = [*scores, float("nan"), float("inf")]
    rep = diagnose_pilot_separation(scores_with_nan)
    assert rep.pilot_size == 15
    assert rep.health == "healthy"
    assert rep.to_dict()["safe_to_scale"] is True


def test_shield_cohort_outliers_zero_mad_avoids_division_by_zero() -> None:
    records = [{"entity_id": f"u-{i}", "revenue": 200_000, "employees": 2} for i in range(10)]
    records.append({"entity_id": "u-giant", "revenue": 5_000_000, "employees": 2})
    rep = shield_cohort_outliers(records, ratio_pairs=[("revenue", "employees")])
    assert rep.quarantined_ids == frozenset({"u-giant"})
    assert rep.outliers[0].cohort_mad == 0.0
    assert rep.outliers[0].modified_z_score is None


def test_shield_cohort_outliers_multiple_pairs_unions_quarantine() -> None:
    records = [
        {"entity_id": f"m-{i}", "revenue": 100_000, "units": 20, "employees": 2}
        for i in range(10)
    ]
    records.append({"entity_id": "m-rev", "revenue": 5_000_000, "units": 20, "employees": 2})
    records.append({"entity_id": "m-unit", "revenue": 100_000, "units": 600, "employees": 2})
    rep = shield_cohort_outliers(
        records, ratio_pairs=[("revenue", "employees"), ("units", "employees")]
    )
    assert rep.quarantined_ids == frozenset({"m-rev", "m-unit"})
    assert len(rep.clean_records) == 10
    assert set(rep.pair_stats.keys()) == {"revenue/employees", "units/employees"}

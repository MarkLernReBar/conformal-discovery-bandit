"""Behavioral tests for ChannelDiscoveryBandit, dead-band SprtFunnel, and Best-of-K selector."""

from __future__ import annotations

import math
import random

import pytest

from conformal_discovery_bandit import (
    ARM_EXEMPLARS,
    ARM_REGISTRIES,
    ARM_ROSTERS,
    ARM_SCALE_QUERIES,
    ArmStats,
    ChannelDiscoveryBandit,
    SprtFunnel,
    compute_candidate_utility,
    compute_eval_pool_size,
    select_best_of_k,
    select_bootstrap_exemplars,
    update_log_odds,
)

# ─── Channel Discovery Bandit ───────────────────────────────────────────────


def test_arm_stats_beta_posterior_and_ucb() -> None:
    stat = ArmStats(arm="A", evaluated=20, admitted=15, alpha_prior=1.0, beta_prior=1.0)
    assert stat.alpha == 16.0
    assert stat.beta == 6.0
    assert stat.posterior_mean == pytest.approx(16 / 22)
    assert stat.empirical_yield == pytest.approx(0.75)
    assert stat.ucb_score(40) > stat.posterior_mean
    s1 = stat.sample_thompson(random.Random(7))
    s2 = stat.sample_thompson(random.Random(7))
    assert s1 == s2
    assert 0.0 <= s1 <= 1.0


def test_round_1_allocates_balanced_base_arms_and_zero_exemplars() -> None:
    bandit = ChannelDiscoveryBandit(seed=42)
    quotas = bandit.allocate_round_quotas(30, round_idx=1, has_exemplars=True)
    assert quotas[ARM_ROSTERS] == 10
    assert quotas[ARM_SCALE_QUERIES] == 10
    assert quotas[ARM_REGISTRIES] == 10
    assert quotas[ARM_EXEMPLARS] == 0
    assert sum(quotas.values()) == 30


def test_round_2_shifts_budget_to_winner_while_preserving_floor() -> None:
    bandit = ChannelDiscoveryBandit(seed=42, exploration_floor=0.20)
    bandit.record_batch(ARM_ROSTERS, evaluated=30, admitted=24)
    bandit.record_batch(
        ARM_SCALE_QUERIES,
        evaluated=30,
        admitted=1,
        rejection_reasons={"excluded_model": 20, "below_scale": 9},
    )
    bandit.record_batch(ARM_REGISTRIES, evaluated=30, admitted=10)

    quotas = bandit.allocate_round_quotas(50, round_idx=2, has_exemplars=False, strategy="ucb")
    assert sum(quotas.values()) == 50
    assert quotas[ARM_ROSTERS] > quotas[ARM_REGISTRIES] > quotas[ARM_SCALE_QUERIES]
    # Every base arm stays funded by the >= 20% exploration reserve.
    assert quotas[ARM_SCALE_QUERIES] >= 3
    assert quotas[ARM_EXEMPLARS] == 0


def test_exemplar_bootstrap_gating_and_35_percent_cap() -> None:
    weak_survivors = [{"entity_id": f"e-{i}", "score": 0.95} for i in range(4)]
    exemplars, ready = select_bootstrap_exemplars(weak_survivors, min_score=0.92, min_count=5)
    assert ready is False
    assert len(exemplars) == 4

    strong_survivors = [
        {"entity_id": f"e-{i}", "score": 0.95} for i in range(6)
    ] + [
        {"entity_id": "e-0", "score": 0.99},  # duplicate entity
        {"entity_id": "e-excl", "score": 0.99, "hard_excluded": True},
    ]
    bandit = ChannelDiscoveryBandit(seed=11, exemplar_budget_cap=0.35)
    assert bandit.update_bootstrap_exemplars(strong_survivors) is True
    assert bandit.has_ready_exemplars is True

    # Even at 100% exemplar yield, its allocation stays strictly <= floor(0.35 * N).
    bandit.record_batch(ARM_ROSTERS, evaluated=20, admitted=2)
    bandit.record_batch(ARM_SCALE_QUERIES, evaluated=20, admitted=1)
    bandit.record_batch(ARM_REGISTRIES, evaluated=20, admitted=2)
    bandit.record_batch(ARM_EXEMPLARS, evaluated=20, admitted=20)

    for total_slots in (20, 37, 50, 100):
        quotas = bandit.allocate_round_quotas(total_slots, round_idx=3, has_exemplars=True)
        assert sum(quotas.values()) == total_slots
        assert quotas[ARM_EXEMPLARS] <= math.floor(0.35 * total_slots)


@pytest.mark.parametrize("strategy", ["ucb", "thompson"])
def test_select_arm_converges_deterministically_with_floor(strategy: str) -> None:
    true_p = {
        ARM_ROSTERS: 0.70,
        ARM_SCALE_QUERIES: 0.10,
        ARM_REGISTRIES: 0.35,
    }

    def run_once() -> tuple[dict[str, int], dict[str, int]]:
        env_rng = random.Random(123)
        bandit = ChannelDiscoveryBandit(seed=99, exploration_floor=0.20)
        counts = {arm: 0 for arm in true_p}
        for _ in range(200):
            arm = bandit.select_arm(strategy=strategy, include_exemplar=False)  # type: ignore[arg-type]
            counts[arm] += 1
            admitted = env_rng.random() < true_p[arm]
            bandit.record_outcome(
                arm,
                admitted=admitted,
                rejection_reason=None if admitted else f"reject_{arm}",
            )
        return counts, dict(bandit.rejection_histogram)

    counts_a, hist_a = run_once()
    counts_b, hist_b = run_once()
    assert counts_a == counts_b
    assert hist_a == hist_b
    assert counts_a[ARM_ROSTERS] > counts_a[ARM_REGISTRIES]
    assert counts_a[ARM_ROSTERS] > counts_a[ARM_SCALE_QUERIES] * 2
    # Exploration floor protects low-yield arm from zero-pull starvation.
    assert counts_a[ARM_SCALE_QUERIES] >= 12


def test_atomic_rejection_histogram_and_validation() -> None:
    bandit = ChannelDiscoveryBandit(base_arms=("ch1", "ch2"), exemplar_arm=None)
    bandit.record_outcome(
        "ch1",
        admitted=False,
        rejection_reasons=["below_scale", "wrong_geo"],
    )
    bandit.record_outcome("ch2", admitted=False, rejection_reason="below_scale")
    bandit.record_outcome("ch1", admitted=True)
    assert bandit.top_rejection_reasons(2) == [("below_scale", 2), ("wrong_geo", 1)]
    assert bandit.arm_rejection_histograms["ch1"]["wrong_geo"] == 1
    assert bandit.winning_arms(top_k=1) == ["ch1"]

    with pytest.raises(ValueError):
        bandit.record_outcome("unknown_arm", admitted=False)
    with pytest.raises(ValueError):
        bandit.record_batch("ch1", evaluated=5, admitted=6)
    with pytest.raises(ValueError):
        ChannelDiscoveryBandit(base_arms=())
    with pytest.raises(ValueError):
        ChannelDiscoveryBandit(exploration_floor=0.95)


# ─── Dead-Band SPRT Funnel ──────────────────────────────────────────────────


def test_update_log_odds_dead_band_produces_exact_zero_delta() -> None:
    prior = 0.42
    # p_not_stated >= 0.60 must leave log-odds bit-for-bit unchanged even if p_viol > p_met.
    updated = update_log_odds(prior, p_met=0.05, p_viol=0.35, p_not_stated=0.60, dead_band=0.60)
    assert updated == prior

    updated_high = update_log_odds(prior, p_met=0.01, p_viol=0.10, p_not_stated=0.89)
    assert updated_high == prior


def test_update_log_odds_clamps_extreme_likelihood_ratios() -> None:
    assert update_log_odds(0.0, p_met=0.99999, p_viol=0.0, p_not_stated=0.0, max_step=3.5) == 3.5
    assert update_log_odds(0.0, p_met=0.0, p_viol=0.99999, p_not_stated=0.0, max_step=3.5) == -3.5


def test_sprt_funnel_accept_reject_continue_and_early_stop() -> None:
    funnel = SprtFunnel(dead_band=0.60, upper_threshold=2.2, lower_threshold=-2.2)

    accept_res = funnel.evaluate_sequence(
        0.0,
        [
            (0.05, 0.25, 0.70),  # silent page -> skipped
            (0.85, 0.10, 0.05),  # +2.14
            (0.80, 0.15, 0.05),  # +1.67 -> crosses +2.2 -> stops at step 3 of 5
            (0.10, 0.85, 0.05),  # never reached
            (0.10, 0.85, 0.05),  # never reached
        ],
    )
    assert accept_res.verdict == "accept"
    assert accept_res.steps_evaluated == 3
    assert accept_res.dead_band_skips == 1
    assert accept_res.stopped_early is True
    assert accept_res.posterior_probability > 0.90

    reject_res = funnel.evaluate_sequence(
        0.0,
        [
            (0.10, 0.85, 0.05),
            (0.10, 0.85, 0.05),
            (0.90, 0.05, 0.05),
        ],
    )
    assert reject_res.verdict == "reject"
    assert reject_res.steps_evaluated == 2
    assert reject_res.stopped_early is True

    cont_res = funnel.evaluate_sequence(
        0.0,
        [
            (0.10, 0.10, 0.80),
            (0.55, 0.35, 0.10),
        ],
    )
    assert cont_res.verdict == "continue"
    assert cont_res.stopped_early is False
    assert cont_res.dead_band_skips == 1


def test_sprt_funnel_from_error_rates_and_validation() -> None:
    wald = SprtFunnel.from_error_rates(alpha=0.05, beta=0.10)
    assert wald.upper_threshold == pytest.approx(math.log(0.90 / 0.05))
    assert wald.lower_threshold == pytest.approx(math.log(0.10 / 0.95))
    assert wald.prior_from_probability(0.5) == pytest.approx(0.0)
    assert wald.posterior_probability(0.0) == pytest.approx(0.5)

    with pytest.raises(ValueError):
        SprtFunnel(upper_threshold=1.0, lower_threshold=1.0)
    with pytest.raises(ValueError):
        SprtFunnel.from_error_rates(alpha=0.6, beta=0.1)


# ─── Best-of-K Diversity-Capped Selector ────────────────────────────────────


def test_best_of_k_utility_pool_size_and_source_diversity_cap() -> None:
    assert compute_candidate_utility(1.0, 1.0, 1.0, 1.0) == pytest.approx(1.0)
    assert compute_candidate_utility(0.9, 0.8, 0.5, 0.5) == pytest.approx(0.9 * 0.8 * 0.80)
    assert compute_eval_pool_size(0) == 0
    assert compute_eval_pool_size(20) == 30
    assert compute_eval_pool_size(40) == 45
    assert compute_eval_pool_size(100) == 100

    candidates = [
        {"entity_id": f"r1-{i}", "utility": 0.95 - i * 0.01, "source_key": "https://roster-a.org/list"}
        for i in range(6)
    ] + [
        {"entity_id": "r1-0", "utility": 0.50, "source_key": "https://roster-a.org/list"},
        {"entity_id": "r2-0", "utility": 0.80, "source_key": "https://roster-b.org/list"},
        {"entity_id": "r3-0", "utility": 0.78, "source_key": "https://roster-c.org/list"},
        {"entity_id": "low-0", "utility": 0.20, "source_key": "https://roster-d.org/list"},
        {"entity_id": "excl-0", "utility": 0.99, "hard_excluded": True},
    ]

    # Target=10 with max_source_share=0.35 caps roster-a at floor(3.5) = 3.
    capped = select_best_of_k(candidates, target=10, max_source_share=0.35, allow_backfill=False)
    roster_a_ids = [c["entity_id"] for c in capped if c["entity_id"].startswith("r1-")]
    assert len(roster_a_ids) == 3
    assert len(capped) == 5  # 3 from r1 + r2-0 + r3-0

    # With allow_backfill=True, deferred high-utility candidates fill remaining slots.
    backfilled = select_best_of_k(candidates, target=10, max_source_share=0.35, allow_backfill=True)
    assert len(backfilled) == 8
    assert all(c["entity_id"] not in {"low-0", "excl-0"} for c in backfilled)


def test_allocate_round_quotas_thompson_seeded_and_edge_slots() -> None:
    def run_thompson(seed: int) -> dict[str, int]:
        b = ChannelDiscoveryBandit(seed=seed)
        b.record_batch(ARM_ROSTERS, evaluated=25, admitted=18)
        b.record_batch(ARM_SCALE_QUERIES, evaluated=25, admitted=3)
        b.record_batch(ARM_REGISTRIES, evaluated=25, admitted=10)
        return b.allocate_round_quotas(40, round_idx=2, strategy="thompson")

    q1 = run_thompson(77)
    q2 = run_thompson(77)
    assert q1 == q2
    assert sum(q1.values()) == 40
    assert ChannelDiscoveryBandit(seed=1).allocate_round_quotas(0, round_idx=2) == {
        ARM_ROSTERS: 0,
        ARM_SCALE_QUERIES: 0,
        ARM_REGISTRIES: 0,
        ARM_EXEMPLARS: 0,
    }
    assert sum(ChannelDiscoveryBandit(seed=1).allocate_round_quotas(1, round_idx=2).values()) == 1


def test_select_arm_caps_exemplar_share_in_sequential_loop() -> None:
    bandit = ChannelDiscoveryBandit(seed=5, exemplar_budget_cap=0.35, exploration_floor=0.20)
    bandit.update_bootstrap_exemplars(
        [{"entity_id": f"ex-{i}", "score": 0.96} for i in range(6)]
    )
    for _ in range(100):
        arm = bandit.select_arm(strategy="ucb")
        bandit.record_outcome(arm, admitted=(arm == ARM_EXEMPLARS))
    exemplar_share = bandit.arms[ARM_EXEMPLARS].evaluated / bandit.total_evaluated
    assert exemplar_share <= 0.35 + 0.01


def test_sprt_funnel_long_silent_stream_never_drifts() -> None:
    funnel = SprtFunnel(dead_band=0.60, upper_threshold=2.2, lower_threshold=-2.2)
    silent_stream = [(0.02, 0.35, 0.63)] * 50
    res = funnel.evaluate_sequence(0.25, silent_stream)
    assert res.log_odds == pytest.approx(0.25)
    assert res.verdict == "continue"
    assert res.dead_band_skips == 50
    assert res.stopped_early is False
    assert res.to_dict()["dead_band_skips"] == 50


def test_select_best_of_k_component_scoring_and_edge_guards() -> None:
    rows = [
        {
            "entity_id": "a1",
            "p_fit": 0.95,
            "p_scale_proven": 0.90,
            "field_fill": 0.80,
            "expected_tier": 1.0,
            "source_key": "src-1",
        },
        {
            "entity_id": "a2",
            "p_fit": 0.40,
            "p_scale_proven": 0.30,
            "field_fill": 0.20,
            "expected_tier": 0.1,
            "source_key": "src-2",
        },
    ]
    picked = select_best_of_k(rows, target=5, min_utility=0.40)
    assert [p["entity_id"] for p in picked] == ["a1"]
    assert select_best_of_k(rows, target=0) == []
    with pytest.raises(ValueError):
        select_best_of_k(rows, target=5, max_source_share=0.0)

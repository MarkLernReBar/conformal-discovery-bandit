"""Command-line interface for conformal-discovery-bandit."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from conformal_discovery_bandit.bandit import (
    ARM_EXEMPLARS,
    ARM_REGISTRIES,
    ARM_ROSTERS,
    ARM_SCALE_QUERIES,
    ChannelDiscoveryBandit,
    SprtFunnel,
)
from conformal_discovery_bandit.calibrator import (
    calibrate_tau_admit,
    diagnose_pilot_separation,
    shield_cohort_outliers,
)
from conformal_discovery_bandit.drift_ledger import DecisionDriftLedger


def run_offline_demo(*, steps: int = 200, seed: int = 42) -> dict[str, Any]:
    """Run the complete end-to-end offline calibration, bandit, SPRT, and drift demo."""
    t0 = time.perf_counter()
    rng = random.Random(seed)

    # 1. Cold-start pilot conformal threshold calibration + 3-way separation diagnostics
    pilot_labeled: list[tuple[float, bool]] = [
        (0.96, True), (0.94, True), (0.91, True), (0.89, True), (0.87, True),
        (0.84, True), (0.81, True), (0.79, True), (0.76, True), (0.74, True),
        (0.71, True), (0.68, True), (0.64, False), (0.58, True), (0.52, False),
        (0.46, False), (0.39, False), (0.31, False), (0.27, False), (0.22, False),
        (0.18, False), (0.14, False), (0.11, False), (0.08, False), (0.05, False),
    ]
    calibration = calibrate_tau_admit(pilot_labeled, target_precision=0.90)
    separation = diagnose_pilot_separation([score for score, _ in pilot_labeled])

    # 2. Cohort 10x ratio outlier shield (one parent conglomerate outlier among 12 mid-market rows)
    cohort_rows: list[dict[str, Any]] = [
        {
            "entity_id": f"org-{i:02d}",
            "name": f"Operator {i:02d}",
            "revenue": 180_000 * (40 + i * 3),
            "employees": 40 + i * 3,
        }
        for i in range(1, 12)
    ]
    cohort_rows.append(
        {
            "entity_id": "org-outlier",
            "name": "Subsidiary With Parent Revenue Bleed",
            "revenue": "$600M",
            "employees": 15,
        }
    )
    outlier_report = shield_cohort_outliers(cohort_rows, ratio_pairs=[("revenue", "employees")])

    # 3. Closed-loop 4-channel bandit + dead-band SPRT sequential funnel over N steps
    true_yields: dict[str, float] = {
        ARM_ROSTERS: 0.62,
        ARM_SCALE_QUERIES: 0.14,
        ARM_REGISTRIES: 0.38,
        ARM_EXEMPLARS: 0.56,
    }
    failure_reasons: dict[str, str] = {
        ARM_ROSTERS: "below_scale_floor",
        ARM_SCALE_QUERIES: "excluded_business_model",
        ARM_REGISTRIES: "outside_target_geo",
        ARM_EXEMPLARS: "stale_domain",
    }

    bandit = ChannelDiscoveryBandit(seed=seed)
    funnel = SprtFunnel.from_error_rates(alpha=0.05, beta=0.10, dead_band=0.60)
    survivors_r1: list[dict[str, Any]] = []
    sprt_accepts = 0
    sprt_rejects = 0
    sprt_early_stops = 0
    sprt_dead_band_skips = 0
    pulls_by_round: dict[str, dict[str, int]] = {}

    round_sizes = [30, 50, 60, max(10, steps - 140)]
    for round_idx, slot_budget in enumerate(round_sizes, start=1):
        quotas = bandit.allocate_round_quotas(
            slot_budget,
            round_idx,
            has_exemplars=bandit.has_ready_exemplars,
            strategy="ucb",
        )
        pulls_by_round[f"round_{round_idx}"] = dict(quotas)
        for arm, count in quotas.items():
            for idx in range(count):
                is_true_fit = rng.random() < true_yields[arm]
                observations: list[tuple[float, float, float]] = [
                    (0.10, 0.10, 0.80),  # silent page inside dead-band -> Delta-L = 0
                ]
                for _ in range(4):
                    if is_true_fit:
                        observations.append((0.82, 0.10, 0.08))
                    else:
                        observations.append((0.12, 0.80, 0.08))
                res = funnel.evaluate_sequence(0.0, observations)
                sprt_dead_band_skips += res.dead_band_skips
                if res.stopped_early:
                    sprt_early_stops += 1
                admitted = res.verdict == "accept"
                if admitted:
                    sprt_accepts += 1
                    if round_idx == 1:
                        survivors_r1.append(
                            {
                                "entity_id": f"{arm}-r1-{idx}",
                                "score": round(res.posterior_probability, 4),
                            }
                        )
                    bandit.record_outcome(arm, admitted=True)
                else:
                    sprt_rejects += 1
                    bandit.record_outcome(
                        arm,
                        admitted=False,
                        rejection_reason=failure_reasons[arm],
                    )
        if round_idx == 1:
            bandit.update_bootstrap_exemplars(survivors_r1, min_score=0.92, min_count=5)

    # 4. Ground-truth-free SQLite decision-drift ledger separating explained vs silent drift
    with DecisionDriftLedger(":memory:", max_unexplained_rate=0.02, min_comparable=20) as ledger:
        ledger.begin_run("run-baseline")
        for idx in range(25):
            ledger.record(
                f"entity-{idx:02d}",
                "admission",
                "admit" if idx < 15 else "reject",
                inputs={"employees": 40 + idx, "region": "us-west"},
                spec_version="v1",
                model_version="classifier-1.0",
            )
        ledger.checkpoint()

        ledger.begin_run("run-candidate")
        for idx in range(25):
            if idx < 2:
                # Input legitimately changed -> decision flip is explained.
                ledger.record(
                    f"entity-{idx:02d}",
                    "admission",
                    "reject",
                    inputs={"employees": 4, "region": "us-west"},
                    spec_version="v1",
                    model_version="classifier-1.0",
                )
            elif idx in (10, 11, 12):
                # Byte-identical inputs & declared model, yet verdict flipped -> silent drift!
                ledger.record(
                    f"entity-{idx:02d}",
                    "admission",
                    "reject",
                    inputs={"employees": 40 + idx, "region": "us-west"},
                    spec_version="v1",
                    model_version="classifier-1.0",
                )
            else:
                ledger.record(
                    f"entity-{idx:02d}",
                    "admission",
                    "admit" if idx < 15 else "reject",
                    inputs={"employees": 40 + idx, "region": "us-west"},
                    spec_version="v1",
                    model_version="classifier-1.0",
                )
        drift_report = ledger.checkpoint()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "elapsed_ms": elapsed_ms,
        "calibration": calibration.to_dict(),
        "pilot_separation": separation.to_dict(),
        "outlier_shield": outlier_report.to_dict(),
        "bandit": {
            "pulls_by_round": pulls_by_round,
            "summary": bandit.summary(),
            "sprt": {
                "accepts": sprt_accepts,
                "rejects": sprt_rejects,
                "early_stops": sprt_early_stops,
                "dead_band_skips": sprt_dead_band_skips,
            },
        },
        "drift_report": drift_report.to_dict(),
    }


def _cmd_calibrate(args: argparse.Namespace) -> int:
    try:
        raw_text = (
            sys.stdin.read()
            if args.input == "-"
            else Path(args.input).read_text(encoding="utf-8")
        )
        payload = json.loads(raw_text)
        if not isinstance(payload, list):
            raise ValueError("Input JSON must be a list of labeled scores")
        cal = calibrate_tau_admit(
            payload,
            target_precision=args.target_precision,
            default_tau_admit=args.default_tau,
            min_samples=args.min_samples,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps(cal.to_dict(), indent=2))
    if args.strict and not cal.bound_met:
        return 2
    return 0


def _cmd_drift_report(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.is_file():
        print(json.dumps({"error": f"SQLite ledger not found: {db_path}"}), file=sys.stderr)
        return 1
    try:
        with DecisionDriftLedger(
            db_path,
            max_unexplained_rate=args.max_unexplained_rate,
            min_comparable=args.min_comparable,
        ) as ledger:
            report = ledger.compare_runs(
                baseline_run_id=args.baseline_run,
                current_run_id=args.current_run,
            )
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps(report.to_dict(), indent=2))
    return 2 if report.gate_failed else 0


def _cmd_demo(args: argparse.Namespace) -> int:
    result = run_offline_demo(steps=args.steps, seed=args.seed)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    cal = result["calibration"]
    sep = result["pilot_separation"]
    out = result["outlier_shield"]
    rev_stats = out["pair_stats"]["revenue/employees"]
    bandit_sum = result["bandit"]["summary"]
    rounds = result["bandit"]["pulls_by_round"]
    sprt = result["bandit"]["sprt"]
    drift = result["drift_report"]

    print(f"CONFORMAL DISCOVERY BANDIT OFFLINE DEMO ({result['elapsed_ms']:.1f} ms, stdlib only)")
    print("-" * 74)
    print(
        f"1. Conformal calibration (n={cal['sample_size']}): "
        f"tau_admit={cal['tau_admit']:.3f}, "
        f"conservative_precision={cal['conservative_precision']:.3f} "
        f"(bound_met={cal['bound_met']}, recall={cal['recall']:.3f})"
    )
    print(
        f"2. 3-way pilot diagnostics: health={sep['health']} "
        f"(pos={sep['positive_mass']:.2f}, amb={sep['ambiguous_mass']:.2f}, "
        f"neg={sep['negative_mass']:.2f}, gap={sep['separation_gap']:.2f})"
    )
    print(
        f"3. 10x cohort outlier shield: quarantined={out['quarantined_ids']}, "
        f"raw_mean=${rev_stats['raw_mean']:,.0f}/emp -> "
        f"shielded_mean=${rev_stats['shielded_mean']:,.0f}/emp "
        f"(median=${rev_stats['cohort_median']:,.0f}/emp)"
    )
    print(
        f"4. 4-channel bandit + dead-band SPRT ({bandit_sum['total_evaluated']} evals, "
        f"{bandit_sum['total_admitted']} admitted):"
    )
    print(f"   Round 1 quotas: {rounds['round_1']}")
    print(f"   Round 4 quotas: {rounds['round_4']}")
    print(
        f"   SPRT: accepts={sprt['accepts']}, rejects={sprt['rejects']}, "
        f"early_stops={sprt['early_stops']}, dead_band_skips={sprt['dead_band_skips']}"
    )
    print(f"   Rejection histogram: {bandit_sum['rejection_histogram']}")
    print(
        f"5. SQLite drift ledger ({drift['compared']} compared): "
        f"explained={drift['explained_flips_count']}, "
        f"unexplained={drift['unexplained_flips_count']} "
        f"({drift['unexplained_rate']:.1%}), gate_failed={drift['gate_failed']}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="conformal-discovery-bandit",
        description="Conformal threshold calibration, discovery bandit, and decision-drift CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate", help="Calibrate tau_admit from labeled JSON scores.")
    p_cal.add_argument("--input", "-i", default="-", help="JSON file path or '-' for stdin.")
    p_cal.add_argument("--target-precision", type=float, default=0.90)
    p_cal.add_argument("--default-tau", type=float, default=0.70)
    p_cal.add_argument("--min-samples", type=int, default=6)
    p_cal.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 when the finite-sample bound cannot be met.",
    )
    p_cal.set_defaults(func=_cmd_calibrate)

    p_drift = sub.add_parser(
        "drift-report",
        help="Inspect a persisted SQLite decision-drift ledger (exits 2 on gate failure).",
    )
    p_drift.add_argument("--db", required=True, help="Path to SQLite ledger file.")
    p_drift.add_argument("--baseline-run", default=None, help="Explicit baseline run_id.")
    p_drift.add_argument("--current-run", default=None, help="Target run_id (defaults to latest).")
    p_drift.add_argument("--max-unexplained-rate", type=float, default=0.02)
    p_drift.add_argument("--min-comparable", type=int, default=20)
    p_drift.set_defaults(func=_cmd_drift_report)

    p_demo = sub.add_parser("demo", help="Run the full offline demonstration.")
    p_demo.add_argument("--steps", type=int, default=200)
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--json", action="store_true", help="Emit full structured JSON output.")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = args.func
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())

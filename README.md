# conformal-discovery-bandit

**Cold-start discovery pipelines burn budget on dead channels, trust thresholds fit to tiny samples, let one conglomerate outlier wreck cohort statistics, and miss silent model regressions when no labeled ground truth exists.**
`conformal-discovery-bandit` enforces finite-sample conformal precision bounds, label-free 3-way pilot health gates, 10x median/MAD outlier shielding, a 4-channel Beta/UCB and Thompson bandit with a dead-band SPRT funnel, and an append-only SQLite decision-drift ledger using only the Python 3.11+ standard library.

[![CI](https://github.com/MarkLernReBar/conformal-discovery-bandit/actions/workflows/ci.yml/badge.svg)](https://github.com/MarkLernReBar/conformal-discovery-bandit/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Tests: 55 passed](https://img.shields.io/badge/tests-55%20passed-brightgreen.svg)
![Dependencies: stdlib only](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Why standard approaches break

Naive thresholds, static channel quotas, and raw flip-rate monitors fail silently in cold-start discovery runs where sample sizes are small, observations are sparse, and upstream models change without warning.

| Failure mode | What naive setups do | What conformal-discovery-bandit guarantees mechanically |
| --- | --- | --- |
| Small-sample threshold overfitting | Pick a score cutoff where empirical precision hits `1.0` on 8 items, overstating true precision on unseen candidates. | `calibrate_tau_admit` enforces the split-conformal `(k + 1)` bound `tp / (k + 1) >= target_precision`, returns `bound_met=False` on 8 of 8 (`8 / 9 = 0.889 < 0.90`), and falls back to `default_tau_admit` below `min_samples`. |
| Scaling spend on a collapsed pilot | Launch full discovery batches without checking whether classifier scores actually separate positives from negatives. | `diagnose_pilot_separation` partitions pilot scores without labels into negative, ambiguous, and positive mass and halts scaling on `ambiguous_collapse`, `negative_collapse`, or `positive_collapse`. |
| Giant outlier bleed distorting cohort stats | Average raw revenue per employee across a cohort, letting one 15-person subsidiary with `$600M` parent revenue inflate the mean from `$180,000` to `$3,498,333`. | `shield_cohort_outliers` computes robust median and MAD ratios across `n >= 10` records, quarantines `>= 10x` upper outliers, and preserves `shielded_mean = $180,000`. |
| Static channel splits and silent-page penalties | Fund low-yield channels equally across every round, or dock candidates every time a fetched page omits an attribute. | `ChannelDiscoveryBandit` shifts Round 2+ quotas toward winning channels while protecting a `20%` exploration floor and `35%` exemplar cap, and `SprtFunnel` applies exact `Delta-L = 0` whenever `p_not_stated >= 0.60`. |
| Silent model or prompt regressions | Track raw flip rate across runs, mixing legitimate data refreshes with silent upstream model drift. | `DecisionDriftLedger` hashes canonical inputs, `spec_version`, and `model_version` into append-only SQLite rows so every change is classified as `explained_input_change` or `unexplained_model_drift`. |

## Verify in 30 seconds

Install the package with development tools, run all 55 behavioral tests, and run the offline demo with zero API keys and zero network calls.

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

PYTHONPATH=src pytest -q
PYTHONPATH=src python3 examples/demo.py
```

Or install directly from GitHub and run the CLI:

```sh
pip install "git+https://github.com/MarkLernReBar/conformal-discovery-bandit.git"
conformal-discovery-bandit demo
```

Measured output from running `PYTHONPATH=src python3 examples/demo.py`:

```text
CONFORMAL DISCOVERY BANDIT OFFLINE DEMO (2.0 ms, stdlib only)
--------------------------------------------------------------------------
1. Conformal calibration (n=25): tau_admit=0.680, conservative_precision=0.923 (bound_met=True, recall=0.923)
2. 3-way pilot diagnostics: health=healthy (pos=0.48, amb=0.20, neg=0.32, gap=0.66)
3. 10x cohort outlier shield: quarantined=['org-outlier'], raw_mean=$3,498,333/emp -> shielded_mean=$180,000/emp (median=$180,000/emp)
4. 4-channel bandit + dead-band SPRT (200 evals, 99 admitted):
   Round 1 quotas: {'A_rosters': 10, 'B_scale_queries': 10, 'C_registries': 10, 'D_exemplars': 0}
   Round 4 quotas: {'A_rosters': 21, 'B_scale_queries': 10, 'C_registries': 13, 'D_exemplars': 16}
   SPRT: accepts=99, rejects=101, early_stops=200, dead_band_skips=200
   Rejection histogram: {'outside_target_geo': 33, 'excluded_business_model': 30, 'below_scale_floor': 19, 'stale_domain': 19}
5. SQLite drift ledger (25 compared): explained=2, unexplained=3 (12.0%), gate_failed=True
```

## Architecture and core mechanics

The library separates calibration, sequential search allocation, and post-decision drift auditing into three pure standard-library modules and a thin CLI.

```mermaid
flowchart TD
    PILOT["Cold-Start Pilot Cohort"]
    CAL["calibrator.py<br/>calibrate_tau_admit + diagnose_pilot_separation"]
    SHIELD["shield_cohort_outliers<br/>median/MAD >=10x ratio quarantine"]
    BANDIT["bandit.py<br/>ChannelDiscoveryBandit (Beta/UCB + Thompson)"]
    SPRT["SprtFunnel<br/>dead-band Delta-L=0 + early stop"]
    BOK["select_best_of_k<br/>utility ranking + <=35% per-source cap"]
    LEDGER["drift_ledger.py<br/>SQLite DecisionDriftLedger + SHA-256 inputs"]
    GATE["DriftReport CI Gate<br/>explained_input_change vs unexplained_model_drift"]

    PILOT --> CAL --> BANDIT
    PILOT --> SHIELD
    BANDIT --> SPRT --> BANDIT
    SPRT --> BOK --> LEDGER --> GATE
```

### 1. Finite-sample calibration, pilot health, and outlier shielding (`calibrator.py`)

`calibrate_tau_admit` evaluates every unique candidate score and midpoint, enforces `tp / (k + 1) >= target_precision`, and picks the threshold that maximizes recall under that finite-sample bound. `diagnose_pilot_separation` inspects score mass without labels before scaling, `diagnose_pilot_predicates` separates starved rules into binding mismatch, retrieval starvation, or unobservability without weakening criteria, and `shield_cohort_outliers` quarantines records whose numeric ratio exceeds `10x` the cohort median.

```python
from conformal_discovery_bandit import (
    calibrate_tau_admit,
    diagnose_pilot_separation,
    shield_cohort_outliers,
)

labeled = [(0.94, True), (0.91, True), (0.88, True), (0.85, True), (0.82, True),
           (0.79, True), (0.76, True), (0.73, True), (0.70, True), (0.68, True),
           (0.50, False), (0.25, False)]
cal = calibrate_tau_admit(labeled, target_precision=0.90)
assert cal.bound_met is True
assert cal.conservative_precision >= 0.90

sep = diagnose_pilot_separation([score for score, _ in labeled], min_pilot_size=12)
assert sep.safe_to_scale is True

rows = [{"entity_id": f"org-{i}", "revenue": 180_000 * 50, "employees": 50} for i in range(10)]
rows.append({"entity_id": "org-bleed", "revenue": "$600M", "employees": 15})
shield = shield_cohort_outliers(rows, ratio_pairs=[("revenue", "employees")])
assert shield.quarantined_ids == frozenset({"org-bleed"})
```

### 2. Multi-channel bandit, dead-band SPRT funnel, and Best-of-K selector (`bandit.py`)

`ChannelDiscoveryBandit` balances Round 1 quotas evenly across base arms with the exemplar arm set to `0`, then shifts Round 2+ slots toward high-yield arms via Beta-Bernoulli UCB or seeded Thompson sampling while maintaining at least `20%` exploration across base arms and capping the bootstrapped exemplar arm at `35%`. `SprtFunnel` accumulates clamped log-odds over `(p_met, p_viol, p_not_stated)` observations, contributes exact `0.0` inside the dead band (`p_not_stated >= 0.60`), and halts immediately when a candidate crosses the upper or lower decision boundary. `select_best_of_k` ranks survivors by composite utility with a `<= 35%` per-source cap.

```python
from conformal_discovery_bandit import (
    ARM_ROSTERS,
    ChannelDiscoveryBandit,
    SprtFunnel,
)

bandit = ChannelDiscoveryBandit(seed=42)
bandit.record_batch(ARM_ROSTERS, evaluated=20, admitted=15)
quotas = bandit.allocate_round_quotas(total_slots=40, round_idx=2, strategy="ucb")
assert sum(quotas.values()) == 40

funnel = SprtFunnel.from_error_rates(alpha=0.05, beta=0.10, dead_band=0.60)
result = funnel.evaluate_sequence(
    prior_log_odds=0.0,
    observations=[
        (0.05, 0.25, 0.70),  # silent observation inside dead band: exact Delta-L = 0
        (0.88, 0.08, 0.04),
        (0.86, 0.09, 0.05),
    ],
)
assert result.verdict == "accept"
assert result.dead_band_skips == 1
```

### 3. Ground-truth-free decision-drift ledger (`drift_ledger.py`)

`DecisionDriftLedger` stores committed runs in SQLite (or `:memory:`) with `BEFORE UPDATE` and `BEFORE DELETE` triggers enforcing append-only history. Recording a decision hashes its canonical input payload, `spec_version`, and `model_version` with SHA-256. Any decision flip on a changed hash is classified as `explained_input_change`, while any flip on an identical hash is classified as `unexplained_model_drift` and trips `gate_failed` once `unexplained_rate > max_unexplained_rate` and `compared >= min_comparable`.

```python
from conformal_discovery_bandit import DecisionDriftLedger

with DecisionDriftLedger(":memory:", max_unexplained_rate=0.02, min_comparable=20) as ledger:
    ledger.begin_run("run-1")
    for idx in range(25):
        ledger.record(
            f"ent-{idx}",
            "admission",
            "admit",
            inputs={"employees": 50 + idx},
            spec_version="v1",
            model_version="clf-1.0",
        )
    ledger.checkpoint()

    ledger.begin_run("run-2")
    for idx in range(25):
        verdict = "reject" if idx == 0 else "admit"
        ledger.record(
            f"ent-{idx}",
            "admission",
            verdict,
            inputs={"employees": 50 + idx},
            spec_version="v1",
            model_version="clf-1.0",
        )
    report = ledger.checkpoint()
    assert report.gate_failed is True
    assert report.unexplained_flips[0].kind == "unexplained_model_drift"
```

### 4. CLI commands (`cli.py`)

Run calibration, inspect persisted SQLite drift ledgers in CI, or execute the offline demo from the shell:

```sh
conformal-discovery-bandit calibrate --input scores.json --target-precision 0.90 --strict
conformal-discovery-bandit drift-report --db ledger.sqlite --max-unexplained-rate 0.02
conformal-discovery-bandit demo --steps 200 --seed 42
```

`drift-report` exits with code `0` when the gate passes, code `2` when `gate_failed` is `True`, and code `1` on missing files or invalid arguments.

## Repository layout

```text
src/conformal_discovery_bandit/
  calibrator.py    finite-sample conformal calibration, 3-way pilot diagnostics, 10x outlier shield
  bandit.py        4-channel Beta/UCB + Thompson bandit, dead-band SprtFunnel, Best-of-K selector
  drift_ledger.py  append-only SQLite DecisionDriftLedger and canonical SHA-256 input hashing
  cli.py           calibrate, drift-report, and demo commands
  py.typed         PEP 561 type marker
examples/
  demo.py          2.0 ms offline demo exercising calibration, shielding, bandit, SPRT, and drift
tests/
  test_calibrator.py
  test_bandit.py
  test_drift_ledger.py
  test_cli_and_demo.py
```

## Development

Run linting, strict type checking, tests, the offline demo, and a wheel build locally:

```sh
ruff check src tests examples
mypy src --ignore-missing-imports
PYTHONPATH=src pytest -q
PYTHONPATH=src python3 examples/demo.py
pip wheel --no-deps --no-build-isolation -w dist .
```

<!-- PORTFOLIO_STACK_START -->
## Part of the Proof-Carrying Agents stack

This repository belongs to **Layer 1. Honest perception, prospect intelligence, and grounded decisions** in Mark Lerner's open-source [Proof-Carrying Agents portfolio](https://github.com/MarkLernReBar). Every repository replaces prompt guesswork with a mechanical check you can verify offline.

| Repository | Mechanical guarantee |
| --- | --- |
| [openprospect](https://github.com/MarkLernReBar/openprospect) | Open-source, provider-agnostic B2B prospect research and enrichment plugin for Claude Code, Codex, Cursor, and Antigravity (8 skills, 10 MCP tools) |
| [domain-footprint-probe](https://github.com/MarkLernReBar/domain-footprint-probe) | Zero-LLM operational software fingerprinter, static-plus-XHR inventory counter, zero-eval recipe compiler, and public registry clients |
| [localcrawl](https://github.com/MarkLernReBar/localcrawl) | Self-hosted, SSRF-hardened Firecrawl-compatible API, CLI, Python SDK, and MCP server |
| **conformal-discovery-bandit** (this repo) | Cold-start conformal threshold calibrator, 4-channel SPRT discovery bandit, and ground-truth-free decision-drift ledger |
| [decision-spec](https://github.com/MarkLernReBar/decision-spec) | YAML decision compiler with selection over generation and conformal calibration |
| [evidence-web](https://github.com/MarkLernReBar/evidence-web) | SSRF DNS-pinned web fetch, HTTP 200 CAPTCHA guards, and CDP render checks |
| [quotebank](https://github.com/MarkLernReBar/quotebank) | Zero-AWS TypeScript HMAC search relays, R2 Page Bank, DO pacer, and 0ms quote verification |
| [fact-truth-spine](https://github.com/MarkLernReBar/fact-truth-spine) | Prompt-injection HTML sanitizer, exact-offset UUIDv5 fact spine, 6-stage eligibility DAG, and 9-dim supply safety |
| [mail-oracle](https://github.com/MarkLernReBar/mail-oracle) | Pure-Python RFC 1035 DNS topology, 4-tier email lattice, and zero-false-verified QA |
| [measured-osint-skills](https://github.com/MarkLernReBar/measured-osint-skills) | Holdout-measured OSINT agent skills with explicit refusal contracts |
| [mobile-intel-waterfall](https://github.com/MarkLernReBar/mobile-intel-waterfall) | 4-tier early-stop mobile discovery waterfall with cached Twilio Lookup validation |

Explore all 6 layers and the complete 50-repository architecture map on the [MarkLernReBar profile](https://github.com/MarkLernReBar).
<!-- PORTFOLIO_STACK_END -->

## License

MIT License. Copyright (c) 2026 Mark Lerner. See [LICENSE](LICENSE).

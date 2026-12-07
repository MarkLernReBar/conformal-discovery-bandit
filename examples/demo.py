#!/usr/bin/env python3
"""Fast offline demo for conformal-discovery-bandit (<200ms, stdlib only).

Exercises all four mechanical guarantees with zero API keys and zero network calls:
1. Cold-start finite-sample conformal threshold calibration (tau_admit).
2. Label-free 3-way pilot separation diagnostics.
3. Cohort 10x ratio outlier shielding against parent-entity metric bleed.
4. 4-channel Beta/UCB discovery bandit + dead-band SPRT funnel over 200 synthetic steps.
5. Ground-truth-free SQLite decision-drift ledger separating explained edits from silent drift.
"""

from __future__ import annotations

from conformal_discovery_bandit.cli import main


def run() -> int:
    return main(["demo", "--steps", "200", "--seed", "42"])


if __name__ == "__main__":
    raise SystemExit(run())

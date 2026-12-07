"""Behavioral tests for the ground-truth-free SQLite DecisionDriftLedger."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from conformal_discovery_bandit import (
    DecisionDriftLedger,
    LedgerImmutabilityError,
    canonical_inputs_hash,
)


def test_canonical_inputs_hash_is_order_invariant_and_version_sensitive() -> None:
    h1 = canonical_inputs_hash(
        {"b": 2, "a": 1, "tags": {"west", "core"}},
        spec_version="v1",
        model_version="m1",
    )
    h2 = canonical_inputs_hash(
        {"a": 1, "tags": {"core", "west"}, "b": 2},
        spec_version="v1",
        model_version="m1",
    )
    h_spec = canonical_inputs_hash(
        {"a": 1, "tags": {"core", "west"}, "b": 2},
        spec_version="v2",
        model_version="m1",
    )
    h_model = canonical_inputs_hash(
        {"a": 1, "tags": {"core", "west"}, "b": 2},
        spec_version="v1",
        model_version="m2",
    )
    assert h1 == h2
    assert h1 != h_spec
    assert h1 != h_model


def test_baseline_run_reports_new_decisions_and_passes() -> None:
    with DecisionDriftLedger(":memory:") as ledger:
        ledger.begin_run("run-001")
        for i in range(25):
            ledger.record(
                f"ent-{i}",
                "fit",
                "admit",
                inputs={"employees": 50 + i},
                spec_version="v1",
                model_version="m1",
            )
        rep = ledger.checkpoint()
        assert rep.previous_run_id is None
        assert rep.compared == 0
        assert rep.new_decisions == 25
        assert rep.gate_failed is False
        assert rep.status == "insufficient_baseline"


def test_separates_explained_input_changes_from_unexplained_model_drift() -> None:
    with DecisionDriftLedger(
        ":memory:", max_unexplained_rate=0.02, min_comparable=20
    ) as ledger:
        ledger.begin_run("run-1")
        for i in range(25):
            ledger.record(
                f"ent-{i}",
                "admission",
                "admit",
                inputs={"revenue": 5_000_000, "region": "us"},
                spec_version="v1",
                model_version="model-a",
            )
        ledger.checkpoint()

        # Run 2: 5 input edits flip decisions (explained) + 0 unexplained flips -> PASS!
        ledger.begin_run("run-2")
        for i in range(25):
            if i < 5:
                ledger.record(
                    f"ent-{i}",
                    "admission",
                    "reject",
                    inputs={"revenue": 100_000, "region": "us"},
                    spec_version="v1",
                    model_version="model-a",
                )
            else:
                ledger.record(
                    f"ent-{i}",
                    "admission",
                    "admit",
                    inputs={"revenue": 5_000_000, "region": "us"},
                    spec_version="v1",
                    model_version="model-a",
                )
        rep2 = ledger.checkpoint()
        assert rep2.compared == 25
        assert len(rep2.explained_flips) == 5
        assert len(rep2.unexplained_flips) == 0
        assert all(f.kind == "explained_input_change" for f in rep2.explained_flips)
        assert rep2.gate_failed is False
        assert rep2.status == "pass"

        # Run 3: 2 silent flips on byte-identical inputs (8% > 2%) -> FAIL!
        ledger.begin_run("run-3")
        for i in range(25):
            if i < 5:
                ledger.record(
                    f"ent-{i}",
                    "admission",
                    "reject",
                    inputs={"revenue": 100_000, "region": "us"},
                    spec_version="v1",
                    model_version="model-a",
                )
            elif i in (10, 11):
                ledger.record(
                    f"ent-{i}",
                    "admission",
                    "reject",
                    inputs={"revenue": 5_000_000, "region": "us"},
                    spec_version="v1",
                    model_version="model-a",
                )
            else:
                ledger.record(
                    f"ent-{i}",
                    "admission",
                    "admit",
                    inputs={"revenue": 5_000_000, "region": "us"},
                    spec_version="v1",
                    model_version="model-a",
                )
        rep3 = ledger.checkpoint()
        assert rep3.compared == 25
        assert len(rep3.explained_flips) == 0
        assert len(rep3.unexplained_flips) == 2
        assert all(f.kind == "unexplained_model_drift" for f in rep3.unexplained_flips)
        assert rep3.unexplained_rate == pytest.approx(2 / 25)
        assert rep3.gate_failed is True
        assert rep3.status == "fail"


def test_declared_model_upgrade_classifies_flips_as_explained() -> None:
    with DecisionDriftLedger(":memory:", min_comparable=5) as ledger:
        ledger.begin_run("run-v1")
        for i in range(5):
            ledger.record(
                f"ent-{i}",
                "tier",
                "B",
                inputs={"employees": 80},
                spec_version="v1",
                model_version="model-1.0",
            )
        ledger.checkpoint()

        ledger.begin_run("run-v2")
        for i in range(5):
            ledger.record(
                f"ent-{i}",
                "tier",
                "A",
                inputs={"employees": 80},
                spec_version="v1",
                model_version="model-2.0",
            )
        rep = ledger.checkpoint()
        assert len(rep.explained_flips) == 5
        assert len(rep.unexplained_flips) == 0
        assert rep.gate_failed is False


def test_multi_decision_key_isolation_per_entity() -> None:
    with DecisionDriftLedger(":memory:", min_comparable=2) as ledger:
        ledger.begin_run("r1")
        ledger.record("org-1", "admission", "admit", inputs={"x": 1})
        ledger.record("org-1", "tier", "A", inputs={"x": 1})
        ledger.checkpoint()

        ledger.begin_run("r2")
        ledger.record("org-1", "admission", "admit", inputs={"x": 1})
        ledger.record("org-1", "tier", "B", inputs={"x": 1})
        rep = ledger.checkpoint()
        assert rep.compared == 2
        assert rep.unchanged == 1
        assert len(rep.unexplained_flips) == 1
        assert rep.unexplained_flips[0].decision_key == "tier"


def test_sqlite_persistence_reopen_compare_runs_and_immutability(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "drift.sqlite"
    with DecisionDriftLedger(db_file, min_comparable=2, max_unexplained_rate=0.0) as ledger:
        ledger.begin_run("r1")
        ledger.record("e1", "gate", True, inputs={"k": "v1"})
        ledger.record("e2", "gate", False, inputs={"k": "v2"})
        ledger.checkpoint()

        ledger.begin_run("r2")
        ledger.record("e1", "gate", False, inputs={"k": "v1"})  # silent drift
        ledger.record("e2", "gate", False, inputs={"k": "v2"})
        ledger.checkpoint()

    # Reopen persisted SQLite file in a brand-new ledger instance.
    with DecisionDriftLedger(db_file, min_comparable=2, max_unexplained_rate=0.0) as reopened:
        assert reopened.list_runs() == ["r1", "r2"]
        rep = reopened.compare_runs("r1", "r2")
        assert rep.gate_failed is True
        assert len(rep.unexplained_flips) == 1
        latest = reopened.get_latest_decision("e1", "gate")
        assert latest is not None
        assert latest["decision"] is False

        with pytest.raises(LedgerImmutabilityError):
            reopened.begin_run("r1")

    # Verify SQLite triggers block direct UPDATE / DELETE tampering.
    conn = sqlite3.connect(str(db_file))
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE decisions SET decision_json = 'true' WHERE entity_id = 'e1'")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM decisions WHERE entity_id = 'e1'")
    finally:
        conn.close()


def test_min_comparable_prevents_false_gate_failure_on_tiny_runs() -> None:
    with DecisionDriftLedger(
        ":memory:", max_unexplained_rate=0.02, min_comparable=20
    ) as ledger:
        ledger.begin_run("r1")
        ledger.record("e1", "fit", "yes", inputs={"a": 1})
        ledger.checkpoint()

        ledger.begin_run("r2")
        ledger.record("e1", "fit", "no", inputs={"a": 1})
        rep = ledger.checkpoint()
        assert len(rep.unexplained_flips) == 1
        assert rep.unexplained_rate == 1.0
        assert rep.gate_failed is False
        assert rep.status == "insufficient_baseline"


def test_ledger_supports_precomputed_hash_and_validates_lifecycle() -> None:
    with DecisionDriftLedger(":memory:") as ledger:
        with pytest.raises(RuntimeError):
            ledger.record("e1", "k", True, inputs={"x": 1})
        with pytest.raises(RuntimeError):
            ledger.checkpoint()

        ledger.begin_run("r1")
        h = ledger.record("e1", "k", True, inputs_hash="sha256:custom-abc")
        assert h == "sha256:custom-abc"
        with pytest.raises(ValueError):
            ledger.record("e2", "k", True, inputs={"a": 1}, inputs_hash="sha256:dup")
        with pytest.raises(ValueError):
            ledger.record("e2", "k", True)
        with pytest.raises(ValueError):
            ledger.record("", "k", True, inputs={"a": 1})
        ledger.checkpoint()

    with pytest.raises(ValueError):
        DecisionDriftLedger(":memory:", max_unexplained_rate=1.5)
    with pytest.raises(ValueError):
        DecisionDriftLedger(":memory:", min_comparable=0)


def test_partial_overlap_runs_keep_per_key_baseline() -> None:
    with DecisionDriftLedger(":memory:", min_comparable=2, max_unexplained_rate=0.0) as ledger:
        ledger.begin_run("r1")
        ledger.record("e1", "fit", "admit", inputs={"x": 1})
        ledger.record("e2", "fit", "admit", inputs={"x": 2})
        ledger.checkpoint()

        # Run 2 only touches e1.
        ledger.begin_run("r2")
        ledger.record("e1", "fit", "admit", inputs={"x": 1})
        ledger.checkpoint()

        # Run 3 silently flips e2 on identical inputs; baseline from r1 still catches it.
        ledger.begin_run("r3")
        ledger.record("e1", "fit", "admit", inputs={"x": 1})
        ledger.record("e2", "fit", "reject", inputs={"x": 2})
        rep = ledger.checkpoint()
        assert rep.compared == 2
        assert len(rep.unexplained_flips) == 1
        assert rep.unexplained_flips[0].entity_id == "e2"
        assert rep.unexplained_flips[0].previous_run_id == "r1"
        assert rep.gate_failed is True


def test_structured_decision_key_order_is_not_a_flip() -> None:
    with DecisionDriftLedger(":memory:", min_comparable=1) as ledger:
        ledger.begin_run("r1")
        ledger.record("e1", "meta", {"tier": "A", "score": 0.9}, inputs={"a": 1})
        ledger.checkpoint()

        ledger.begin_run("r2")
        ledger.record("e1", "meta", {"score": 0.9, "tier": "A"}, inputs={"a": 1})
        rep = ledger.checkpoint()
        assert rep.unchanged == 1
        assert rep.unexplained_flips == ()
        assert rep.explained_flips == ()


def test_restaging_uncommitted_key_and_compare_runs_errors() -> None:
    with DecisionDriftLedger(":memory:") as ledger:
        with pytest.raises(ValueError):
            ledger.compare_runs()

        ledger.begin_run("r1")
        ledger.record("e1", "fit", "reject", inputs={"n": 1})
        ledger.record("e1", "fit", "admit", inputs={"n": 1})
        ledger.checkpoint()

        latest = ledger.get_latest_decision("e1", "fit")
        assert latest is not None
        assert latest["decision"] == "admit"
        with pytest.raises(ValueError):
            ledger.compare_runs(baseline_run_id="missing", current_run_id="r1")
        with pytest.raises(ValueError):
            ledger.compare_runs(baseline_run_id="r1", current_run_id="missing")

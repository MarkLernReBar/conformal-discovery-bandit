"""Behavioral tests for the CLI commands and offline demo script."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conformal_discovery_bandit import DecisionDriftLedger
from conformal_discovery_bandit.cli import main, run_offline_demo


def test_cli_calibrate_from_file_and_strict_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good_file = tmp_path / "scores.json"
    good_file.write_text(
        json.dumps([[0.95 - i * 0.02, True] for i in range(10)] + [[0.20, False]]),
        encoding="utf-8",
    )
    rc = main(["calibrate", "--input", str(good_file), "--target-precision", "0.90", "--strict"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bound_met"] is True
    assert payload["conservative_precision"] >= 0.90

    tiny_file = tmp_path / "tiny.json"
    tiny_file.write_text(json.dumps([[0.9, True], [0.8, True]]), encoding="utf-8")
    rc_strict = main(["calibrate", "--input", str(tiny_file), "--strict"])
    assert rc_strict == 2
    payload_tiny = json.loads(capsys.readouterr().out)
    assert payload_tiny["bound_met"] is False


def test_cli_calibrate_rejects_invalid_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not-json", encoding="utf-8")
    rc = main(["calibrate", "--input", str(bad_file)])
    assert rc == 1
    err = json.loads(capsys.readouterr().err)
    assert "error" in err


def test_cli_drift_report_pass_fail_and_missing_db(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_rc = main(["drift-report", "--db", str(tmp_path / "missing.sqlite")])
    assert missing_rc == 1
    capsys.readouterr()

    db_path = tmp_path / "ledger.sqlite"
    with DecisionDriftLedger(db_path) as ledger:
        ledger.begin_run("r1")
        for i in range(25):
            ledger.record(f"e-{i}", "fit", "admit", inputs={"n": i})
        ledger.checkpoint()

        ledger.begin_run("r2")
        for i in range(25):
            ledger.record(f"e-{i}", "fit", "admit", inputs={"n": i})
        ledger.checkpoint()

        ledger.begin_run("r3")
        for i in range(25):
            verdict = "reject" if i < 3 else "admit"
            ledger.record(f"e-{i}", "fit", verdict, inputs={"n": i})
        ledger.checkpoint()

    rc_pass = main(
        ["drift-report", "--db", str(db_path), "--baseline-run", "r1", "--current-run", "r2"]
    )
    assert rc_pass == 0
    out_pass = json.loads(capsys.readouterr().out)
    assert out_pass["gate_failed"] is False

    rc_fail = main(["drift-report", "--db", str(db_path)])
    assert rc_fail == 2
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["gate_failed"] is True
    assert out_fail["unexplained_flips_count"] == 3


def test_cli_demo_json_and_text_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc_json = main(["demo", "--steps", "200", "--seed", "42", "--json"])
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert data["calibration"]["bound_met"] is True
    assert data["pilot_separation"]["health"] == "healthy"
    assert data["outlier_shield"]["quarantined_ids"] == ["org-outlier"]
    assert data["bandit"]["summary"]["total_evaluated"] == 200
    assert data["drift_report"]["explained_flips_count"] == 2
    assert data["drift_report"]["unexplained_flips_count"] == 3
    assert data["drift_report"]["gate_failed"] is True

    rc_text = main(["demo", "--steps", "200", "--seed", "42"])
    assert rc_text == 0
    text = capsys.readouterr().out
    assert "CONFORMAL DISCOVERY BANDIT OFFLINE DEMO" in text
    assert "gate_failed=True" in text


def test_examples_demo_script_executes_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    demo_path = repo_root / "examples" / "demo.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    proc = subprocess.run(
        [sys.executable, str(demo_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CONFORMAL DISCOVERY BANDIT OFFLINE DEMO" in proc.stdout

    # Confirm the core pipeline stays fast offline.
    payload = run_offline_demo(steps=200, seed=42)
    assert payload["elapsed_ms"] < 2000.0


def test_cli_calibrate_reads_from_stdin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import io

    rows = [[0.96 - i * 0.02, True] for i in range(10)] + [[0.15, False]]
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(rows)))
    rc = main(["calibrate", "--input", "-", "--target-precision", "0.90"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["bound_met"] is True
    assert data["sample_size"] == 11

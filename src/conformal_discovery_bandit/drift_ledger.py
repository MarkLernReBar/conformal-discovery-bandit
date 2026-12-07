"""Ground-truth-free input-hashed decision-drift ledger backed by SQLite or in-memory SQLite.

Every recorded decision is keyed by ``(entity_id, decision_key)`` and pinned to a SHA-256
digest of its canonical inputs, specification version, and declared model version. When a
decision changes across runs, the ledger mechanically separates:

- ``explained_input_change``: the canonical input digest changed.
- ``unexplained_model_drift``: the canonical input digest is byte-identical, yet the output
  changed anyway (silent upstream model regression, undeclared prompt edit, or nondeterminism).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

DEFAULT_MAX_UNEXPLAINED_RATE = 0.02
DEFAULT_MIN_COMPARABLE = 20

FlipKind = Literal["explained_input_change", "unexplained_model_drift"]
GateStatus = Literal["pass", "fail", "insufficient_baseline"]

_UNSET: Any = object()

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_seq INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    decision_key TEXT NOT NULL,
    decision_json TEXT NOT NULL,
    inputs_hash TEXT NOT NULL,
    spec_version TEXT NOT NULL,
    model_version TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    UNIQUE(run_id, entity_id, decision_key),
    FOREIGN KEY(run_seq) REFERENCES runs(run_seq)
);

CREATE INDEX IF NOT EXISTS idx_decisions_lookup
    ON decisions(entity_id, decision_key, run_seq DESC);

CREATE INDEX IF NOT EXISTS idx_decisions_run
    ON decisions(run_id);

CREATE TRIGGER IF NOT EXISTS trg_decisions_no_update
BEFORE UPDATE ON decisions
BEGIN
    SELECT RAISE(ABORT, 'decisions table is append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_decisions_no_delete
BEFORE DELETE ON decisions
BEGIN
    SELECT RAISE(ABORT, 'decisions table is append-only');
END;
"""


class LedgerImmutabilityError(RuntimeError):
    """Raised when a caller attempts to overwrite an already-committed ledger run."""


def _normalize_for_json(value: Any) -> Any:
    """Convert nested Python values into deterministic JSON-serializable structures."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _normalize_for_json(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        items = sorted(value.items(), key=lambda kv: str(kv[0]))
        return {str(k): _normalize_for_json(v) for k, v in items}
    if isinstance(value, (set, frozenset)):
        normalized_items = [_normalize_for_json(v) for v in value]
        return sorted(
            normalized_items,
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
        )
    if isinstance(value, (list, tuple)):
        return [_normalize_for_json(v) for v in value]
    return str(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _normalize_for_json(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def canonical_inputs_hash(
    inputs: Any,
    *,
    spec_version: str = "",
    model_version: str = "",
) -> str:
    """Compute a deterministic SHA-256 digest of decision inputs, spec version, and model."""
    envelope = {
        "inputs": inputs,
        "spec_version": str(spec_version),
        "model_version": str(model_version),
    }
    return hashlib.sha256(_canonical_json(envelope).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DecisionFlip:
    """One decision change between a baseline and a subsequent run."""

    entity_id: str
    decision_key: str
    kind: FlipKind
    previous_run_id: str
    current_run_id: str
    previous_decision: Any
    current_decision: Any
    previous_inputs_hash: str
    current_inputs_hash: str
    previous_model_version: str
    current_model_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "decision_key": self.decision_key,
            "kind": self.kind,
            "previous_run_id": self.previous_run_id,
            "current_run_id": self.current_run_id,
            "previous_decision": self.previous_decision,
            "current_decision": self.current_decision,
            "previous_inputs_hash": self.previous_inputs_hash,
            "current_inputs_hash": self.current_inputs_hash,
            "previous_model_version": self.previous_model_version,
            "current_model_version": self.current_model_version,
        }


@dataclass(frozen=True)
class DriftReport:
    """Ground-truth-free drift classification report for one run against a baseline."""

    run_id: str
    previous_run_id: str | None
    compared: int
    unchanged: int
    new_decisions: int
    explained_flips: tuple[DecisionFlip, ...]
    unexplained_flips: tuple[DecisionFlip, ...]
    max_unexplained_rate: float = DEFAULT_MAX_UNEXPLAINED_RATE
    min_comparable: int = DEFAULT_MIN_COMPARABLE

    @property
    def unexplained_rate(self) -> float:
        return (len(self.unexplained_flips) / self.compared) if self.compared > 0 else 0.0

    @property
    def explained_rate(self) -> float:
        return (len(self.explained_flips) / self.compared) if self.compared > 0 else 0.0

    @property
    def total_flip_rate(self) -> float:
        flips = len(self.explained_flips) + len(self.unexplained_flips)
        return (flips / self.compared) if self.compared > 0 else 0.0

    @property
    def gate_failed(self) -> bool:
        return (
            self.compared >= self.min_comparable
            and self.unexplained_rate > self.max_unexplained_rate
        )

    @property
    def status(self) -> GateStatus:
        if self.compared < self.min_comparable:
            return "insufficient_baseline"
        return "fail" if self.gate_failed else "pass"

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "previous_run_id": self.previous_run_id,
            "status": self.status,
            "compared": self.compared,
            "unchanged": self.unchanged,
            "new_decisions": self.new_decisions,
            "explained_flips_count": len(self.explained_flips),
            "unexplained_flips_count": len(self.unexplained_flips),
            "explained_rate": round(self.explained_rate, 6),
            "unexplained_rate": round(self.unexplained_rate, 6),
            "total_flip_rate": round(self.total_flip_rate, 6),
            "max_unexplained_rate": self.max_unexplained_rate,
            "min_comparable": self.min_comparable,
            "gate_failed": self.gate_failed,
            "unexplained_examples": [f.to_dict() for f in self.unexplained_flips[:10]],
            "explained_examples": [f.to_dict() for f in self.explained_flips[:10]],
        }


@dataclass(frozen=True)
class _StagedEntry:
    entity_id: str
    decision_key: str
    decision: Any
    decision_json: str
    inputs_hash: str
    spec_version: str
    model_version: str
    metadata_json: str


class DecisionDriftLedger:
    """Append-only SQLite (file or ``:memory:``) ledger separating input edits from model drift."""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        max_unexplained_rate: float = DEFAULT_MAX_UNEXPLAINED_RATE,
        min_comparable: int = DEFAULT_MIN_COMPARABLE,
    ) -> None:
        if not (0.0 <= max_unexplained_rate <= 1.0):
            raise ValueError(
                f"max_unexplained_rate must lie in [0.0, 1.0]; got {max_unexplained_rate!r}"
            )
        if min_comparable < 1:
            raise ValueError(f"min_comparable must be >= 1; got {min_comparable!r}")

        self.max_unexplained_rate = float(max_unexplained_rate)
        self.min_comparable = int(min_comparable)
        self.path: str = ":memory:" if path is None else str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

        self._active_run_id: str | None = None
        self._staged: dict[tuple[str, str], _StagedEntry] = {}

    def __enter__(self) -> DecisionDriftLedger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def list_runs(self) -> list[str]:
        """Return committed run IDs in chronological insertion order."""
        rows = self._conn.execute("SELECT run_id FROM runs ORDER BY run_seq ASC").fetchall()
        return [str(row["run_id"]) for row in rows]

    def begin_run(self, run_id: str) -> None:
        """Start staging decisions for a new run."""
        cleaned = str(run_id).strip()
        if not cleaned:
            raise ValueError("run_id must be a non-empty string")
        existing = self._conn.execute(
            "SELECT 1 FROM runs WHERE run_id = ?", (cleaned,)
        ).fetchone()
        if existing is not None:
            raise LedgerImmutabilityError(f"Run {cleaned!r} is already committed in the ledger")
        self._active_run_id = cleaned
        self._staged = {}

    def record(
        self,
        entity_id: str,
        decision_key: str,
        decision: Any,
        *,
        inputs: Any = _UNSET,
        inputs_hash: str | None = None,
        spec_version: str = "",
        model_version: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Stage one decision for ``(entity_id, decision_key)`` in the active run."""
        if self._active_run_id is None:
            raise RuntimeError("No active run; call begin_run(run_id) before record(...)")
        eid = str(entity_id).strip()
        dkey = str(decision_key).strip()
        if not eid or not dkey:
            raise ValueError("entity_id and decision_key must both be non-empty strings")

        if inputs is not _UNSET and inputs_hash is not None:
            raise ValueError("Provide either inputs or inputs_hash, not both")
        if inputs is not _UNSET:
            digest = canonical_inputs_hash(
                inputs, spec_version=spec_version, model_version=model_version
            )
        elif inputs_hash is not None and str(inputs_hash).strip():
            digest = str(inputs_hash).strip()
        else:
            raise ValueError("Either inputs or a non-empty inputs_hash is required")

        entry = _StagedEntry(
            entity_id=eid,
            decision_key=dkey,
            decision=_normalize_for_json(decision),
            decision_json=_canonical_json(decision),
            inputs_hash=digest,
            spec_version=str(spec_version),
            model_version=str(model_version),
            metadata_json=_canonical_json(dict(metadata or {})),
        )
        self._staged[(eid, dkey)] = entry
        return digest

    def _load_baseline_map(
        self,
        *,
        baseline_run_id: str | None,
        before_run_seq: int | None = None,
    ) -> tuple[str | None, dict[tuple[str, str], dict[str, Any]]]:
        if baseline_run_id is not None:
            exists = self._conn.execute(
                "SELECT run_seq FROM runs WHERE run_id = ?", (baseline_run_id,)
            ).fetchone()
            if exists is None:
                raise ValueError(f"Baseline run {baseline_run_id!r} not found in ledger")
            rows = self._conn.execute(
                """
                SELECT run_id, entity_id, decision_key, decision_json, inputs_hash,
                       spec_version, model_version
                FROM decisions
                WHERE run_id = ?
                """,
                (baseline_run_id,),
            ).fetchall()
            mapping = {
                (str(r["entity_id"]), str(r["decision_key"])): dict(r) for r in rows
            }
            return baseline_run_id, mapping

        if before_run_seq is None:
            prev_row = self._conn.execute(
                "SELECT run_id, run_seq FROM runs ORDER BY run_seq DESC LIMIT 1"
            ).fetchone()
        else:
            prev_row = self._conn.execute(
                "SELECT run_id, run_seq FROM runs WHERE run_seq < ? ORDER BY run_seq DESC LIMIT 1",
                (before_run_seq,),
            ).fetchone()
        if prev_row is None:
            return None, {}

        latest_run_id = str(prev_row["run_id"])
        max_seq = int(prev_row["run_seq"])
        rows = self._conn.execute(
            """
            SELECT d.run_id, d.entity_id, d.decision_key, d.decision_json,
                   d.inputs_hash, d.spec_version, d.model_version
            FROM decisions d
            INNER JOIN (
                SELECT entity_id, decision_key, MAX(run_seq) AS max_seq
                FROM decisions
                WHERE run_seq <= ?
                GROUP BY entity_id, decision_key
            ) latest
              ON d.entity_id = latest.entity_id
             AND d.decision_key = latest.decision_key
             AND d.run_seq = latest.max_seq
            """,
            (max_seq,),
        ).fetchall()
        mapping = {(str(r["entity_id"]), str(r["decision_key"])): dict(r) for r in rows}
        return latest_run_id, mapping

    @staticmethod
    def _build_report(
        *,
        run_id: str,
        previous_run_id: str | None,
        baseline: Mapping[tuple[str, str], Mapping[str, Any]],
        current_entries: Mapping[tuple[str, str], Mapping[str, Any]],
        max_unexplained_rate: float,
        min_comparable: int,
    ) -> DriftReport:
        compared = 0
        unchanged = 0
        new_decisions = 0
        explained: list[DecisionFlip] = []
        unexplained: list[DecisionFlip] = []

        for key in sorted(current_entries.keys()):
            cur = current_entries[key]
            prev = baseline.get(key)
            if prev is None:
                new_decisions += 1
                continue
            compared += 1
            if str(prev["decision_json"]) == str(cur["decision_json"]):
                unchanged += 1
                continue

            same_inputs = str(prev["inputs_hash"]) == str(cur["inputs_hash"])
            kind: FlipKind = (
                "unexplained_model_drift" if same_inputs else "explained_input_change"
            )
            flip = DecisionFlip(
                entity_id=key[0],
                decision_key=key[1],
                kind=kind,
                previous_run_id=str(prev["run_id"]),
                current_run_id=run_id,
                previous_decision=json.loads(str(prev["decision_json"])),
                current_decision=json.loads(str(cur["decision_json"])),
                previous_inputs_hash=str(prev["inputs_hash"]),
                current_inputs_hash=str(cur["inputs_hash"]),
                previous_model_version=str(prev["model_version"]),
                current_model_version=str(cur["model_version"]),
            )
            if same_inputs:
                unexplained.append(flip)
            else:
                explained.append(flip)

        return DriftReport(
            run_id=run_id,
            previous_run_id=previous_run_id,
            compared=compared,
            unchanged=unchanged,
            new_decisions=new_decisions,
            explained_flips=tuple(explained),
            unexplained_flips=tuple(unexplained),
            max_unexplained_rate=max_unexplained_rate,
            min_comparable=min_comparable,
        )

    def checkpoint(
        self,
        *,
        baseline_run_id: str | None = None,
        max_unexplained_rate: float | None = None,
        min_comparable: int | None = None,
    ) -> DriftReport:
        """Compare the active run against its baseline, persist atomically, and return report."""
        if self._active_run_id is None:
            raise RuntimeError("No active run; call begin_run(run_id) before checkpoint()")

        run_id = self._active_run_id
        rate_limit = (
            self.max_unexplained_rate
            if max_unexplained_rate is None
            else float(max_unexplained_rate)
        )
        min_comp = self.min_comparable if min_comparable is None else int(min_comparable)

        prev_run_id, baseline = self._load_baseline_map(baseline_run_id=baseline_run_id)
        current_map = {
            key: {
                "run_id": run_id,
                "entity_id": entry.entity_id,
                "decision_key": entry.decision_key,
                "decision_json": entry.decision_json,
                "inputs_hash": entry.inputs_hash,
                "spec_version": entry.spec_version,
                "model_version": entry.model_version,
            }
            for key, entry in self._staged.items()
        }

        report = self._build_report(
            run_id=run_id,
            previous_run_id=prev_run_id,
            baseline=baseline,
            current_entries=current_map,
            max_unexplained_rate=rate_limit,
            min_comparable=min_comp,
        )

        now_iso = datetime.now(UTC).isoformat()
        with self._conn:
            cursor = self._conn.execute(
                "INSERT INTO runs(run_id, created_at) VALUES (?, ?)", (run_id, now_iso)
            )
            run_seq = cursor.lastrowid
            self._conn.executemany(
                """
                INSERT INTO decisions(
                    run_seq, run_id, entity_id, decision_key, decision_json,
                    inputs_hash, spec_version, model_version, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_seq,
                        run_id,
                        entry.entity_id,
                        entry.decision_key,
                        entry.decision_json,
                        entry.inputs_hash,
                        entry.spec_version,
                        entry.model_version,
                        entry.metadata_json,
                    )
                    for entry in self._staged.values()
                ],
            )

        self._active_run_id = None
        self._staged = {}
        return report

    def compare_runs(
        self,
        baseline_run_id: str | None = None,
        current_run_id: str | None = None,
        *,
        max_unexplained_rate: float | None = None,
        min_comparable: int | None = None,
    ) -> DriftReport:
        """Compare two committed runs in SQLite (defaults to latest run vs prior baseline)."""
        runs = self.list_runs()
        if not runs:
            raise ValueError("Ledger contains no committed runs")
        target_run = runs[-1] if current_run_id is None else current_run_id
        run_row = self._conn.execute(
            "SELECT run_seq FROM runs WHERE run_id = ?", (target_run,)
        ).fetchone()
        if run_row is None:
            raise ValueError(f"Run {target_run!r} not found in ledger")
        target_seq = int(run_row["run_seq"])

        prev_run_id, baseline = self._load_baseline_map(
            baseline_run_id=baseline_run_id,
            before_run_seq=target_seq if baseline_run_id is None else None,
        )
        cur_rows = self._conn.execute(
            """
            SELECT run_id, entity_id, decision_key, decision_json, inputs_hash,
                   spec_version, model_version
            FROM decisions
            WHERE run_id = ?
            """,
            (target_run,),
        ).fetchall()
        current_map = {
            (str(r["entity_id"]), str(r["decision_key"])): dict(r) for r in cur_rows
        }
        return self._build_report(
            run_id=target_run,
            previous_run_id=prev_run_id,
            baseline=baseline,
            current_entries=current_map,
            max_unexplained_rate=(
                self.max_unexplained_rate
                if max_unexplained_rate is None
                else float(max_unexplained_rate)
            ),
            min_comparable=(
                self.min_comparable if min_comparable is None else int(min_comparable)
            ),
        )

    def get_latest_decision(self, entity_id: str, decision_key: str) -> dict[str, Any] | None:
        """Return the latest committed decision record for ``(entity_id, decision_key)``."""
        row = self._conn.execute(
            """
            SELECT run_id, entity_id, decision_key, decision_json, inputs_hash,
                   spec_version, model_version, metadata_json
            FROM decisions
            WHERE entity_id = ? AND decision_key = ?
            ORDER BY run_seq DESC
            LIMIT 1
            """,
            (entity_id, decision_key),
        ).fetchone()
        if row is None:
            return None
        return {
            "run_id": str(row["run_id"]),
            "entity_id": str(row["entity_id"]),
            "decision_key": str(row["decision_key"]),
            "decision": json.loads(str(row["decision_json"])),
            "inputs_hash": str(row["inputs_hash"]),
            "spec_version": str(row["spec_version"]),
            "model_version": str(row["model_version"]),
            "metadata": json.loads(str(row["metadata_json"])),
        }

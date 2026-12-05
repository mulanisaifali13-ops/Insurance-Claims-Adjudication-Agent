"""SQLite persistence for claims, results, reviews, the audit log and evaluation
runs (plan: "SQLite first, PostgreSQL later"). Graph checkpoints live in a
separate SQLite file managed by LangGraph's SqliteSaver."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    status TEXT NOT NULL,
    claim_json TEXT NOT NULL,
    result_json TEXT,
    review_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    event TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    label TEXT NOT NULL,
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    records_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claims_status ON claims(status);
CREATE INDEX IF NOT EXISTS idx_audit_claim ON audit_log(claim_id);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ClaimsDB:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    # ------------------------------------------------------------- claims
    def upsert_claim(self, claim_id: str, *, trace_id: str, thread_id: str, status: str,
                     claim: dict, result: dict | None = None, review: dict | None = None) -> None:
        with self.lock:
            existing = self.conn.execute("SELECT created_at FROM claims WHERE claim_id=?", (claim_id,)).fetchone()
            created = existing["created_at"] if existing else now()
            self.conn.execute(
                "INSERT OR REPLACE INTO claims VALUES (?,?,?,?,?,?,?,?,?)",
                (claim_id, trace_id, thread_id, status, json.dumps(claim, default=str),
                 json.dumps(result, default=str) if result is not None else None,
                 json.dumps(review, default=str) if review is not None else None, created, now()),
            )
            self.conn.commit()

    def update_claim(self, claim_id: str, **fields: Any) -> None:
        sets, values = [], []
        for key, value in fields.items():
            if key in {"result", "review", "claim"}:
                key, value = f"{key}_json", json.dumps(value, default=str) if value is not None else None
            sets.append(f"{key}=?")
            values.append(value)
        sets.append("updated_at=?")
        values += [now(), claim_id]
        with self.lock:
            self.conn.execute(f"UPDATE claims SET {', '.join(sets)} WHERE claim_id=?", values)
            self.conn.commit()

    @staticmethod
    def _row(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        out = dict(row)
        for key in ("claim_json", "result_json", "review_json"):
            out[key.removesuffix("_json")] = json.loads(out.pop(key)) if out.get(key) else None
        return out

    def get_claim(self, claim_id: str) -> dict | None:
        with self.lock:
            return self._row(self.conn.execute("SELECT * FROM claims WHERE claim_id=?", (claim_id,)).fetchone())

    def list_claims(self, status: str | None = None, limit: int = 200) -> list[dict]:
        query, args = "SELECT * FROM claims", ()
        if status:
            query, args = query + " WHERE status=?", (status,)
        with self.lock:
            rows = self.conn.execute(query + f" ORDER BY updated_at DESC LIMIT {int(limit)}", args).fetchall()
        return [self._row(r) for r in rows]

    # ------------------------------------------------------------- audit
    def audit(self, claim_id: str, trace_id: str, event: str, payload: dict | None = None) -> None:
        with self.lock:
            self.conn.execute("INSERT INTO audit_log (claim_id, trace_id, event, payload_json, ts) VALUES (?,?,?,?,?)",
                              (claim_id, trace_id, event, json.dumps(payload or {}, default=str), now()))
            self.conn.commit()

    def audit_trail(self, claim_id: str) -> list[dict]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM audit_log WHERE claim_id=? ORDER BY id", (claim_id,)).fetchall()
        return [{**dict(r), "payload": json.loads(r["payload_json"])} for r in rows]

    # ------------------------------------------------------------- eval runs
    def save_eval_run(self, run_id: str, label: str, config: dict, summary: dict, records: list[dict]) -> None:
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO eval_runs VALUES (?,?,?,?,?,?)",
                              (run_id, now(), label, json.dumps(config), json.dumps(summary, default=str),
                               json.dumps(records, default=str)))
            self.conn.commit()

    def list_eval_runs(self) -> list[dict]:
        with self.lock:
            rows = self.conn.execute("SELECT run_id, created_at, label, config_json, summary_json FROM eval_runs "
                                     "ORDER BY created_at DESC").fetchall()
        return [{"run_id": r["run_id"], "created_at": r["created_at"], "label": r["label"],
                 "config": json.loads(r["config_json"]), "summary": json.loads(r["summary_json"])} for r in rows]

    def get_eval_run(self, run_id: str) -> dict | None:
        with self.lock:
            r = self.conn.execute("SELECT * FROM eval_runs WHERE run_id=?", (run_id,)).fetchone()
        if r is None:
            return None
        return {"run_id": r["run_id"], "created_at": r["created_at"], "label": r["label"],
                "config": json.loads(r["config_json"]), "summary": json.loads(r["summary_json"]),
                "records": json.loads(r["records_json"])}

    def close(self) -> None:
        self.conn.close()

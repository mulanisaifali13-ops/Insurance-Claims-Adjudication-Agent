"""Application-side usage ledger (plan section 11): works without any vendor.
Costs are ESTIMATES from the versioned pricing table in app/llm/model_registry.py."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = {
    "request_id": "TEXT PRIMARY KEY",
    "trace_id": "TEXT NOT NULL",
    "claim_id": "TEXT NOT NULL",
    "model": "TEXT NOT NULL",
    "prompt_tokens": "INTEGER NOT NULL DEFAULT 0",
    "completion_tokens": "INTEGER NOT NULL DEFAULT 0",
    "estimated_cost": "REAL NOT NULL DEFAULT 0",
    "retrieval_calls": "INTEGER NOT NULL DEFAULT 0",
    "retries": "INTEGER NOT NULL DEFAULT 0",
    "tavily_calls": "INTEGER NOT NULL DEFAULT 0",
    "llm_calls": "INTEGER NOT NULL DEFAULT 0",
    "latency_ms": "INTEGER NOT NULL DEFAULT 0",
    "outcome": "TEXT NOT NULL",
    "reviewer_disposition": "TEXT NOT NULL DEFAULT ''",
    "workflow_version": "TEXT NOT NULL",
    "pricing_version": "TEXT NOT NULL DEFAULT ''",
    "timestamp": "TEXT NOT NULL",
}


class UsageLedger:
    def __init__(self, db_path: str | Path | None = None):
        if db_path is None:
            from app.config import get_settings

            db_path = get_settings().data_dir / "usage.sqlite"
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
        columns = ", ".join(f"{name} {kind}" for name, kind in COLUMNS.items())
        self.connection.execute(f"CREATE TABLE IF NOT EXISTS usage_ledger ({columns})")
        existing = {row[1] for row in self.connection.execute("PRAGMA table_info(usage_ledger)")}
        for name, kind in COLUMNS.items():  # forward migration for older ledgers
            if name not in existing:
                default = kind.replace("PRIMARY KEY", "").replace("NOT NULL", "")
                self.connection.execute(f"ALTER TABLE usage_ledger ADD COLUMN {name} {default}")
        self.connection.commit()

    def record(
        self,
        *,
        request_id: str,
        trace_id: str,
        claim_id: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        estimated_cost: float = 0.0,
        retrieval_calls: int = 0,
        retries: int = 0,
        tavily_calls: int = 0,
        llm_calls: int = 0,
        latency_ms: int = 0,
        outcome: str,
        workflow_version: str,
        reviewer_disposition: str = "",
    ) -> None:
        from app.llm.model_registry import PRICING_VERSION

        values = {
            "request_id": request_id, "trace_id": trace_id, "claim_id": claim_id, "model": model,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "estimated_cost": estimated_cost, "retrieval_calls": retrieval_calls, "retries": retries,
            "tavily_calls": tavily_calls, "llm_calls": llm_calls, "latency_ms": latency_ms, "outcome": outcome,
            "reviewer_disposition": reviewer_disposition, "workflow_version": workflow_version,
            "pricing_version": PRICING_VERSION, "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        names = ", ".join(values)
        marks = ", ".join("?" for _ in values)
        self.connection.execute(f"INSERT OR REPLACE INTO usage_ledger ({names}) VALUES ({marks})", tuple(values.values()))
        self.connection.commit()

    def recent(self, limit: int = 100) -> list[dict]:
        cursor = self.connection.execute(f"SELECT * FROM usage_ledger ORDER BY timestamp DESC LIMIT {int(limit)}")
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]

    def summary(self) -> dict:
        row = self.connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(prompt_tokens+completion_tokens),0), COALESCE(SUM(estimated_cost),0), "
            "COALESCE(AVG(latency_ms),0), COALESCE(SUM(tavily_calls),0), COALESCE(AVG(retries),0) FROM usage_ledger"
        ).fetchone()
        outcomes = dict(self.connection.execute("SELECT outcome, COUNT(*) FROM usage_ledger GROUP BY outcome").fetchall())
        return {"runs": row[0], "total_tokens": row[1], "estimated_cost": round(row[2], 4),
                "avg_latency_ms": round(row[3]), "tavily_calls": row[4], "avg_retries": round(row[5], 2),
                "outcomes": outcomes}

    def close(self) -> None:
        self.connection.close()

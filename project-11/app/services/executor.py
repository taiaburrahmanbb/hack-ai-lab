"""Sandboxed SQL executor with safety checks."""

from __future__ import annotations

import re
import time
from datetime import datetime
from typing import Any

from app.config import settings

FORBIDDEN_KEYWORDS = [
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
    "TRUNCATE", "GRANT", "REVOKE", "EXEC", "EXECUTE", "ATTACH",
]

# Audit log: list of (timestamp, hypothesis_id, query, success)
_audit_log: list[dict] = []


def get_audit_log() -> list[dict]:
    return list(_audit_log)


def clear_audit_log() -> None:
    _audit_log.clear()


class SQLExecutor:
    """Read-only SQL executor with safety guards."""

    def __init__(self, connection=None):
        """Accept an existing connection or fall back to the demo DB."""
        if connection is not None:
            self._conn = connection
            self._is_demo = False
        else:
            from app.services.demo_db import get_demo_connection
            self._conn = get_demo_connection()
            self._is_demo = True

    def execute_readonly(self, query: str, hypothesis_id: str = "") -> dict[str, Any]:
        """Execute a read-only SQL query with safety checks."""
        query_upper = query.upper().strip()

        # Block forbidden statements
        for keyword in FORBIDDEN_KEYWORDS:
            if re.search(rf"\b{keyword}\b", query_upper):
                entry = {
                    "error": f"Forbidden keyword: {keyword}",
                    "columns": [], "rows": [], "row_count": 0,
                }
                _audit_log.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "hypothesis_id": hypothesis_id,
                    "query": query, "success": False,
                    "error": entry["error"],
                })
                return entry

        # Auto-add LIMIT
        if "LIMIT" not in query_upper:
            query = f"{query.rstrip(';')} LIMIT {settings.ROW_LIMIT}"

        start = time.time()
        try:
            cur = self._conn.execute(query)
            if cur.description:
                columns = [d[0] for d in cur.description]
                rows = [dict(zip(columns, row)) for row in cur.fetchall()]
            else:
                columns, rows = [], []

            elapsed = round(time.time() - start, 4)
            _audit_log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "hypothesis_id": hypothesis_id,
                "query": query, "success": True,
                "row_count": len(rows),
                "elapsed": elapsed,
            })
            return {
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "execution_time_seconds": elapsed,
            }

        except Exception as exc:
            elapsed = round(time.time() - start, 4)
            _audit_log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "hypothesis_id": hypothesis_id,
                "query": query, "success": False,
                "error": str(exc),
            })
            return {
                "error": str(exc),
                "columns": [], "rows": [], "row_count": 0,
                "execution_time_seconds": elapsed,
            }

    def get_schema(self, table_name: str) -> dict[str, Any]:
        """Return column metadata for a table."""
        if self._is_demo:
            from app.services.demo_db import get_demo_schema
            return {"table": table_name, "columns": get_demo_schema(table_name)}

        result = self.execute_readonly(
            f"SELECT column_name, data_type, is_nullable "
            f"FROM information_schema.columns "
            f"WHERE table_name = '{table_name}' "
            f"ORDER BY ordinal_position"
        )
        return {"table": table_name, "columns": result.get("rows", [])}

    def list_tables(self) -> list[str]:
        if self._is_demo:
            from app.services.demo_db import get_demo_tables
            return get_demo_tables()
        result = self.execute_readonly(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' ORDER BY table_name"
        )
        return [r["table_name"] for r in result.get("rows", [])]

"""Exclusive per-session JSONL audit. Hash chain detects edits, not malicious re-signing."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
from quant_ai.features.domain import canonical, digest

class AuditLog:
    def __init__(self, path, session_id):
        self.path = Path(path)
        self.session_id = session_id
        self.sequence = 0
        self.head = "0" * 64
        # Exclusive creation: never overwrite an earlier session.
        with self.path.open("x", encoding="utf-8"):
            pass

    @classmethod
    def reopen_pending(cls, path, session_id, plan):
        """Restore only a clean approval boundary; never replay partial effects."""
        rows = verify_audit(path)
        if (len(rows) != 1 or rows[0]["kind"] != "plan_locked"
                or rows[0]["session_id"] != session_id or rows[0]["payload"] != plan):
            raise ValueError("Audit is not at the clean pending approval boundary")
        obj = cls.__new__(cls)
        obj.path, obj.session_id = Path(path), session_id
        obj.sequence, obj.head = 1, rows[0]["hash"]
        return obj

    def emit(self, kind, payload):
        row = {"session_id": self.session_id, "seq": self.sequence,
               "time": datetime.now(timezone.utc).isoformat(), "kind": kind,
               "payload": payload, "previous": self.head}
        row["hash"] = digest(row)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(canonical(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.sequence += 1
        self.head = row["hash"]
        return self.head

def verify_audit(path, expected_head=None):
    previous = "0" * 64
    rows = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        if (row["seq"] != i or row["previous"] != previous
                or row["hash"] != digest({k:v for k,v in row.items() if k != "hash"})
                or (rows and row["session_id"] != rows[0]["session_id"])):
            raise ValueError("Audit chain integrity check failed")
        previous = row["hash"]
        rows.append(row)
    if not rows or (expected_head is not None and previous != expected_head):
        raise ValueError("Audit head mismatch")
    return rows

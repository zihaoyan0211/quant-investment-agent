"""Local immutable event trail; independent from market-data PostgreSQL."""
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime,timezone
from quant_ai.features.domain import canonical

class ResearchTracker:
    def __init__(self,path,configuration):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(path)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS research_experiments (
          experiment_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, configuration TEXT NOT NULL,
          status TEXT NOT NULL, report_id TEXT
        );
        CREATE TABLE IF NOT EXISTS research_events (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          experiment_id TEXT NOT NULL REFERENCES research_experiments(experiment_id),
          kind TEXT NOT NULL, outer_fold INTEGER, payload TEXT NOT NULL
        );
        """)
        self.id=uuid.uuid4().hex
        with self.db:
            self.db.execute("INSERT INTO research_experiments VALUES (?, ?, ?, ?, NULL)",
                (self.id,datetime.now(timezone.utc).isoformat(),canonical(configuration),"running"))
    def event(self,kind,fold,payload):
        with self.db:
            self.db.execute("INSERT INTO research_events(experiment_id,kind,outer_fold,payload) VALUES(?,?,?,?)",
                            (self.id,kind,fold,canonical(payload)))
    def finish(self,status,report_id=None):
        if status not in ("completed","failed"): raise ValueError("Invalid experiment status")
        with self.db:
            self.db.execute("UPDATE research_experiments SET status=?,report_id=? WHERE experiment_id=? AND status='running'",
                            (status,report_id,self.id))
    def close(self): self.db.close()

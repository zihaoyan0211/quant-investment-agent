"""Append-only SQLite corpus; all query reads are scoped by availability and snapshot watermark."""
from pathlib import Path
from contextlib import closing
import sqlite3,json
from quant_ai.features.domain import canonical,digest
from .domain import parse_observation,timestamp,symbol

class FinancialStore:
    def __init__(self,root,*,create=False):
        self.path=Path(root).resolve()/"financial.sqlite"
        if self.path.is_symlink():raise ValueError("Financial corpus symlink not allowed")
        if create:
            self.path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            with closing(sqlite3.connect(self.path)) as db,db:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript("""CREATE TABLE IF NOT EXISTS observations(
                   seq INTEGER PRIMARY KEY, evidence_id TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
                   symbol TEXT NOT NULL, source TEXT NOT NULL, external_id TEXT NOT NULL,
                   observed_at TEXT NOT NULL, available_at TEXT NOT NULL, synthetic INTEGER NOT NULL,
                   payload TEXT NOT NULL, UNIQUE(kind,symbol,source,external_id,observed_at));
                   CREATE INDEX IF NOT EXISTS observations_pit ON observations(kind,symbol,synthetic,available_at,seq);""")
        if not self.path.is_file() or self.path.is_symlink():raise FileNotFoundError("Financial corpus not initialized")
    def connect(self,write=False):
        uri=self.path.as_uri()+("?mode=rw" if write else "?mode=ro")
        db=sqlite3.connect(uri,uri=True,timeout=10);db.row_factory=sqlite3.Row
        return db
    def ingest(self,records):
        rows=[parse_observation(r) if isinstance(r,dict) else parse_observation(r.payload()) for r in records]
        if len(rows)>20000:raise ValueError("Batch too large (max 20000)")
        count=0
        with closing(self.connect(True)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            for r in rows:
                data=r.payload()
                existing=db.execute("SELECT evidence_id FROM observations WHERE kind=? AND symbol=? AND source=? AND external_id=? AND observed_at=?",
                           (r.kind,r.symbol,r.source,r.external_id,r.observed_at.isoformat())).fetchone()
                if existing:
                    if existing["evidence_id"]!=r.evidence_id:raise ValueError("Conflicting observation at same source timestamp")
                    continue
                db.execute("INSERT INTO observations(evidence_id,kind,symbol,source,external_id,observed_at,available_at,synthetic,payload) VALUES(?,?,?,?,?,?,?,?,?)",
                           (r.evidence_id,r.kind,r.symbol,r.source,r.external_id,r.observed_at.isoformat(),r.available_at.isoformat(),int(r.synthetic),canonical(data)))
                count+=1
        return count
    def watermark(self):
        with closing(self.connect()) as db:return db.execute("SELECT COALESCE(MAX(seq),0) FROM observations").fetchone()[0]
    def eligible(self,kind,sym,as_of,*,synthetic,watermark=None):
        if kind not in ("news","fact"):raise ValueError("Invalid kind")
        mark=self.watermark() if watermark is None else watermark
        if type(mark) is not int or mark<0:raise ValueError("Invalid corpus watermark")
        cutoff=timestamp(as_of)
        # Newest eligible version per source record, after PIT filter (not before).
        with closing(self.connect()) as db:
            rows=db.execute("""SELECT payload,evidence_id,available_at FROM (
                   SELECT *,ROW_NUMBER() OVER(PARTITION BY source,external_id ORDER BY observed_at DESC,seq DESC) AS rn
                   FROM observations WHERE kind=? AND symbol=? AND synthetic=? AND available_at<=? AND seq<=?)
                   WHERE rn=1 ORDER BY available_at,evidence_id LIMIT ?""",
                    (kind,symbol(sym),int(synthetic),cutoff.isoformat(),mark,2001 if kind=="news" else 20001)).fetchall()
        if len(rows)>(2000 if kind=="news" else 20000):raise ValueError("Corpus query exceeds bound; partition corpus")
        result=[]
        for row in rows:
            r=parse_observation(json.loads(row["payload"]))
            if r.evidence_id!=row["evidence_id"] or r.available_at.isoformat()!=row["available_at"] or r.available_at>cutoff or r.kind!=kind or r.symbol!=sym or r.synthetic!=synthetic:
                raise ValueError("Observation integrity mismatch")
            result.append(r)
        return result

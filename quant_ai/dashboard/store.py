"""Server-owned SQLite user/session metadata. Approval transitions are atomic."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import sqlite3
import uuid
from quant_ai.features.domain import canonical

ROLES = ("researcher","approver","admin")

def now():
    return datetime.now(timezone.utc).isoformat()

class Conflict(ValueError): pass
class Missing(KeyError): pass
class Forbidden(PermissionError): pass

class Store:
    def __init__(self, root):
        self.root=Path(root).resolve()
        self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.path=self.root/"platform.sqlite"
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
            CREATE TABLE IF NOT EXISTS users(
              id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE,
              password_hash TEXT NOT NULL, role TEXT NOT NULL,
              active INTEGER NOT NULL DEFAULT 1, token_version INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS sessions(
              id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES users(id),
              source TEXT NOT NULL, mode TEXT NOT NULL, config TEXT NOT NULL,
              status TEXT NOT NULL, plan TEXT, approver_id TEXT REFERENCES users(id),
              decision TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
              error_code TEXT);
            CREATE TABLE IF NOT EXISTS session_events(
              seq INTEGER PRIMARY KEY AUTOINCREMENT,
              session_id TEXT NOT NULL REFERENCES sessions(id),
              actor_id TEXT NOT NULL REFERENCES users(id),
              kind TEXT NOT NULL, at TEXT NOT NULL, detail TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS sessions_owner ON sessions(owner_id,created_at);
            CREATE INDEX IF NOT EXISTS events_session ON session_events(session_id,seq);
            """)
    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=10)
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db: yield db
        finally: db.close()
    @staticmethod
    def dict(row):
        return dict(row) if row is not None else None
    def user(self, username):
        with self.connect() as db:
            return self.dict(db.execute("SELECT * FROM users WHERE username=?",(username,)).fetchone())
    def user_id(self, uid):
        with self.connect() as db:
            return self.dict(db.execute("SELECT * FROM users WHERE id=?",(uid,)).fetchone())
    def add_user(self, username, password_hash, role):
        if role not in ROLES: raise ValueError("Unknown role")
        uid=uuid.uuid4().hex
        try:
            with self.connect() as db:
                db.execute("INSERT INTO users(id,username,password_hash,role) VALUES (?,?,?,?)",
                           (uid,username,password_hash,role))
        except sqlite3.IntegrityError as exc:
            raise Conflict("Username already exists") from exc
        return uid
    def disable_user(self, username):
        with self.connect() as db:
            if db.execute("UPDATE users SET active=0,token_version=token_version+1 WHERE username=?",(username,)).rowcount!=1:
                raise Missing("User not found")
    @staticmethod
    def event(db,sid,actor,kind,detail):
        db.execute("INSERT INTO session_events(session_id,actor_id,kind,at,detail) VALUES (?,?,?,?,?)",
                   (sid,actor,kind,now(),canonical(detail)))
    def create_in_tx(self, db, owner, source, mode, config):
        sid=uuid.uuid4().hex; stamp=now()
        db.execute("INSERT INTO sessions(id,owner_id,source,mode,config,status,created_at,updated_at) VALUES (?,?,?,?,?,'running',?,?)",
                   (sid,owner,canonical(source),mode,canonical(config),stamp,stamp))
        self.event(db,sid,owner,"created",{"mode":mode,"source_id":source["id"]})
        return sid
    def create(self, owner, source, mode, config):
        with self.connect() as db:
            return self.create_in_tx(db,owner,source,mode,config)
    def get(self,sid):
        with self.connect() as db:
            row=self.dict(db.execute("SELECT * FROM sessions WHERE id=?",(sid,)).fetchone())
        if row is None: raise Missing("Session not found")
        for key in ("source","config","plan"):
            row[key]=json.loads(row[key]) if row[key] is not None else None
        return row
    def allowed(self,sid,user):
        row=self.get(sid)
        if user["role"] not in ("admin","approver") and row["owner_id"]!=user["id"]:
            raise Missing("Session not found")
        return row
    def list(self,user):
        with self.connect() as db:
            if user["role"] in ("admin","approver"):
                rs=db.execute("SELECT id FROM sessions ORDER BY created_at DESC LIMIT 100").fetchall()
            else:
                rs=db.execute("SELECT id FROM sessions WHERE owner_id=? ORDER BY created_at DESC LIMIT 100",(user["id"],)).fetchall()
        return [self.get(r["id"]) for r in rs]
    def finish(self,sid,actor,status,plan=None,error=None):
        if status not in ("pending","completed","denied","failed"): raise ValueError("Invalid status")
        with self.connect() as db:
            changed=db.execute("UPDATE sessions SET status=?,plan=COALESCE(?,plan),error_code=?,updated_at=? WHERE id=? AND status='running'",
                               (status,canonical(plan) if plan is not None else None,error,now(),sid)).rowcount
            if changed!=1: raise Conflict("Session state changed")
            self.event(db,sid,actor,status,{"error_code":error} if error else {})
    def claim_approval_in_tx(self,db,sid,user,plan_id,decision):
        if user["role"] not in ("approver","admin"): raise Forbidden("Approval role required")
        if decision not in ("approve","deny"): raise ValueError("Invalid decision")
        row=db.execute("SELECT * FROM sessions WHERE id=?",(sid,)).fetchone()
        if row is None: raise Missing("Session not found")
        if row["owner_id"]==user["id"]: raise Forbidden("Cannot approve own research")
        plan=json.loads(row["plan"]) if row["plan"] else {}
        if row["status"]!="pending" or row["mode"]!="compute" or plan.get("plan_id")!=plan_id:
            raise Conflict("Not pending or plan ID mismatch")
        changed=db.execute("UPDATE sessions SET status='running',approver_id=?,decision=?,updated_at=? WHERE id=? AND status='pending'",
                           (user["id"],decision,now(),sid)).rowcount
        if changed!=1: raise Conflict("Approval already consumed")
        self.event(db,sid,user["id"],"approval_claimed",{"decision":decision,"plan_id":plan_id})
    def claim_approval(self,sid,user,plan_id,decision):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self.claim_approval_in_tx(db,sid,user,plan_id,decision)
    def events(self,sid):
        with self.connect() as db:
            rs=db.execute("SELECT seq,actor_id,kind,at,detail FROM session_events WHERE session_id=? ORDER BY seq",(sid,)).fetchall()
        return [dict(r,detail=json.loads(r["detail"])) for r in rs]

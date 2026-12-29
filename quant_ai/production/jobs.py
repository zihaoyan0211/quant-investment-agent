"""Durable jobs: SQLite authoritative, Redis is an advisory wake channel."""
from dataclasses import asdict
import json
import re
import time
import uuid
from quant_ai.features.domain import canonical,digest
from quant_ai.dashboard.store import Store,Conflict,Forbidden,Missing,now
from quant_ai.dashboard.service import ResearchService

STATES=("queued","running","succeeded","failed","uncertain")
MAX_ATTEMPTS=3

class Jobs(Store):
    def __init__(self,root):
        super().__init__(root)
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS research_jobs(
              id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
              actor_id TEXT NOT NULL REFERENCES users(id), kind TEXT NOT NULL,
              idem_key TEXT NOT NULL, request_hash TEXT NOT NULL, payload TEXT NOT NULL,
              status TEXT NOT NULL, phase TEXT NOT NULL, attempts INTEGER NOT NULL,
              available_at REAL NOT NULL, lease_until REAL, lease_token TEXT, worker TEXT,
              created_at REAL NOT NULL, updated_at REAL NOT NULL, error_code TEXT,
              UNIQUE(actor_id,idem_key), UNIQUE(session_id,kind));
            CREATE INDEX IF NOT EXISTS jobs_ready ON research_jobs(status,available_at);
            CREATE TABLE IF NOT EXISTS worker_heartbeats(
              worker TEXT PRIMARY KEY, seen_at REAL NOT NULL);
            """)
    @staticmethod
    def validate_key(key):
        if not isinstance(key,str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{8,128}",key):
            raise ValueError("Idempotency-Key must be 8..128 safe characters")
    def existing(self,db,actor,key,request_hash):
        r=db.execute("SELECT * FROM research_jobs WHERE actor_id=? AND idem_key=?",(actor,key)).fetchone()
        if r and r["request_hash"]!=request_hash: raise Conflict("Idempotency key reused for different request")
        return dict(r) if r else None
    def insert(self,db,sid,actor,kind,key,h,payload):
        jid=uuid.uuid4().hex; t=time.time()
        db.execute("""INSERT INTO research_jobs(id,session_id,actor_id,kind,idem_key,request_hash,payload,
          status,phase,attempts,available_at,created_at,updated_at)
          VALUES(?,?,?,?,?,?,?,'queued','preflight',0,?,?,?)""",
          (jid,sid,actor,kind,key,h,canonical(payload),t,t,t))
        self.event(db,sid,actor,"job_queued",{"job_id":jid,"kind":kind})
        return dict(db.execute("SELECT * FROM research_jobs WHERE id=?",(jid,)).fetchone())
    def submit_create(self,user,source,mode,cfg,question,key,request):
        self.validate_key(key); h=digest(request)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old=self.existing(db,user["id"],key,h)
            if old:return old
            sid=self.create_in_tx(db,user["id"],asdict(source),mode,cfg)
            return self.insert(db,sid,user["id"],"create",key,h,{"question":question})
    def submit_approval(self,user,sid,plan_id,decision,key):
        self.validate_key(key)
        h=digest({"kind":"approval","session_id":sid,"plan_id":plan_id,"decision":decision})
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old=self.existing(db,user["id"],key,h)
            if old:return old
            prior=db.execute("SELECT status FROM research_jobs WHERE session_id=? AND kind='create'",(sid,)).fetchone()
            if prior and prior["status"]!="succeeded":raise Conflict("Wait for create job to finalize")
            self.claim_approval_in_tx(db,sid,user,plan_id,decision)
            return self.insert(db,sid,user["id"],"approval",key,h,{"plan_id":plan_id,"decision":decision})
    def job(self,jid):
        with self.connect() as db:r=db.execute("SELECT * FROM research_jobs WHERE id=?",(jid,)).fetchone()
        if not r:raise Missing("Job not found")
        return dict(r)
    def session_jobs(self,sid):
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM research_jobs WHERE session_id=? ORDER BY created_at",(sid,))]
    @staticmethod
    def public(row):
        return {k:row[k] for k in ("id","session_id","kind","status","phase","attempts","created_at","updated_at","error_code")}
    def beat(self,worker,stamp=None):
        stamp=time.time() if stamp is None else stamp
        with self.connect() as db:
            db.execute("INSERT INTO worker_heartbeats VALUES (?,?) ON CONFLICT(worker) DO UPDATE SET seen_at=excluded.seen_at",(worker,stamp))
            db.execute("DELETE FROM worker_heartbeats WHERE seen_at<?",(stamp-86400,))
    def claim(self,worker,lease=30,stamp=None):
        t=time.time() if stamp is None else stamp
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            r=db.execute("SELECT * FROM research_jobs WHERE status='queued' AND available_at<=? ORDER BY available_at,created_at LIMIT 1",(t,)).fetchone()
            if not r:return None
            token=uuid.uuid4().hex
            db.execute("UPDATE research_jobs SET status='running',attempts=attempts+1,lease_until=?,lease_token=?,worker=?,updated_at=? WHERE id=?",
                       (t+lease,token,worker,t,r["id"]))
            self.event(db,r["session_id"],r["actor_id"],"job_claimed",{"job_id":r["id"],"attempt":r["attempts"]+1})
            return dict(db.execute("SELECT * FROM research_jobs WHERE id=?",(r["id"],)).fetchone())
    def renew(self,jid,token,lease=30,stamp=None):
        t=time.time() if stamp is None else stamp
        with self.connect() as db:
            return db.execute("UPDATE research_jobs SET lease_until=?,updated_at=? WHERE id=? AND lease_token=? AND status='running' AND lease_until>?",
                              (t+lease,t,jid,token,t)).rowcount==1
    def fence(self,jid,token,stamp=None):
        """No automatic replay beyond this durable side-effect boundary."""
        t=time.time() if stamp is None else stamp
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            r=db.execute("SELECT * FROM research_jobs WHERE id=? AND lease_token=? AND status='running' AND phase='preflight' AND lease_until>?",
                         (jid,token,t)).fetchone()
            if not r:return False
            # Authorization is checked again in the same transaction as the fence.
            u=db.execute("SELECT * FROM users WHERE id=?",(r["actor_id"],)).fetchone()
            s=db.execute("SELECT * FROM sessions WHERE id=?",(r["session_id"],)).fetchone()
            authorized=u and u["active"] and s and s["status"]=="running" and (
                (r["kind"]=="create" and u["role"] in ("researcher","admin") and s["owner_id"]==u["id"]) or
                (r["kind"]=="approval" and u["role"] in ("approver","admin") and s["approver_id"]==u["id"] and s["owner_id"]!=u["id"]))
            if not authorized: raise Forbidden("Actor or session is no longer authorized")
            db.execute("UPDATE research_jobs SET phase='effects',updated_at=? WHERE id=?",(t,jid))
            self.event(db,r["session_id"],r["actor_id"],"job_effects_fenced",{"job_id":jid})
            return True
    def _terminal(self,db,r,status,error,t):
        db.execute("UPDATE research_jobs SET status=?,error_code=?,lease_token=NULL,lease_until=NULL,updated_at=? WHERE id=?",
                   (status,error,t,r["id"]))
        if status in ("failed","uncertain"):
            changed=db.execute("UPDATE sessions SET status='failed',error_code=?,updated_at=? WHERE id=? AND status='running'",
                               (error or "JobFailed",now(),r["session_id"])).rowcount
            if changed:self.event(db,r["session_id"],r["actor_id"],"failed",{"error_code":error})
        self.event(db,r["session_id"],r["actor_id"],"job_"+status,{"job_id":r["id"],"error_code":error})
    def _retry(self,db,r,error,t,base):
        if r["attempts"]>=MAX_ATTEMPTS:
            self._terminal(db,r,"failed",error,t);return
        delay=base*2**(r["attempts"]-1)
        db.execute("UPDATE research_jobs SET status='queued',phase='preflight',lease_token=NULL,lease_until=NULL,available_at=?,updated_at=?,error_code=? WHERE id=?",
                   (t+delay,t,error,r["id"]))
        self.event(db,r["session_id"],r["actor_id"],"job_retry_scheduled",{"job_id":r["id"],"seconds":delay,"error_code":error})
    def fail(self,jid,token,error,retry=False,base=2,stamp=None):
        t=time.time() if stamp is None else stamp
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            r=db.execute("SELECT * FROM research_jobs WHERE id=? AND lease_token=? AND status='running'",(jid,token)).fetchone()
            if not r:return
            s=db.execute("SELECT status,error_code FROM sessions WHERE id=?",(r["session_id"],)).fetchone()
            if s["status"] in ("completed","pending","denied"):
                self._terminal(db,r,"succeeded",None,t)
            elif s["status"]=="failed":
                self._terminal(db,r,"failed",s["error_code"] or error,t)
            elif r["phase"]=="effects":
                self._terminal(db,r,"uncertain",error,t)
            elif retry:self._retry(db,r,error,t,base)
            else:self._terminal(db,r,"failed",error,t)
    def complete(self,jid,token):
        self.fail(jid,token,"UnexpectedSessionState")
    def reconcile(self,stamp=None,base=2):
        t=time.time() if stamp is None else stamp
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows=db.execute("SELECT j.*,s.status AS session_status,s.error_code AS session_error FROM research_jobs j JOIN sessions s ON j.session_id=s.id WHERE j.status='running' AND j.lease_until<=?",(t,)).fetchall()
            for r in rows:
                if r["session_status"] in ("completed","pending","denied"):
                    self._terminal(db,r,"succeeded",None,t)
                elif r["session_status"]=="failed":self._terminal(db,r,"failed",r["session_error"],t)
                elif r["phase"]=="preflight":self._retry(db,r,"LeaseExpired",t,base)
                else:self._terminal(db,r,"uncertain","EffectsInterrupted",t)
            return len(rows)
    def stats(self,stamp=None):
        t=time.time() if stamp is None else stamp
        with self.connect() as db:
            counts={r["status"]:r["n"] for r in db.execute("SELECT status,COUNT(*) AS n FROM research_jobs GROUP BY status")}
            attempts=db.execute("SELECT COALESCE(SUM(CASE WHEN attempts>1 THEN attempts-1 ELSE 0 END),0) FROM research_jobs").fetchone()[0]
            last=db.execute("SELECT MAX(seen_at) FROM worker_heartbeats").fetchone()[0]
            live=db.execute("SELECT COUNT(*) FROM worker_heartbeats WHERE seen_at>=?",(t-30,)).fetchone()[0]
        return {"jobs":{s:counts.get(s,0) for s in STATES},"retries":attempts,
                "worker_age_seconds":max(0,t-last) if last is not None else -1,"live_workers":live}

class AsyncResearch(ResearchService):
    """M09 public service interface with asynchronous submission instead of execution."""
    def __init__(self,store,catalog,wake):
        super().__init__(store,catalog);self.wake=wake
    def submit_create(self,user,source_id,mode,question,config,key):
        source,cfg=self.validate_create(user,source_id,mode,config)
        row=self.store.submit_create(user,source,mode,cfg,question,key,
              {"kind":"create","source_id":source_id,"mode":mode,"question":question,"config":config})
        self.wake.notify()
        return self.store.get(row["session_id"]),self.store.public(row)
    def submit_approval(self,user,sid,plan_id,decision,key):
        row=self.store.submit_approval(user,sid,plan_id,decision,key)
        self.wake.notify()
        return self.store.get(sid),self.store.public(row)

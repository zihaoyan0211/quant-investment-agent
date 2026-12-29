"""CPU worker; persistent leases, heartbeats, explicit non-replay effect fence."""
import json
import os
import signal
import threading
import time
import uuid
from sqlalchemy.exc import OperationalError as SAOperationalError
from psycopg import OperationalError as PGOperationalError
from quant_ai.dashboard.catalog import Source
from quant_ai.dashboard.store import Forbidden
from quant_ai.dashboard.service import ResearchService
from .jobs import Jobs
from .queue import WakeQueue
from .settings import configure_env

class Worker:
    def __init__(self,store,wake,*,worker_id=None,lease=30,heartbeat=5,base=2):
        if not 0<heartbeat<lease/2:raise ValueError("Heartbeat must be less than half lease")
        self.store,self.wake=store,wake;self.worker_id=worker_id or uuid.uuid4().hex
        self.lease,self.heartbeat,self.base=lease,heartbeat,base
        self.service=ResearchService(store,{})
        self.stop=threading.Event()
    def run_once(self):
        self.store.beat(self.worker_id)
        self.store.reconcile(base=self.base)
        j=self.store.claim(self.worker_id,self.lease)
        if not j:return False
        done=threading.Event();lost=threading.Event()
        def pulse():
            while not done.wait(self.heartbeat):
                try:
                    self.store.beat(self.worker_id)
                    if not self.store.renew(j["id"],j["lease_token"],self.lease):lost.set();return
                except Exception:lost.set();return
        thread=threading.Thread(target=pulse,daemon=True);thread.start()
        fenced=False
        try:
            row=self.store.get(j["session_id"])
            actor=self.store.user_id(j["actor_id"])
            if not actor or not actor["active"]:raise Forbidden("Actor disabled")
            # Read-only source load may be retried; no checkpoint/registry mutation yet.
            run=Source(**row["source"]).load_run()
            if lost.is_set() or not self.store.fence(j["id"],j["lease_token"]):return True
            fenced=True
            payload=json.loads(j["payload"])
            if j["kind"]=="create":
                self.service.execute_create(actor,row["id"],payload["question"],run=run)
            elif j["kind"]=="approval":
                self.service.execute_approval(actor,row["id"],payload["plan_id"],payload["decision"],run=run)
            else:raise ValueError("Unknown job kind")
            self.store.complete(j["id"],j["lease_token"])
        except Exception as exc:
            retry=not fenced and isinstance(exc,(SAOperationalError,PGOperationalError,ConnectionError,TimeoutError))
            self.store.fail(j["id"],j["lease_token"],type(exc).__name__,retry=retry,base=self.base)
        finally:
            done.set();thread.join()
        return True
    def run(self):
        while not self.stop.is_set():
            if not self.run_once():self.wake.wait(1)
    def shutdown(self,*_):self.stop.set()

def main():
    configure_env()
    s=Jobs(os.environ.get("QUANT_DASHBOARD_ROOT","artifacts/m10"))
    q=WakeQueue(os.environ["QUANT_QUEUE_URL"],os.environ.get("QUANT_QUEUE_NAMESPACE","quant:research:m10"))
    w=Worker(s,q)
    signal.signal(signal.SIGTERM,w.shutdown);signal.signal(signal.SIGINT,w.shutdown)
    w.run()
if __name__=="__main__":main()

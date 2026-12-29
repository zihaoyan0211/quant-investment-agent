"""Production API factory: asynchronous M09 service and bounded-label telemetry."""
import os
import time
from fastapi import Response
from fastapi.responses import JSONResponse
from prometheus_client import CollectorRegistry,Counter,Histogram,generate_latest,CONTENT_TYPE_LATEST
from prometheus_client.core import GaugeMetricFamily
from quant_ai.dashboard.api import create_app as dashboard_app
from .jobs import Jobs,AsyncResearch
from .queue import WakeQueue
from .settings import configure_env,secret

class JobCollector:
    def __init__(self,store):self.store=store
    def collect(self):
        s=self.store.stats()
        jobs=GaugeMetricFamily("quant_jobs","Current durable jobs",labels=["status"])
        for status,n in s["jobs"].items():jobs.add_metric([status],n)
        yield jobs
        yield GaugeMetricFamily("quant_job_retries_recorded","Additional attempts recorded",value=s["retries"])
        yield GaugeMetricFamily("quant_worker_heartbeat_age_seconds","Newest heartbeat age; -1 means no heartbeat",value=s["worker_age_seconds"])
        yield GaugeMetricFamily("quant_workers_live","Workers seen in the last 30 seconds",value=s["live_workers"])

def create_app(*,root=None,key=None,catalog=None,wake=None):
    configure_env()
    store=Jobs(root or os.environ.get("QUANT_DASHBOARD_ROOT","artifacts/m10"))
    wake=wake if wake is not None else WakeQueue(os.environ["QUANT_QUEUE_URL"],os.environ.get("QUANT_QUEUE_NAMESPACE","quant:research:m10"))
    app=dashboard_app(root=store.root,secret=key if key is not None else secret("QUANT_JWT_SECRET"),
                      catalog=catalog,store=store,service_factory=lambda s,c:AsyncResearch(s,c,wake))
    app.version="0.10.0"
    registry=CollectorRegistry()
    latency=Histogram("quant_http_request_duration_seconds","API response latency",["method","route"],
                      buckets=(.005,.01,.025,.05,.1,.25,.5,1,2.5,5,10,30,60),registry=registry)
    requests=Counter("quant_http_requests_total","HTTP responses",["method","route","status"],registry=registry)
    registry.register(JobCollector(store))
    @app.middleware("http")
    async def observe(request,call_next):
        start=time.perf_counter();status=500
        try:
            resp=await call_next(request);status=resp.status_code;return resp
        finally:
            if request.url.path!="/metrics":
                route=getattr(request.scope.get("route"),"path","unmatched")
                method=request.method if request.method in ("GET","POST","PUT","PATCH","DELETE","HEAD","OPTIONS") else "OTHER"
                latency.labels(method,route).observe(time.perf_counter()-start)
                requests.labels(method,route,str(status)).inc()
    @app.get("/metrics",include_in_schema=False)
    def metrics():
        return Response(generate_latest(registry),media_type=CONTENT_TYPE_LATEST)
    @app.get("/ready")
    def ready():
        try:
            stats=store.stats()
            redis_ok=wake.ping()
            # Check actual database connectivity only for configured database sources.
            pg_ok=True
            if any(s.kind=="database" for s in app.state.service.catalog.values()):
                from quant_ai.market_data.config import MarketSettings
                from quant_ai.market_data.db import make_sessions
                from sqlalchemy import text
                sessions=make_sessions(MarketSettings.from_env().database_url)
                try:
                    with sessions() as db:db.execute(text("SELECT 1"))
                except Exception:pg_ok=False
                finally:sessions.kw["bind"].dispose()
            checks={"state":True,"redis":redis_ok,"worker":stats["live_workers"]>0,"postgres_if_configured":pg_ok}
        except Exception:
            checks={"state":False}
        ok=all(checks.values())
        return JSONResponse({"status":"ready" if ok else "degraded","checks":checks},status_code=200 if ok else 503)
    return app

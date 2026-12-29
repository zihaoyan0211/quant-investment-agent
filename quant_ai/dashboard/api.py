"""FastAPI HTTP boundary. Only authenticated, scoped research operations."""
import io
import os
from pathlib import Path
from typing import Literal,Optional
from zipfile import ZipFile,ZIP_DEFLATED
from fastapi import FastAPI,Depends,HTTPException,Response,Header,Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer,HTTPAuthorizationCredentials
from pydantic import BaseModel,ConfigDict,Field,SecretStr
from .auth import Tokens,authenticate
from .store import Store,Missing,Conflict,Forbidden
from .catalog import load_catalog
from .service import ResearchService
from .telemetry import summarize

class StrictBody(BaseModel):
    model_config=ConfigDict(extra="forbid")
class Login(StrictBody):
    username: str=Field(min_length=3,max_length=40)
    password: SecretStr=Field(min_length=1,max_length=128)
class Create(StrictBody):
    source_id: str=Field(min_length=1,max_length=40)
    mode: Literal["review","compute"]="review"
    question: str=Field(min_length=1,max_length=2000)
    search: Literal["grid","random","optuna"]="random"
    trials: int=Field(2,ge=1,le=8)
    outer_train: int=Field(60,ge=20,le=450)
    outer_test: int=Field(20,ge=2,le=100)
    inner_train: int=Field(30,ge=10,le=400)
    inner_test: int=Field(12,ge=2,le=100)
    holdout_sessions: int=Field(0,ge=0,le=100)
class Approval(StrictBody):
    decision: Literal["approve","deny"]
    plan_id: str=Field(pattern=r"^[a-f0-9]{64}$")

def session_view(row):
    return {k:row[k] for k in ("id","owner_id","mode","status","plan","approver_id","decision","created_at","updated_at","error_code")} | {
        "source_id":row["source"]["id"],"source_label":row["source"]["label"]}

def create_app(*,root=None,secret=None,catalog=None,store=None,service_factory=None):
    root=Path(root or os.environ.get("QUANT_DASHBOARD_ROOT","artifacts/m09"))
    tokens=Tokens(secret if secret is not None else os.environ.get("QUANT_JWT_SECRET",""))
    store=Store(root) if store is None else store
    sources=catalog if catalog is not None else load_catalog(Path.cwd(),os.environ.get("QUANT_CATALOG"))
    svc=ResearchService(store,sources) if service_factory is None else service_factory(store,sources)
    app=FastAPI(title="Quantitative Research API",version="0.9.0",description="Local research and historical simulated execution only. No live orders.")
    app.state.store=store; app.state.service=svc
    bearer=HTTPBearer(auto_error=False)

    def unauthorized():
        return HTTPException(401,"Invalid or expired credentials",headers={"WWW-Authenticate":"Bearer"})
    def principal(credentials:HTTPAuthorizationCredentials=Depends(bearer)):
        user=tokens.resolve(credentials.credentials,store) if credentials else None
        if not user: raise unauthorized()
        return user
    def guarded(fn):
        try: return fn()
        except Missing: raise HTTPException(404,"Resource not found")
        except Forbidden as e: raise HTTPException(403,str(e))
        except Conflict as e: raise HTTPException(409,str(e))
        except (ValueError,KeyError,TypeError,OSError,ArithmeticError):
            raise HTTPException(422,"Invalid research configuration or artifact integrity failure")
    def get_row(sid,user):
        return guarded(lambda:store.allowed(sid,user))

    @app.exception_handler(RequestValidationError)
    async def invalid_body(request,exc):
        return JSONResponse(status_code=422,content={"detail":[{"loc":list(x["loc"]),"type":x["type"]} for x in exc.errors()]})

    @app.middleware("http")
    async def no_cache(request,call_next):
        response=await call_next(request)
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        return response

    @app.get("/health")
    def health():
        return {"status":"ok","research_only":True,"real_orders":False}
    @app.post("/auth/login")
    def login(body:Login):
        user=authenticate(store,body.username,body.password.get_secret_value())
        if not user: raise unauthorized()
        return {"access_token":tokens.issue(user),"token_type":"bearer","expires_in":tokens.minutes*60}
    @app.get("/auth/me")
    def me(user=Depends(principal)):
        return {k:user[k] for k in ("id","username","role")}
    @app.get("/sources")
    def catalog_list(user=Depends(principal)):
        return [x.public() for x in sources.values()]
    # M11: operator-curated point-in-time corpus, shared with authorized research users.
    def financial_store():
        from quant_ai.financial.store import FinancialStore
        try:return FinancialStore(store.root)
        except FileNotFoundError:raise Missing("Financial corpus not initialized")
    @app.get("/financial/news")
    def financial_news(symbol:str,as_of:str,query:str=Query(min_length=1,max_length=500),synthetic:bool=False,
                       limit:int=Query(8,ge=1,le=20),user=Depends(principal)):
        from quant_ai.financial.nlp import search
        return guarded(lambda:search(financial_store(),symbol,as_of,query,synthetic=synthetic,limit=limit))
    @app.get("/financial/fundamentals")
    def financial_fundamentals(symbol:str,as_of:str,synthetic:bool=False,user=Depends(principal)):
        from quant_ai.financial.fundamentals import fundamentals
        return guarded(lambda:fundamentals(financial_store(),symbol,as_of,synthetic=synthetic))
    @app.get("/sessions")
    def sessions(user=Depends(principal)):
        return [session_view(x) for x in store.list(user)]
    @app.post("/sessions",status_code=201)
    def create(body:Create,response:Response,user=Depends(principal),idempotency_key:Optional[str]=Header(None,alias="Idempotency-Key")):
        config=body.model_dump(exclude={"source_id","mode","question"})
        config["simulations"]=100
        if hasattr(svc,"submit_create"):
            row,job=guarded(lambda:svc.submit_create(user,body.source_id,body.mode,body.question,config,idempotency_key))
            response.status_code=202
            return session_view(row)|{"job":job}
        return session_view(guarded(lambda:svc.create(user,body.source_id,body.mode,body.question,config)))
    @app.get("/sessions/{sid}")
    def detail(sid:str,user=Depends(principal)):
        return session_view(get_row(sid,user))
    @app.post("/sessions/{sid}/approval")
    def approval(sid:str,body:Approval,response:Response,user=Depends(principal),idempotency_key:Optional[str]=Header(None,alias="Idempotency-Key")):
        get_row(sid,user)
        if hasattr(svc,"submit_approval"):
            row,job=guarded(lambda:svc.submit_approval(user,sid,body.plan_id,body.decision,idempotency_key))
            response.status_code=202
            return session_view(row)|{"job":job}
        return session_view(guarded(lambda:svc.approve(user,sid,body.plan_id,body.decision)))
    if hasattr(store,"session_jobs"):
        @app.get("/sessions/{sid}/jobs")
        def jobs(sid:str,user=Depends(principal)):
            get_row(sid,user)
            return [store.public(j) for j in store.session_jobs(sid)]
        @app.get("/jobs/{jid}")
        def job(jid:str,user=Depends(principal)):
            j=guarded(lambda:store.job(jid))
            get_row(j["session_id"],user)
            return store.public(j)
    @app.get("/sessions/{sid}/events")
    def events(sid:str,user=Depends(principal)):
        row=get_row(sid,user)
        ev=store.events(sid)
        # M08 log can be in the middle of a write while status=running.
        audit=[]; audit_state="deferred_while_running"
        if row["status"] in ("pending","completed","denied","failed"):
            from quant_ai.agent.audit import verify_audit
            if row["status"]=="failed":
                # A failed initialization may have no chain; expose a valid partial trail only.
                try:
                    audit=verify_audit(svc.directory(sid)/"audit.jsonl")
                    audit_state="verified_partial"
                except (OSError,ValueError,KeyError,TypeError): audit_state="unavailable"
            else:
                audit=guarded(lambda:verify_audit(svc.directory(sid)/"audit.jsonl"))
                audit_state="verified"
        return {"status":row["status"],"events":ev,"agent_audit":audit,
                "audit_state":audit_state,"telemetry":summarize(ev,audit),
                **({"jobs":[store.public(j) for j in store.session_jobs(sid)]} if hasattr(store,"session_jobs") else {})}
    @app.get("/sessions/{sid}/dashboard")
    def dashboard(sid:str,user=Depends(principal)):
        row=get_row(sid,user)
        _,ev,_,view=guarded(lambda:svc.completed(row))
        return {"view":view,"evaluation":ev}
    @app.get("/sessions/{sid}/report")
    def report(sid:str,user=Depends(principal)):
        row=get_row(sid,user)
        data,_,_,_=guarded(lambda:svc.completed(row))
        return data
    @app.get("/sessions/{sid}/export/{kind}")
    def export(sid:str,kind:Literal["md","json","zip"],user=Depends(principal)):
        row=get_row(sid,user)
        guarded(lambda:svc.completed(row))
        p=svc.directory(sid)
        if kind=="zip":
            buf=io.BytesIO()
            with ZipFile(buf,"w",ZIP_DEFLATED) as z:
                for name in ("report.md","report.json","evaluation.json","audit.jsonl","dashboard.json"):
                    z.writestr(name,(p/name).read_bytes())
            payload=buf.getvalue(); media="application/zip"
        else:
            payload=(p/f"report.{kind}").read_bytes()
            media="text/markdown; charset=utf-8" if kind=="md" else "application/json"
        return Response(payload,media_type=media,headers={"Content-Disposition":f'attachment; filename="research-{sid}.{kind}"'})
    return app

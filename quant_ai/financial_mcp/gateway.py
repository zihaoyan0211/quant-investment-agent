"""Least-privilege API-only gateway. Never accepts arbitrary URLs, paths or SQL."""
import json,os,re,threading,uuid
from pathlib import Path
from urllib.parse import urlsplit
import httpx
from quant_ai.agent.audit import AuditLog
from quant_ai.features.domain import digest,canonical

TOOL_NAMES=("list_sources","list_sessions","job_status","market_data","factor_research","model_registry",
            "backtest_summary","portfolio_risk","research_experiment","paper_events","news_search","fundamental_research")
def identifier(v):
    if not isinstance(v,str) or not re.fullmatch(r"[a-f0-9]{32}",v):raise ValueError("Invalid session/job ID")
    return v

def token_from_env():
    inline=os.getenv("QUANT_MCP_TOKEN");file=os.getenv("QUANT_MCP_TOKEN_FILE")
    if bool(inline)==bool(file):raise ValueError("Provide exactly one QUANT_MCP_TOKEN or QUANT_MCP_TOKEN_FILE")
    if file:
        p=Path(file)
        if p.is_symlink() or not p.is_file() or p.stat().st_mode&0o077:raise ValueError("Token file must be a restricted regular file (chmod 600)")
        inline=p.read_text().strip()
    if not inline or len(inline)>8192:raise ValueError("Invalid access token")
    return inline

class Gateway:
    def __init__(self,base,token,audit_dir,*,allowed=None,transport=None,max_calls=100):
        p=urlsplit(base)
        if p.scheme!="http" or p.hostname not in ("127.0.0.1","localhost","::1") or p.username or p.password or p.path not in ("","/") or p.query or p.fragment:
            raise ValueError("Only local loopback research API URL allowed")
        if not p.port:raise ValueError("Explicit API port required")
        self.allowed=set(TOOL_NAMES if allowed is None else allowed)
        if not self.allowed or not self.allowed<=set(TOOL_NAMES):raise ValueError("Invalid tool allowlist")
        if not token or type(max_calls) is not int or not 1<=max_calls<=1000:raise ValueError("Invalid token or budget")
        self.http=httpx.Client(base_url=base.rstrip("/"),headers={"Authorization":"Bearer "+token},
             timeout=httpx.Timeout(20,connect=3),follow_redirects=False,trust_env=False,transport=transport)
        path=Path(audit_dir).resolve();path.mkdir(parents=True,exist_ok=True,mode=0o700)
        sid=uuid.uuid4().hex;self.audit=AuditLog(path/f"{sid}.jsonl",sid)
        self.lock=threading.Lock();self.calls=0;self.max_calls=max_calls
    def close(self):self.http.close()
    def get(self,path,params=None):
        # Internal paths constructed exclusively from validated IDs and fixed names.
        try:
            with self.http.stream("GET",path,params=params) as r:
                if r.status_code!=200:raise ValueError(f"Research API HTTP {r.status_code}")
                raw=bytearray()
                for part in r.iter_bytes():
                    raw.extend(part)
                    if len(raw)>25_000_000:raise ValueError("API response exceeded size limit")
            return json.loads(raw)
        except httpx.HTTPError as exc:raise ValueError("Local research API unavailable") from None
    def view(self,sid):return self.get(f"/sessions/{identifier(sid)}/dashboard")["view"]
    def call(self,name,**args):
        with self.lock:
            if name not in self.allowed or self.calls>=self.max_calls:
                self.audit.emit("tool_denied",{"tool":str(name)[:80]})
                raise PermissionError("Tool denied by allowlist or budget")
            self.calls+=1;self.audit.emit("tool_started",{"tool":name,"request_hash":digest(args)})
        try:
            result=self._dispatch(name,args)
            out={"tool":name,"research_only":True,"real_orders":False,"untrusted_content":True,"result":result}
            out["evidence_id"]=digest(out)
            if len(canonical(out).encode())>200000:raise ValueError("Tool output exceeds bound")
            with self.lock:self.audit.emit("tool_completed",{"tool":name,"evidence_id":out["evidence_id"]})
            return out
        except Exception as exc:
            with self.lock:self.audit.emit("tool_failed",{"tool":name,"error_type":type(exc).__name__})
            # Do not expose paths, server exception traces, user secrets or arbitrary response text.
            raise ValueError("Research tool failed: "+str(exc) if type(exc) is ValueError and str(exc).startswith("Research API HTTP ") else "Research tool failed") from None
    def _dispatch(self,name,a):
        if name=="list_sources":return self.get("/sources")
        if name=="list_sessions":
            return [{k:s[k] for k in ("id","status","mode","source_id","created_at")} for s in self.get("/sessions")][:50]
        if name=="job_status":return self.get("/jobs/"+identifier(a["job_id"]))
        if name in ("news_search","fundamental_research"):
            params={k:a[k] for k in ("symbol","as_of","synthetic")}
            if name=="news_search":
                params.update(query=a["query"],limit=a["limit"])
                return self.get("/financial/news",params)
            return self.get("/financial/fundamentals",params)
        v=self.view(a["session_id"])
        if v.get("real_orders") is not False or v.get("research_only") is not True:raise ValueError("Unsafe dashboard")
        base={"report_id":v["report_id"],"feature_run_id":v["feature_run_id"],"scope_end":v["scope_end"],"synthetic":v["synthetic_input"]}
        if name=="market_data":
            sym=a["symbol"];limit=a["limit"]
            if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,19}",sym) or type(limit) is not int or not 1<=limit<=100:raise ValueError("Invalid market query")
            rows=[r for r in v["market"] if r["symbol"]==sym][-limit:]
            return base|{"bars":rows,"market_basis":v["market_basis"]}
        if name=="factor_research":return base|{"factor":v["factor"]}
        if name=="model_registry":return base|{"models":v["models"]}
        if name=="backtest_summary":return base|{"folds":[{k:f[k] for k in ("fold","strategy","currency","backtest_id","metrics")} for f in v["folds"]]}
        if name=="portfolio_risk":return base|{"risk":v["risk"]}
        if name=="research_experiment":return base|{"research":v["research"]}
        if name=="paper_events":
            return base|{"scope":v["paper"]["scope"],"fill_count":len(v["paper"]["fills"]),"outcome_count":len(v["paper"]["outcomes"]),"recent_fills":v["paper"]["fills"][-30:]}
        raise PermissionError("Unknown tool")

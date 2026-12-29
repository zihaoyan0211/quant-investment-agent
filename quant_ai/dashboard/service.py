"""Persistent LangGraph orchestration with a clean, single-use approval boundary."""
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
import json
import re
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from langsmith import tracing_context
from quant_ai.features.domain import canonical,digest
from quant_ai.ml.registry import ModelRegistry
from quant_ai.research.domain import ResearchSpec
from quant_ai.agent.audit import AuditLog,verify_audit
from quant_ai.agent.graph import compile_graph
from quant_ai.agent.tools import ResearchTools,checked_json,check_id
from quant_ai.agent.verification import verify_artifacts
from .catalog import Source
from .store import Forbidden,Conflict,Missing
from .views import project_dashboard,verify_view

class ResearchService:
    def __init__(self,store,catalog):
        self.store,self.catalog=store,catalog

    def directory(self,sid):
        if not re.fullmatch(r"[a-f0-9]{32}",sid): raise Missing("Session not found")
        path=self.store.root/"sessions"/sid
        if path.is_symlink(): raise ValueError("Unexpected session symlink")
        return path

    def tools(self,row,run,audit):
        source=Source(**row["source"]); path=self.directory(row["id"])
        if row["mode"]=="compute":
            cfg=ResearchSpec(**row["config"])
            return ResearchTools(run,ModelRegistry(path/"registry"),audit,path,compute=True,cfg=cfg)
        return ResearchTools(run,ModelRegistry(source.registry),audit,path,report=checked_json(source.report),
                             tracking_db=source.tracking_db or None)

    def graph_config(self,sid):
        return {"configurable":{"thread_id":sid},"recursion_limit":20}

    def _publish(self,row,tools,result,actor):
        path=self.directory(row["id"])
        if result["status"]=="completed":
            report,_,_=verify_artifacts(path)
            if report["plan"]!=result["plan"]: raise ValueError("Graph and report plan mismatch")
            view=project_dashboard(tools.run,tools.report,report)
            with (path/"dashboard.json").open("x",encoding="utf-8") as f:
                json.dump(view,f,ensure_ascii=False,allow_nan=False)
            # Bind projection checksum in the DB event; report + ledger remain original M08/M07.
            with self.store.connect() as db:
                self.store.event(db,row["id"],actor,"view_published",{"view_id":view["view_id"],"report_id":report["report_id"]})
        self.store.finish(row["id"],actor,result["status"],result["plan"])

    def _fail(self,row,actor,exc,audit):
        if audit is not None:
            try: audit.emit("dashboard_execution_failed",{"error_type":type(exc).__name__})
            except Exception: pass
        self.store.finish(row["id"],actor,"failed",error=type(exc).__name__)

    def validate_create(self,user,source_id,mode,config):
        if user["role"] not in ("researcher","admin"): raise Forbidden("Researcher role required")
        source=self.catalog.get(source_id)
        if source is None: raise Missing("Unknown source")
        if mode not in ("compute","review") or (mode=="compute" and not source.allow_compute) or (mode=="review" and not source.report):
            raise Forbidden("Source does not permit this mode")
        # Validate ResearchSpec before creating a durable run.
        cfg=asdict(ResearchSpec(**config)) if mode=="compute" else {}
        return source,cfg

    def create(self,user,source_id,mode,question,config):
        source,cfg=self.validate_create(user,source_id,mode,config)
        sid=self.store.create(user["id"],asdict(source),mode,cfg)
        return self.execute_create(user,sid,question)

    def execute_create(self,user,sid,question,*,run=None):
        row=self.store.get(sid); source=Source(**row["source"]); mode=row["mode"]; path=self.directory(sid); audit=None
        try:
            path.mkdir(parents=True,exist_ok=False,mode=0o700)
            audit=AuditLog(path/"audit.jsonl",sid)
            run=source.load_run() if run is None else run
            tools=self.tools(row,run,audit)
            with closing(sqlite3.connect(path/"checkpoint.sqlite",check_same_thread=False)) as db:
                graph=compile_graph(tools,checkpointer=SqliteSaver(db))
                with tracing_context(enabled=False):
                    result=graph.invoke({"question":question},self.graph_config(sid))
                if result.get("__interrupt__"):
                    if mode!="compute": raise ValueError("Unexpected review interrupt")
                    self.store.finish(sid,user["id"],"pending",result["plan"])
                else: self._publish(row,tools,result,user["id"])
        except Exception as exc:
            self._fail(row,user["id"],exc,audit)
        return self.store.get(sid)

    def approve(self,user,sid,plan_id,decision):
        # Authorization and compare-and-set precede every external effect.
        self.store.claim_approval(sid,user,plan_id,decision)
        return self.execute_approval(user,sid,plan_id,decision)

    def execute_approval(self,user,sid,plan_id,decision,*,run=None):
        row=self.store.get(sid); path=self.directory(sid); audit=None
        try:
            plan=row["plan"]; check_id(plan,"plan_id")
            audit=AuditLog.reopen_pending(path/"audit.jsonl",sid,plan)
            source=Source(**row["source"])
            run=source.load_run() if run is None else run
            tools=self.tools(row,run,audit)
            if canonical(tools.scope())!=canonical(plan["scope"]):
                raise ValueError("Stored plan scope has changed")
            tools.bind(plan)
            cp=path/"checkpoint.sqlite"
            if not cp.is_file() or cp.is_symlink(): raise ValueError("Missing checkpoint")
            with closing(sqlite3.connect(cp,check_same_thread=False)) as db:
                graph=compile_graph(tools,checkpointer=SqliteSaver(db))
                cfg=self.graph_config(sid)
                state=graph.get_state(cfg)
                if state.values.get("plan")!=plan or tuple(state.next)!=("human_approval",):
                    raise ValueError("Checkpoint not at expected approval boundary")
                with tracing_context(enabled=False):
                    result=graph.invoke(Command(resume={"decision":decision,"plan_id":plan_id}),cfg)
                if result.get("__interrupt__"): raise ValueError("Unexpected repeated interrupt")
                self._publish(row,tools,result,user["id"])
        except Exception as exc:
            self._fail(row,user["id"],exc,audit)
        return self.store.get(sid)

    def completed(self,row):
        if row["status"]!="completed": raise Conflict("No completed report")
        path=self.directory(row["id"])
        report,ev,audit=verify_artifacts(path)
        if report["plan"]["session_id"]!=row["id"] or report["plan"]!=row["plan"]:
            raise ValueError("Report does not match metadata")
        view=checked_json(path/"dashboard.json")
        verify_view(view,report)
        events=self.store.events(row["id"])
        published=[e for e in events if e["kind"]=="view_published"]
        if len(published)!=1 or published[0]["detail"]!={"view_id":view["view_id"],"report_id":report["report_id"]}:
            raise ValueError("Dashboard publication identity mismatch")
        if row["mode"]=="compute":
            approvals=[e for e in events if e["kind"]=="approval_claimed"]
            if (len(approvals)!=1 or approvals[0]["actor_id"]!=row["approver_id"]
                    or approvals[0]["detail"]!={"decision":"approve","plan_id":row["plan"]["plan_id"]}
                    or row["approver_id"]==row["owner_id"]):
                raise ValueError("Database approval provenance mismatch")
        return report,ev,audit,view

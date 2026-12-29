"""Offline by default. Human approval requires typing the exact plan ID."""
import argparse
from pathlib import Path
import json
import uuid
from quant_ai.features.demo import demo_snapshot
from quant_ai.features.domain import FeatureSpec,digest
from quant_ai.features.pipeline import build_features
from quant_ai.ml.registry import ModelRegistry
from quant_ai.research.domain import ResearchSpec
from .audit import AuditLog,verify_audit
from .tools import ResearchTools,checked_json
from .planner import offline_plan,GooglePlanner
from .graph import AgentSession
from .report import evaluate_report,render_markdown

def main():
    p=argparse.ArgumentParser(description="Research-only LangGraph assistant (no live orders)")
    sub=p.add_subparsers(dest="command",required=True)
    for cmd in ("review","compute"):
        a=sub.add_parser(cmd)
        a.add_argument("--question",required=True)
        a.add_argument("--output-dir",type=Path,required=True,help="New directory; never overwrite")
        a.add_argument("--feature-run-id",help="Strict Module 03 run from PostgreSQL")
        a.add_argument("--demo-sessions",type=int,default=100)
        a.add_argument("--demo-horizon",type=int,default=3)
        a.add_argument("--google-model",help="Explicit opt-in: sends only question and enums to Google")
        if cmd=="review":
            a.add_argument("--research-report",type=Path,required=True)
            a.add_argument("--registry",type=Path,required=True)
            a.add_argument("--tracking-db",type=Path)
        else:
            a.add_argument("--search",choices=("grid","random","optuna"),default="random")
            a.add_argument("--trials",type=int,default=2)
            a.add_argument("--outer-train",type=int,default=60)
            a.add_argument("--outer-test",type=int,default=20)
            a.add_argument("--inner-train",type=int,default=30)
            a.add_argument("--inner-test",type=int,default=12)
            a.add_argument("--holdout-sessions",type=int,default=0)
    v=sub.add_parser("verify")
    v.add_argument("directory",type=Path)
    a=p.parse_args()
    sessions=None
    try:
        if a.command=="verify":
            from .verification import verify_artifacts
            _, evaluation, _ = verify_artifacts(a.directory)
            print(json.dumps(evaluation,indent=2))
            return
        if a.feature_run_id:
            from quant_ai.market_data.config import MarketSettings
            from quant_ai.market_data.db import make_sessions
            from quant_ai.ml.dataset import load_feature_run
            sessions=make_sessions(MarketSettings.from_env().database_url)
            run=load_feature_run(sessions,a.feature_run_id)
        else:
            if not 2<=a.demo_sessions<=500: raise ValueError("Demo sessions 2..500")
            run=build_features(demo_snapshot(a.demo_sessions),FeatureSpec(horizon=a.demo_horizon))
        directory=a.output_dir.resolve()
        directory.mkdir(parents=True,exist_ok=False)
        audit=AuditLog(directory/"audit.jsonl",uuid.uuid4().hex)
        if a.command=="review":
            tools=ResearchTools(run,ModelRegistry(a.registry),audit,directory,
                                report=checked_json(a.research_report),tracking_db=a.tracking_db)
        else:
            cfg=ResearchSpec(search=a.search,trials=a.trials,outer_train=a.outer_train,outer_test=a.outer_test,
                             inner_train=a.inner_train,inner_test=a.inner_test,
                             holdout_sessions=a.holdout_sessions,simulations=100)
            tools=ResearchTools(run,ModelRegistry(directory/"registry"),audit,directory,compute=True,cfg=cfg)
        agent=AgentSession(tools,GooglePlanner(a.google_model) if a.google_model else offline_plan)
        result=agent.start(a.question)
        if agent.pending:
            plan=result["plan"]
            print(json.dumps(plan,ensure_ascii=False,indent=2))
            try:
                value=input("Type 'approve '+plan_id to authorize this simulated experiment; anything else denies: ").strip()
            except (EOFError,KeyboardInterrupt):
                value=""
            yes=value=="approve "+plan["plan_id"]
            result=agent.resume("approve" if yes else "deny",plan["plan_id"])
        print(json.dumps({"status":result["status"],"directory":str(directory),
                          "report_id":result.get("report",{}).get("report_id")},indent=2))
    except (ValueError,KeyError,TypeError,OSError,PermissionError,ImportError) as exc:
        p.error(str(exc))
    finally:
        if sessions is not None: sessions.kw["bind"].dispose()

if __name__=="__main__":
    main()

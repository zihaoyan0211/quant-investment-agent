import argparse
import json
import os
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description="Module 10 operator tools (research only)")
    p.add_argument("--root",default=os.getenv("QUANT_DASHBOARD_ROOT","artifacts/m10"))
    sub=p.add_subparsers(dest="cmd",required=True)
    for name in ("backup","restore"):
        a=sub.add_parser(name);a.add_argument("path");a.add_argument("--destination",required=name=="restore")
    e=sub.add_parser("evaluate");e.add_argument("session_id");e.add_argument("--output")
    sub.add_parser("status");sub.add_parser("migrate")
    a=p.parse_args()
    if a.cmd=="migrate":
        from .settings import configure_env
        from alembic.config import Config
        from alembic import command
        configure_env();command.upgrade(Config("alembic.ini"),"head")
    elif a.cmd=="status":
        from .jobs import Jobs
        print(json.dumps(Jobs(a.root).stats(),indent=2))
    elif a.cmd=="evaluate":
        from .evaluation import evaluate
        result=evaluate(a.root,a.session_id);raw=json.dumps(result,indent=2,allow_nan=False)
        if a.output:
            with Path(a.output).open("x") as f:f.write(raw)
        print(raw)
        if not result["passed"]:raise SystemExit(1)
    else:
        from .backup import backup,restore
        n=backup(a.root,a.path) if a.cmd=="backup" else restore(a.path,a.destination)
        print(json.dumps({"files":n,"operation":a.cmd}))
if __name__=="__main__":main()

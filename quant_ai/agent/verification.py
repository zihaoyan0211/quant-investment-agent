"""Shared M08 report, evidence and audit verification."""
from pathlib import Path
from quant_ai.features.domain import digest
from .tools import checked_json
from .audit import verify_audit
from .report import evaluate_report,render_markdown

def verify_artifacts(directory):
    directory=Path(directory)
    report=checked_json(directory/"report.json")
    ev=evaluate_report(report)
    if ev!=checked_json(directory/"evaluation.json"):
        raise ValueError("Evaluation mismatch")
    if (directory/"report.md").read_text(encoding="utf-8")!=render_markdown(report,ev):
        raise ValueError("Markdown report mismatch")
    rows=verify_audit(directory/"audit.jsonl")
    locks=[r for r in rows if r["kind"]=="plan_locked"]
    if len(locks)!=1 or locks[0]["payload"]!=report["plan"] or locks[0]["seq"]!=0:
        raise ValueError("Plan audit mismatch")
    if (rows[-1]["kind"]!="session_completed" or rows[-1]["payload"]!={"report_id":report["report_id"],"evaluation_digest":digest(ev)}
            or rows[0]["session_id"]!=report["plan"]["session_id"]):
        raise ValueError("Audit/report mismatch")
    starts=[r["payload"]["tool"] for r in rows if r["kind"]=="tool_started"]
    ends=[r["payload"]["evidence_id"] for r in rows if r["kind"]=="tool_completed"]
    if starts!=report["plan"]["tools"] or ends!=[e["evidence_id"] for e in report["evidence"]]:
        raise ValueError("Tool audit mismatch")
    if report["plan"]["scope"]["mode"]=="compute":
        approvals=[r["seq"] for r in rows if r["kind"]=="approval_granted" and r["payload"]["plan_id"]==report["plan"]["plan_id"]]
        first=next(r["seq"] for r in rows if r["kind"]=="tool_started")
        if len(approvals)!=1 or approvals[0]>=first:
            raise ValueError("Missing prior human approval")
    return report, dict(ev,audit_events=len(rows)), rows

"""Derived local lifecycle timings, not broker or live market metrics."""
from datetime import datetime

def elapsed(a,b):
    return max(0.,(datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds())

def summarize(events,audit):
    active={}
    durations=[]
    for r in audit:
        if r["kind"]=="tool_started":
            active[r["payload"]["tool"]]=r["time"]
        elif r["kind"] in ("tool_completed","tool_failed") and r["payload"]["tool"] in active:
            name=r["payload"]["tool"]
            durations.append({"tool":name,"status":r["kind"],"seconds":elapsed(active.pop(name),r["time"])})
    return {"event_count":len(events),"agent_events":len(audit),"tools":durations,
            "recorded_elapsed_seconds":elapsed(events[0]["at"],events[-1]["at"]) if events else None,
            "scope":"Recorded lifecycle elapsed time includes waiting for human approval; not exchange latency."}

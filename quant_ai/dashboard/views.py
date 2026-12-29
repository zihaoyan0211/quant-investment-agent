"""Projection of verified M02–08 artifacts; never an execution engine."""
from datetime import date,timedelta
from decimal import Decimal
from quant_ai.features.domain import digest,utc
from quant_ai.agent.tools import verify_research,check_id

def project_dashboard(run,nested,report):
    end=verify_research(nested,run)
    scope=report["plan"]["scope"]
    if scope["feature_run_id"]!=run.run_id or scope["end"]!=end.isoformat():
        raise ValueError("Dashboard scope does not match verified report")
    evidence={e["tool"]:e for e in report["evidence"]}
    research=evidence["research_experiment"]["payload"]
    if research["report_id"]!=nested["report_id"]:
        raise ValueError("Nested report mismatch")
    cutoffs={s.day:s.close_at+timedelta(minutes=run.spec.decision_delay_minutes)
             for s in run.snapshot.sessions if s.day<=end}
    market=[]
    for o in sorted(run.snapshot.observations,key=lambda o:(o.bar.session,o.instrument.symbol)):
        b=o.bar
        if b.session not in cutoffs or utc(o.observed_at)>cutoffs[b.session]:
            continue
        market.append({"session":b.session.isoformat(),"symbol":o.instrument.symbol,
                       "open":float(b.open),"high":float(b.high),"low":float(b.low),"close":float(b.close),
                       "adjusted_close":float(b.adjusted_close) if b.adjusted_close is not None else None,
                       "volume":b.volume,"observed_at":o.observed_at.isoformat()})
    folds=[]; fills=[]; outcomes=[]; signals=[]; risk_timeseries=[]
    for f in nested["folds"]:
        bt=f["outer_report"]; bench=f["benchmark_report"]; n=f["fold"]
        for name,b in (("strategy",bt),("benchmark",bench)):
            nav=b["nav"]; dd=b["metrics"]["drawdowns"]
            if len(nav)!=len(dd): raise ValueError("NAV drawdown length mismatch")
            capital=Decimal(nav[0]["nav"])
            series=[]
            for point,drawdown in zip(nav,dd):
                total=Decimal(point["nav"])
                series.append({"session":point["session"],"nav":float(total),"normalized_nav":float(total/capital),
                               "drawdown":drawdown,"cash":float(Decimal(point["cash"])),
                               "gross_exposure":sum(float(abs(Decimal(p["units"])*Decimal(p["mark"])/total)) for p in point["positions"]),
                               "turnover":float(Decimal(point["turnover"]))})
            folds.append({"fold":n,"strategy":name,"currency":b["currency"],"backtest_id":b["backtest_id"],
                          "metrics":{k:v for k,v in b["metrics"].items() if k not in ("daily_returns","drawdowns")},
                          "series":series})
        fills.extend(dict(x,fold=n) for x in bt["fills"])
        outcomes.extend(dict(x,fold=n) for x in bt["order_outcomes"])
        signals.extend({"fold":n,"session":x["session"],"signal_count":len(x["signals"]),
                        "target_count":len(x["targets"]),"order_count":len(x["orders"])} for x in bt["signals"])
        for x in bt["risk_decisions"]:
            risk_timeseries.append({"fold":n,"session":x["session"],"reason":x["reason"],
                                    "current_risk":x.get("current_risk"),"target_risk":x.get("target_risk"),
                                    "current_weights":x.get("current_weights"),"target_weights":x.get("target_weights")})
    result={"engine":"m09-view-v1","report_id":report["report_id"],"nested_report_id":nested["report_id"],
            "feature_run_id":run.run_id,"scope_end":end.isoformat(),"research_only":True,
            "real_orders":False,"synthetic_input":report["synthetic_input"],
            "currency":run.snapshot.instruments[0].currency,"market_basis":"raw vendor OHLC; adjusted close separate",
            "market":market,"market_summary":evidence["market_snapshot"]["payload"],
            "factor":evidence["factor_ic"]["payload"],"folds":folds,
            "risk":evidence["portfolio_risk"]["payload"],"risk_timeseries":risk_timeseries,
            "models":evidence["registry_manifest"]["payload"]["models"],"research":research,
            "paper":{"fills":fills,"outcomes":outcomes,"signals":signals,
                     "scope":"Recorded M05 simulated events, not a live paper broker; strategy folds only."},
            "limitations":["Fold cash resets; charts are separate, never a continuous NAV.",
                           "No real-time market or paper broker order submission.",
                           "Historical and synthetic metrics do not predict future returns."]}
    result["view_id"]=digest(result)
    return result

def verify_view(view,report):
    check_id(view,"view_id")
    research=next(e["payload"] for e in report["evidence"] if e["tool"]=="research_experiment")
    if (view["report_id"]!=report["report_id"] or view["nested_report_id"]!=research["report_id"]
            or view["scope_end"]!=report["plan"]["scope"]["end"]
            or view["feature_run_id"]!=report["plan"]["scope"]["feature_run_id"]
            or view["real_orders"] is not False or view["research_only"] is not True):
        raise ValueError("Dashboard provenance mismatch")

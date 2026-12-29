"""Quality gates over verified M08/M09 artifacts, not an alpha guarantee."""
import math
from quant_ai.portfolio.risk import historical_var_cvar
from quant_ai.dashboard.service import ResearchService
from quant_ai.dashboard.store import Store

def evaluate(root,sid):
    store=Store(root); report,agent,_,v=ResearchService(store,{}).completed(store.get(sid))
    gates={}; fold_results=[]
    def close(a,b):return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10)
    gates["research_only"]=v["research_only"] and not v["real_orders"]
    gates["evidence"]=agent["evidence_coverage"]==1 and agent["citation_precision"]==1
    gates["fills_after_signal"]=all(x["session"]>x["signal_session"] for x in v["paper"]["fills"])
    pairs={}; risk_checks=[]
    risk={x["fold"]:x for x in v["risk"]["folds"]}
    for f in v["folds"]:
        seq=f["series"]; nav=[x["nav"] for x in seq]; dates=[x["session"] for x in seq]
        peak=nav[0]; dd=[]
        for x in nav:peak=max(peak,x);dd.append(x/peak-1)
        ret=[b/a-1 for a,b in zip(nav,nav[1:])]
        m=f["metrics"]
        valid=(len(nav)>1 and dates==sorted(set(dates)) and all(math.isfinite(x) and x>0 for x in nav)
               and all(close(a,b["drawdown"]) for a,b in zip(dd,seq))
               and close(min(dd),m["max_drawdown"]) and close(nav[-1]/nav[0]-1,m["cumulative_return"])
               and close(nav[-1],m["final_nav"]))
        var,cvar=historical_var_cvar(ret,.95)
        if f["strategy"]=="strategy":
            r=risk[f["fold"]]; vr,cr=historical_var_cvar(ret,r["confidence"])
            risk_checks.append(close(vr,r["historical_var"]) and close(cr,r["historical_cvar"]) and len(ret)==r["observations"])
        fold_results.append({"fold":f["fold"],"strategy":f["strategy"],"observations":len(ret),
                             "nav_integrity":valid,"return":m["cumulative_return"],"max_drawdown":min(dd),
                             "historical_var_95":var,"historical_cvar_95":cvar,"tail_observations":len(ret)*.05})
        pairs.setdefault(f["fold"],{})[f["strategy"]]=dates
    gates["nav_integrity"]=bool(fold_results) and all(x["nav_integrity"] for x in fold_results)
    gates["benchmark_aligned"]=bool(pairs) and all(x.get("strategy")==x.get("benchmark") and "strategy" in x for x in pairs.values())
    gates["risk_recomputed"]=bool(risk_checks) and all(risk_checks)
    gates["fold_reset_aggregation"]=all(close(math.prod(1+x["return"] for x in fold_results if x["strategy"]==name)-1,v["research"][key]["fold_reset_compounded_return"]) for name,key in (("strategy","oos"),("benchmark","benchmark")))
    # M08 verified nested research and registry evidence before M09 publication.
    gates["artifact_provenance"]=bool(v["models"]) and bool(v["research"]["cost_sensitivity"])
    return {"session_id":sid,"report_id":report["report_id"],"synthetic":v["synthetic_input"],
            "passed":all(gates.values()),"gates":gates,"agent":agent,"folds":fold_results,
            "limitations":["Quality gates are structural, not proof of profitability.",
                           "Independent fold accounts; no stitched NAV.",
                           "Historical VaR/CVaR are signed loss fractions; small samples have weak tail precision."]}

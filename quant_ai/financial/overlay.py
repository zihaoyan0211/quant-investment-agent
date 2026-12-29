"""Separate M11 features joined to strict M03 decision rows; never overwrite M03 IDs."""
from dataclasses import asdict
from datetime import timedelta
from quant_ai.features.domain import FeatureRow,digest,utc
from quant_ai.ml.registry import feature_digest
from quant_ai.features.evaluation import daily_ic,summarize_ic
from .domain import timestamp
from .nlp import sentiment,ENGINE
from .fundamentals import fundamentals

def build_overlay(run,store,*,days=7,evaluate_as_of=None):
    if run.spec.mode!="strict" or not 1<=days<=30:raise ValueError("Strict FeatureRun and 1..30 days required")
    fh=feature_digest(run);mark=store.watermark()
    synthetic=all(i.source=="fixture" for i in run.snapshot.instruments)
    rows=[];features=[]
    for f in sorted(run.features,key=lambda x:(x.session,x.symbol)):
        cutoff=utc(f.decision_at)
        news=[r for r in store.eligible("news",f.symbol,cutoff,synthetic=synthetic,watermark=mark) if r.published_at>=cutoff-timedelta(days=days)]
        scores=[sentiment(r.title+" "+r.text)["score"] for r in news]
        facts=fundamentals(store,f.symbol,cutoff,synthetic=synthetic,watermark=mark)
        vals={"news_count_observed":float(len(news)),"news_sentiment":sum(scores)/len(scores) if scores else None,
              "annual_revenue_growth":facts["metrics"].get("revenue_growth"),"annual_net_margin":facts["metrics"].get("net_margin")}
        evidence=[{"evidence_id":r.evidence_id,"available_at":r.available_at.isoformat()} for r in news]
        evidence+= [{"evidence_id":r["evidence_id"],"available_at":r["available_at"]} for r in facts["evidence"].values()]
        known=max((timestamp(x["available_at"]) for x in evidence),default=None)
        # Absence of observed documents is not proof no news exists.
        row={"symbol":f.symbol,"session":f.session.isoformat(),"decision_at":cutoff.isoformat(),"known_at":known.isoformat() if known else None,
             "values":vals,"evidence":sorted(evidence,key=lambda x:(x["evidence_id"],x["available_at"]))}
        rows.append(row);features.append(FeatureRow(f.symbol,f.session,cutoff,known,vals))
    # The feature artifact never includes labels or changes the original FeatureRun.
    out={"engine":"m11-overlay-v1","sentiment_engine":ENGINE,"feature_run_id":run.run_id,"feature_digest":fh,
         "synthetic":synthetic,"corpus_watermark":mark,"window_days":days,"rows":rows,"research_only":True,"real_orders":False}
    out["overlay_id"]=digest(out)
    if evaluate_as_of is None:return out,None
    end=timestamp(evaluate_as_of)
    matured=[l for l in run.labels if l.known_at<=end]
    visible=[f for f in features if f.decision_at<=end]
    summaries={name:summarize_ic(daily_ic(visible,matured,name,require_known=True)) for name in ("news_sentiment","annual_revenue_growth","annual_net_margin")}
    ev={"overlay_id":out["overlay_id"],"evaluation_as_of":end.isoformat(),"matured_labels":len(matured),"summaries":summaries,
        "research_only":True,"limitations":["Ex-post descriptive IC; not an out-of-sample trained model or causal result."]}
    ev["evaluation_id"]=digest(ev)
    return out,ev

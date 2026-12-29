"""Conservative annual-only ratio calculation; equal period, currency, provider."""
from datetime import timedelta
from .domain import timestamp
from quant_ai.features.domain import digest

def fundamentals(store,sym,as_of,*,synthetic=False,watermark=None):
    cutoff=timestamp(as_of);mark=store.watermark() if watermark is None else watermark
    rows=store.eligible("fact",sym,cutoff,synthetic=synthetic,watermark=mark)
    annual=[r for r in rows if r.period_start and 330<=(r.period_end-r.period_start).days<=380 and r.form in ("10-K","10-K/A","fixture")]
    # Anchor latest available annual revenue; prefer deterministic tie break.
    revenues=[r for r in annual if r.tag=="Revenue"]
    anchor=max(revenues,key=lambda r:(r.period_end,r.available_at,r.evidence_id)) if revenues else None
    evidence={};metrics={}
    def record(key,r):
        if r:evidence[key]={"evidence_id":r.evidence_id,"value":r.value,"source":r.source,"url":r.url,
                             "period_end":r.period_end.isoformat(),"available_at":r.available_at.isoformat(),"accession":r.accession,"unit":r.unit}
        return r.value if r else None
    def latest(items):return max(items,key=lambda r:(r.available_at,r.evidence_id)) if items else None
    def ratio(n,d):return n/d if n is not None and d is not None and d>0 else None
    if anchor:
        same=[r for r in rows if (r.source,r.unit,r.period_end)==(anchor.source,anchor.unit,anchor.period_end)]
        def flow(tag):return latest([r for r in same if r.tag==tag and r.period_start==anchor.period_start and r.form in ("10-K","10-K/A","fixture")])
        def instant(tag):return latest([r for r in same if r.tag==tag and r.period_start is None])
        rev=record("revenue",anchor)
        income=record("net_income",flow("NetIncomeLoss"))
        op=record("operating_income",flow("OperatingIncomeLoss"))
        assets=record("assets",instant("Assets"));liabilities=record("liabilities",instant("Liabilities"))
        current_assets=record("current_assets",instant("AssetsCurrent"));current_liabilities=record("current_liabilities",instant("LiabilitiesCurrent"))
        prev=latest([r for r in revenues if r.source==anchor.source and r.unit==anchor.unit and 350<=(anchor.period_end-r.period_end).days<=380])
        prior=record("prior_revenue",prev)
        metrics={"revenue":rev,"net_margin":ratio(income,rev),"operating_margin":ratio(op,rev),
                 "liabilities_to_assets":ratio(liabilities,assets),"current_ratio":ratio(current_assets,current_liabilities),
                 "revenue_growth":ratio(rev,prior)-1 if ratio(rev,prior) is not None else None}
    out={"symbol":sym,"as_of":cutoff.isoformat(),"synthetic":synthetic,"corpus_watermark":mark,
         "period_end":anchor.period_end.isoformat() if anchor else None,"unit":anchor.unit if anchor else None,
         "metrics":metrics,"evidence":evidence,"eligible_facts":len(rows),"research_only":True,"real_orders":False,
         "limitations":["Annual same-period ratios only; null means unavailable or nonpositive denominator.","No valuation recommendation; filing revisions visible only when observed."]}
    out["report_id"]=digest(out);return out

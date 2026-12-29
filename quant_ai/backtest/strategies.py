"""Strategy port: context exposes only current, eligible features and portfolio."""
from typing import Protocol, Optional, Tuple
from dataclasses import replace
from datetime import date
from quant_ai.ml.registry import feature_digest
from .domain import Signal,TargetWeight,D,ZERO,floor_units


class Strategy(Protocol):
    name: str
    def signals(self,context) -> Optional[Tuple[Signal,...]]: ...
    # None = no rebalance; empty tuple = target all cash.


class BuyAndHold:
    name="buy_hold"
    def signals(self,context):
        if not context.first_session: return None
        return tuple(Signal(s,1.) for s in context.universe)


class FactorStrategy:
    def __init__(self,name):
        factors={"moving_average":"sma_ratio","momentum":"momentum","mean_reversion":"mean_reversion"}
        if name not in factors: raise ValueError("Unknown factor strategy")
        self.name=name
        self.factor=factors[name]

    def signals(self,context):
        scores=[(s,context.feature(s,self.factor)) for s in context.universe]
        # No rebalance when all factors absent (warm-up); otherwise missing
        # symbols have no positive signal, and their target is zero.
        if all(v is None for _,v in scores): return None
        return tuple(Signal(s,v) for s,v in scores if v is not None and v>0)


class RegistryStrategy:
    """Only trusted, strict Module 04 OOS fold artifacts. Never consume labels."""
    name="ml"
    def __init__(self,registry,run,model_ids,*,trusted=False):
        from quant_ai.ml.service import PredictionService
        if not trusted: raise ValueError("Explicit trust required for local joblib registry")
        if run.spec.mode!="strict": raise ValueError("ML backtest requires a strict FeatureRun")
        if not model_ids or len(set(model_ids))!=len(model_ids):
            raise ValueError("Provide distinct OOS model IDs")
        self.run=replace(run,labels=())
        self.service=PredictionService(registry)
        expected=feature_digest(self.run)
        self.manifests=[]
        for mid in model_ids:
            m=registry.manifest(mid)
            if (m["research_only"] or m["feature_run_id"]!=run.run_id or
                m["feature_digest"]!=expected or m["feature_engine"]!=run.engine):
                raise ValueError("Wrong snapshot or retrospective model")
            start,end=date.fromisoformat(m["test_start"]),date.fromisoformat(m["test_end"])
            self.manifests.append((start,end,mid,m))
        self.manifests.sort()
        first=self.manifests[0][3]
        for idx,(a,b,mid,m) in enumerate(self.manifests):
            if a>b or m["spec"]!=first["spec"]:
                raise ValueError("Incompatible walk-forward models")
            if idx and a<=self.manifests[idx-1][1]:
                raise ValueError("Overlapping OOS model intervals")
        self.start=self.manifests[0][0]
        self.end=self.manifests[-1][1]
        self.model_ids=tuple(m[2] for m in self.manifests)
        self.last_predictions=()

    def signals(self,context):
        self.last_predictions=()
        interval=next((x for x in self.manifests if x[0]<=context.session<=x[1]),None)
        if interval is None:
            return ()  # no OOS model => no risky target
        _,_,mid,_=interval
        preds=self.service.predict_at(mid,self.run,context.session,context.cutoff,trusted=True)
        results=[]
        for p in preds:
            if p.symbol not in context.universe or p.research_only or p.decision_at>context.cutoff or p.known_at>context.cutoff or p.trained_through>=context.cutoff:
                raise ValueError("Invalid prediction at decision")
            if p.value>(0.5 if p.task=="classification" else 0.):
                results.append(Signal(p.symbol,p.value,mid))
        self.last_predictions=tuple(preds)
        return tuple(results)


class EqualWeightSizer:
    """Module 06 allocation port; long-only capped equal weights, residual cash."""
    def allocate(self,signals,context,spec):
        if not signals: return ()
        weight=floor_units(min(spec.gross_limit/D(len(signals)),spec.max_weight))
        return tuple(TargetWeight(s.symbol,weight) for s in sorted(signals,key=lambda s:s.symbol))

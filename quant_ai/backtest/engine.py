"""Session event loop: actions -> queued fills -> NAV -> decision -> next order."""
from dataclasses import asdict,replace
from datetime import timedelta
from decimal import Decimal
import math
from quant_ai.features.domain import digest,utc
from quant_ai.ml.registry import feature_digest
from .domain import (D,ZERO,ONE,Order,SignalEvent,DecisionContext,NavPoint,
                     OrderOutcome,floor_units)
from .execution import Ledger,PaperExecution
from .strategies import EqualWeightSizer, RegistryStrategy
from .history import causal_returns
from .evaluation import performance

ENGINE="m05-v1"


def serial(value):
    if isinstance(value,Decimal): return str(value)
    if hasattr(value,"isoformat"): return value.isoformat()
    if isinstance(value,dict): return {k:serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [serial(v) for v in value]
    return value


class BacktestEngine:
    def __init__(self,spec,sizer=None):
        self.spec=spec
        self.sizer=sizer or EqualWeightSizer()

    def run(self,run,strategy,*,start=None,end=None,actions=()):
        # The simulation never reads future labels. The full snapshot/hash are
        # provenance, not inputs to the strategy context at a historical time.
        feature_hash=feature_digest(run)
        spec=self.spec; snap=run.snapshot
        if isinstance(strategy,RegistryStrategy) and (
            strategy.run.run_id!=run.run_id or feature_digest(strategy.run)!=feature_hash
        ):
            raise ValueError("RegistryStrategy bound to a different FeatureRun")
        if getattr(self.sizer,"requires_strict_ml",False):
            if not isinstance(strategy,RegistryStrategy) or spec.retrospective or run.spec.mode!="strict":
                raise ValueError("Risk allocator requires strict Module 04 RegistryStrategy")
            self.sizer.begin_run(run.snapshot.instruments,spec,strategy.manifests[0][3]["spec"]["task"],run.run_id)
        history_sessions=getattr(self.sizer,"history_sessions",0)
        actions=tuple(sorted(actions,key=lambda a:(a.action.session,a.instrument.symbol)))
        if run.spec.mode!="strict" and not spec.retrospective:
            raise ValueError("Retrospective FeatureRun requires explicit retrospective research")
        if strategy.name=="ml" and (spec.retrospective or run.spec.mode!="strict"):
            raise ValueError("ML strategy requires strict OOS research; no retrospective bypass")
        if spec.price_mode=="raw_fixture":
            if any(i.source!="fixture" for i in snap.instruments) or run.spec.basis!="vendor_close":
                raise ValueError("Raw execution restricted to declared synthetic fixture prices; vendor history is not verified raw")
        elif run.spec.basis!="adjusted_close":
            raise ValueError("Adjusted-unit execution requires an adjusted_close FeatureRun")
        if spec.price_mode=="adjusted_units" and actions:
            raise ValueError("Do not double-count corporate actions with adjusted units")
        symbols=tuple(sorted(i.symbol for i in snap.instruments))
        schedule={s.day:s for s in snap.sessions}
        session_indices={s.day:i for i,s in enumerate(snap.sessions)}
        if start is not None and start not in schedule or end is not None and end not in schedule:
            raise ValueError("Start/end must be valid snapshot sessions")
        days=[s for s in snap.sessions if (start is None or s.day>=start) and (end is None or s.day<=end)]
        if len(days)<2: raise ValueError("At least two backtest sessions required")
        if strategy.name=="ml" and (days[0].day<strategy.start or days[-1].day>strategy.end):
            raise ValueError("ML simulation outside registered OOS interval")
        obs={(o.instrument.symbol,o.bar.session):o for o in snap.observations}
        features={}
        for f in run.features:
            key=(f.symbol,f.session)
            if key in features or f.symbol not in symbols or f.session not in schedule:
                raise ValueError("Invalid feature rows")
            expected=schedule[f.session].close_at+timedelta(minutes=run.spec.decision_delay_minutes)
            if utc(f.decision_at)!=expected: raise ValueError("Feature decision clock mismatch")
            features[key]=f
        by_day={}
        action_map={}
        seen=set()
        for e in actions:
            key=(e.instrument.symbol,e.action.session)
            if e.instrument not in snap.instruments or e.action.session not in schedule or key in seen:
                raise ValueError("Invalid/duplicate corporate action")
            seen.add(key); by_day.setdefault(e.action.session,[]).append(e)
            action_map[key]=e.action
        ledger=Ledger(spec.initial_cash); executor=PaperExecution(spec)
        pending=(); nav=[]; fills=[]; outcomes=[]; cashflows=[]; signals=[]; predictions=[]; risk_decisions=[]
        for i,s in enumerate(days):
            day=s.day; cutoff=s.close_at+timedelta(minutes=run.spec.decision_delay_minutes)
            marks={}
            for symbol in symbols:
                observation=obs.get((symbol,day))
                if observation is None:
                    raise ValueError(f"Missing execution/valuation bar: {symbol} {day}")
                if not spec.retrospective and utc(observation.observed_at)>cutoff:
                    raise ValueError(f"Market observation unavailable at decision: {symbol} {day}")
                value=observation.bar.close if spec.price_mode=="raw_fixture" else observation.bar.adjusted_close
                if value is None: raise ValueError(f"Missing adjusted close: {symbol} {day}")
                marks[symbol]=D(value)
            # Actions effective on session before fills. Adjust resting units
            # for a split; dividends credited on ex-date, per post-split unit.
            for event in by_day.get(day,()):
                cashflows.append(ledger.action(event))
                ratio=event.action.split_ratio
                if ratio!=ONE:
                    pending=tuple(replace(o,units=o.units*ratio) if o.symbol==event.instrument.symbol else o for o in pending)
            if any(o.execution_session!=day or o.signal_session>=day for o in pending):
                raise RuntimeError("Invalid order event time")
            executed,status=executor.execute(ledger,pending,marks,day)
            fills.extend(executed); outcomes.extend(status); pending=()
            view=ledger.view(day,marks)
            turnover=sum((f.notional for f in executed),ZERO)/nav[-1].nav if nav else ZERO
            nav.append(NavPoint(day,view.cash,view.nav,view.positions,turnover))
            # Signal event AFTER this session's close and fills, no future bars.
            available=[]
            for symbol in symbols:
                f=features.get((symbol,day))
                if f is None or f.known_at is None or (not spec.retrospective and utc(f.known_at)>cutoff):
                    continue
                if any(v is not None and not math.isfinite(v) for v in f.values.values()):
                    raise ValueError("Nonfinite feature")
                available.append((symbol,tuple(sorted(f.values.items()))))
            context=DecisionContext(day,cutoff,symbols,tuple(available),view,i==0)
            selected=strategy.signals(context)
            if strategy.name=="ml":
                predictions.extend(serial(asdict(p)) for p in strategy.last_predictions)
            if selected is None: continue
            selected=tuple(selected)
            if len({x.symbol for x in selected})!=len(selected) or any(x.symbol not in symbols or not math.isfinite(x.score) for x in selected):
                raise ValueError("Invalid strategy signals")
            if history_sessions:
                history=causal_returns(snap.sessions,obs,symbols,action_map,spec,
                                       run.spec.decision_delay_minutes,session_indices[day],history_sessions)
                context=replace(context,history=history,
                                predictions=tuple(getattr(strategy,"last_predictions",())),
                                prediction_horizon=run.spec.horizon)
            allocation=self.sizer.allocate(selected,context,spec)
            if getattr(self.sizer,"requires_strict_ml",False):
                risk_decisions.append(serial(self.sizer.last_decision))
            # Allocation port: None = keep holdings/no new orders.
            if allocation is None: continue
            targets=tuple(allocation)
            weights={t.symbol:D(t.weight) for t in targets}
            if len(weights)!=len(targets) or any(s not in symbols or w<ZERO or w>spec.max_weight for s,w in weights.items()) or sum(weights.values(),ZERO)>spec.gross_limit:
                raise ValueError("Allocation violates long-only/gross/weight limits")
            orders=[]
            # Fixed quantity calculated using CURRENT close/NAV, never the next
            # session close. Sell to target including omitted symbols (cash).
            if i+1<len(days):
                for symbol in symbols:
                    desired=floor_units(view.nav*weights.get(symbol,ZERO)/marks[symbol])
                    delta=desired-view.units(symbol)
                    if delta!=ZERO:
                        orders.append(Order(symbol,day,days[i+1].day,delta))
                pending=tuple(orders)
            signals.append(SignalEvent(day,cutoff,selected,targets,tuple(orders)))
        perf=performance(nav,spec.initial_cash,spec.annual_rf)
        perf.update(final_nav=float(nav[-1].nav),fees=float(sum((f.fee for f in fills),ZERO)),
                    slippage_cost=float(sum((f.slippage_cost for f in fills),ZERO)),
                    dividends=float(sum((a.cash_dividend for a in cashflows),ZERO)),
                    fills=len(fills),partial_orders=sum(o.status=="partial" for o in outcomes),
                    rejected_orders=sum(o.status=="rejected" for o in outcomes))
        manifest={"engine":ENGINE,"feature_run_id":run.run_id,"feature_digest":feature_hash,
                  "spec":serial(asdict(spec)),"strategy":strategy.name,
                  "model_ids":list(getattr(strategy,"model_ids",())),
                  "start":days[0].day.isoformat(),"end":days[-1].day.isoformat(),
                  "actions":[serial(asdict(a)) for a in actions],"sizer":type(self.sizer).__name__}
        if getattr(self.sizer,"requires_strict_ml",False):
            manifest["sizer_config"]=serial(self.sizer.configuration())
            manifest["allocation_engine"]="m06-v1"
        result={"manifest":manifest,
                "research_only":True,"retrospective":bool(spec.retrospective or run.spec.mode!="strict"),
                "synthetic_input":all(i.source=="fixture" for i in snap.instruments),
                "currency":snap.instruments[0].currency,
                "metrics":perf,"nav":[serial(asdict(p)) for p in nav],
                "signals":[serial(asdict(s)) for s in signals],"predictions":predictions,
                "fills":[serial(asdict(f)) for f in fills],
                "order_outcomes":[serial(asdict(o)) for o in outcomes],
                "corporate_actions":[serial(asdict(a)) for a in cashflows],
                "execution_notes":["Next-session close, fixed quantities at decision, fractional units, no borrowing or shorting.",
                    "Raw fixture: declared synthetic as-traded prices; dividends credited on ex-date, per post-split unit.",
                    "Adjusted units: total-return proxy, not actual share/cash dividend accounting.",
                    "Last-session signal has no next-session order; no forced terminal liquidation. No liquidity/impact model."]}
        if getattr(self.sizer,"requires_strict_ml",False):
            result["risk_decisions"]=risk_decisions
            result["efficient_frontier"]=serial(self.sizer.frontier_report)
            result["realized_risk"]=serial(self.sizer.realized_risk(perf["daily_returns"]))
        result["backtest_id"]=digest(result)
        return result

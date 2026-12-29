"""Freeze inputs, compute causal features and separate delayed research labels."""
from dataclasses import asdict
from datetime import timedelta
import numpy as np
import pandas as pd
from .domain import FeatureRun, FeatureRow, LabelRow, ENGINE_VERSION, digest, utc
from .indicators import indicators, cross_section_z, CS_FACTORS


def engine_id():
    return f"{ENGINE_VERSION}:pandas={pd.__version__}:numpy={np.__version__}"


def run_identity(snapshot, spec, engine):
    return digest({"snapshot":snapshot.payload(),"spec":asdict(spec),"engine":engine})


def _float(v):
    return float(v) if np.isfinite(v) else None


def build_features(snapshot, spec):
    sessions=snapshot.sessions
    days=[s.day for s in sessions]
    decisions=[s.close_at+timedelta(minutes=spec.decision_delay_minutes) for s in sessions]
    symbols=sorted(i.symbol for i in snapshot.instruments)
    source={(o.instrument.symbol,o.bar.session):o for o in snapshot.observations}
    frames={}; knowledge={}; labels=[]
    for symbol in symbols:
        prices=[]; volumes=[]; observations=[]; actual_prices=[]
        latest=None; seen=[]
        for day, decision in zip(days,decisions):
            obs=source.get((symbol,day))
            value=None if obs is None else (obs.bar.adjusted_close if spec.basis=="adjusted_close" else obs.bar.close)
            actual_prices.append(float(value) if value is not None else np.nan)
            observations.append(obs)
            # Conservative strict policy: bar must have been observed by its OWN
            # decision deadline. Never retroactively admit a late bar.
            usable=obs is not None and value is not None and (spec.mode=="retrospective" or utc(obs.observed_at)<=decision)
            if usable:
                prices.append(float(value)); volumes.append(float(obs.bar.volume))
                latest=max(latest,utc(obs.observed_at)) if latest else utc(obs.observed_at)
            else:
                prices.append(np.nan); volumes.append(np.nan)
            seen.append(latest)
        frames[symbol]=indicators(pd.Series(prices,index=days,dtype=float),pd.Series(volumes,index=days,dtype=float),spec)
        knowledge[symbol]=seen
        # Labels: signal at t, entry next session close, exit h sessions later.
        # Labels use latest snapshot, are ex-post, and never enter indicators.
        for t in range(len(days)-spec.horizon-1):
            entry=t+1; exit=entry+spec.horizon
            if not all(np.isfinite(actual_prices[entry:exit+1])):
                continue
            label=actual_prices[exit]/actual_prices[entry]-1
            if not np.isfinite(label):
                continue
            known=max(utc(observations[j].observed_at) for j in range(entry,exit+1))
            labels.append(LabelRow(symbol,days[t],days[entry],days[exit],known,float(label)))
    rows=[]
    for t,day in enumerate(days):
        values={symbol:{k:_float(v) for k,v in frames[symbol].loc[day].items()} for symbol in symbols}
        # Cross-sectional features may depend on all peers. Conservative common
        # known_at upper bound includes every usable prefix in universe.
        cross_known=max((knowledge[s][t] for s in symbols if knowledge[s][t] is not None),default=None)
        for factor in CS_FACTORS:
            cs=cross_section_z(pd.Series({s:values[s][factor] for s in symbols},dtype=float),spec.min_cross_section)
            for s in symbols:
                values[s][factor+"_cs_z"]=_float(cs.loc[s])
        for symbol in symbols:
            known=knowledge[symbol][t]
            if any(values[symbol][f+"_cs_z"] is not None for f in CS_FACTORS):
                known=max(known,cross_known) if known else cross_known
            if not any(v is not None for v in values[symbol].values()):
                known=None
            if spec.mode=="strict" and known is not None and known>decisions[t]:
                raise RuntimeError("Temporal leakage detected")
            rows.append(FeatureRow(symbol,day,decisions[t],known,values[symbol]))
    engine=engine_id()
    return FeatureRun(run_identity(snapshot,spec,engine),snapshot,spec,engine,tuple(rows),tuple(labels))

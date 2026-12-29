"""Factor evaluation: aligned, cross-sectional daily IC and purged splits."""
from dataclasses import dataclass
from datetime import date, datetime
import math
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DailyIC:
    session: date
    n: int
    ic: float
    rank_ic: float


def _corr(x,y):
    if np.std(x)<=1e-12 or np.std(y)<=1e-12:
        return None
    c=float(np.corrcoef(x,y)[0,1])
    return max(-1.,min(1.,c)) if math.isfinite(c) else None


def daily_ic(features,labels,factor,minimum=3,*,require_known=False):
    if minimum<3:
        raise ValueError("At least 3 paired observations")
    lookup={(r.symbol,r.session):r for r in labels}
    if len(lookup)!=len(labels):
        raise ValueError("Duplicate label")
    seen=set(); by_day={}
    for row in features:
        key=(row.symbol,row.session)
        if key in seen:
            raise ValueError("Duplicate feature")
        seen.add(key)
        if factor not in row.values:
            raise ValueError(f"Unknown factor: {factor}")
        if require_known and (row.known_at is None or row.known_at>row.decision_at):
            continue
        l=lookup.get(key); v=row.values[factor]
        if l and not (row.session<l.entry_session<l.exit_session and l.known_at>row.decision_at):
            raise ValueError("Invalid forward label horizon")
        if l and v is not None and math.isfinite(v) and math.isfinite(l.forward_return):
            by_day.setdefault(row.session,[]).append((v,l.forward_return))
    result=[]
    for d,pairs in sorted(by_day.items()):
        if len(pairs)<minimum: continue
        x,y=np.asarray(pairs,dtype=float).T
        ic=_corr(x,y)
        rank=_corr(pd.Series(x).rank(method="average").to_numpy(),pd.Series(y).rank(method="average").to_numpy())
        if ic is not None and rank is not None:
            result.append(DailyIC(d,len(pairs),ic,rank))
    return tuple(result)


def summarize_ic(rows):
    def stats(values):
        n=len(values)
        mean=float(np.mean(values)) if n else None
        std=float(np.std(values,ddof=1)) if n>1 else None
        return {"mean":mean,"std":std,"icir":mean/std if std is not None and std>1e-12 else None,
                "positive_fraction":float(np.mean(np.array(values)>0)) if n else None}
    return {"days":len(rows),"pearson":stats([r.ic for r in rows]),"spearman":stats([r.rank_ic for r in rows])}


def purged_split(features,labels,test_start,*,training_cutoff=None,require_known=True):
    """No shuffle; train label must end before test starts. Optional actual
    observation cutoff also rejects labels/features not yet known at fitting."""
    by_key={(l.symbol,l.session):l for l in labels}
    if len(by_key)!=len(labels):
        raise ValueError("Duplicate labels")
    if require_known and (training_cutoff is None or training_cutoff.utcoffset() is None):
        raise ValueError("Strict split requires a timezone-aware training_cutoff")
    test_deadlines=[f.decision_at for f in features if f.session>=test_start]
    if require_known and test_deadlines and training_cutoff>min(test_deadlines):
        raise ValueError("Training cutoff cannot follow first test decision")
    train=[]; test=[]
    for f in features:
        l=by_key.get((f.symbol,f.session))
        if l is None or not (f.session<l.entry_session<l.exit_session):
            continue
        if require_known and (f.known_at is None or f.known_at>f.decision_at):
            continue
        if f.session>=test_start:
            test.append((f,l))
        elif l.exit_session<test_start and (not require_known or
            (l.known_at<=training_cutoff and f.known_at<=training_cutoff and f.decision_at<=training_cutoff)):
            train.append((f,l))
    return tuple(train),tuple(test)

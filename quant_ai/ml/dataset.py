"""Build causal sequences without requiring future labels for inference rows."""
from datetime import timedelta
import math
from quant_ai.features.domain import utc
from .domain import Sample,Fold


def samples_for_run(run,spec):
    if run.spec.mode!="strict" and not spec.retrospective:
        raise ValueError("Retrospective FeatureRun requires explicit retrospective research mode (--retrospective); it is not strict historical simulation")
    days=[s.day for s in run.snapshot.sessions]
    decisions={s.day:s.close_at+timedelta(minutes=run.spec.decision_delay_minutes) for s in run.snapshot.sessions}
    closes={s.day:s.close_at for s in run.snapshot.sessions}
    position={d:i for i,d in enumerate(days)}
    symbols={i.symbol for i in run.snapshot.instruments}
    features={}; labels={}
    for f in run.features:
        k=(f.symbol,f.session)
        if k in features or f.symbol not in symbols or f.session not in decisions or utc(f.decision_at)!=decisions[f.session]:
            raise ValueError("Invalid or duplicate feature row")
        if any(name not in f.values for name in spec.features):
            raise ValueError("Feature schema mismatch")
        features[k]=f
    for l in run.labels:
        k=(l.symbol,l.session)
        idx=position.get(l.session,-1)
        exit_idx=idx+1+run.spec.horizon
        if (k in labels or l.symbol not in symbols or idx<0 or exit_idx>=len(days)
            or l.entry_session!=days[idx+1] or l.exit_session!=days[exit_idx]
            or utc(l.known_at)<closes[l.exit_session] or not math.isfinite(l.forward_return)):
            raise ValueError("Invalid/duplicate label horizon")
        labels[k]=l
    result=[]
    for t in range(spec.sequence_length-1,len(days)):
        d=days[t]
        for symbol in sorted(symbols):
            window=[]; knowledge=[]
            for j in range(t-spec.sequence_length+1,t+1):
                f=features.get((symbol,days[j]))
                if f is None or f.known_at is None: break
                known=utc(f.known_at)
                if not spec.retrospective and known>decisions[days[j]]: break
                vals=tuple(f.values[n] for n in spec.features)
                if any(v is not None and not math.isfinite(v) for v in vals):
                    raise ValueError("Nonfinite feature")
                if all(v is None for v in vals): break
                window.append(vals); knowledge.append(known)
            if len(window)!=spec.sequence_length: continue
            l=labels.get((symbol,d))
            result.append(Sample(symbol,d,decisions[d],max(knowledge),tuple(window),l.forward_return if l else None,
                                 l.exit_session if l else None,utc(l.known_at) if l else None))
    return tuple(result)


def walk_forward(run,samples,spec):
    """Date-grouped expanding/rolling held-out blocks; purge label overlap,
    optional gap between prior label exit and first test session; no shuffling."""
    days=[s.day for s in run.snapshot.sessions]
    by_day={}
    pos={d:i for i,d in enumerate(days)}
    for s in samples:
        by_day.setdefault(s.session,[]).append(s)
    folds=[]
    for i in range(spec.train_sessions,len(days),spec.test_sessions):
        end=min(i+spec.test_sessions,len(days))
        start=0 if spec.expanding else i-spec.train_sessions
        cutoff=run.snapshot.sessions[i].close_at+timedelta(minutes=run.spec.decision_delay_minutes)-timedelta(microseconds=1)
        boundary=days[i-spec.embargo_sessions]
        train=tuple(s for d in days[start:i] for s in by_day.get(d,())
                    if s.label is not None and s.decision_at<=cutoff and s.exit_session<boundary
                    and (spec.retrospective or (s.label_known_at<=cutoff and s.known_at<=cutoff)))
        test=tuple(s for d in days[i:end] for s in by_day.get(d,()))
        folds.append(Fold(len(folds),days[start],days[i],days[end-1],cutoff,train,test))
    return tuple(folds)


def target(sample,spec):
    if sample.label is None: raise ValueError("Unlabeled sample")
    return float(sample.label) if spec.task=="regression" else int(sample.label>spec.threshold)


def load_feature_run(sessions,run_id):
    """Load Module 03 stored run and verify its published output fingerprint."""
    from quant_ai.features.repository import FeatureStore,output_hash
    from quant_ai.features.domain import FeatureRun
    from quant_ai.features.models import FeatureRunRow
    fs=FeatureStore(sessions)
    snap,spec,engine=fs.manifest(run_id)
    run=FeatureRun(run_id,snap,spec,engine,fs.features(run_id,strict=False),fs.labels(run_id))
    with sessions() as db:
        expected=db.get(FeatureRunRow,run_id).output_hash
    if expected!=output_hash(run):
        # JSONB can canonicalize negative zero; accept only a same-engine
        # rebuild that verifies the original hash and identical numeric values.
        from quant_ai.features.pipeline import build_features
        rebuilt=build_features(snap,spec)
        if (rebuilt.engine!=engine or output_hash(rebuilt)!=expected or rebuilt.features!=run.features
            or sorted(rebuilt.labels,key=lambda x:(x.session,x.symbol))!=sorted(run.labels,key=lambda x:(x.session,x.symbol))):
            raise ValueError("Feature output integrity mismatch")
    return run


def describe_run(run,spec):
    """Read-only feature/label and fold diagnostics; never trains or registers."""
    days=run.snapshot.sessions
    report={"feature_run_id":run.run_id,"feature_mode":run.spec.mode,
            "source":run.snapshot.instruments[0].source,
            "symbols":[i.symbol for i in run.snapshot.instruments],
            "start":days[0].day.isoformat(),"end":days[-1].day.isoformat(),
            "sessions":len(days),"horizon":run.spec.horizon,
            "feature_rows":len(run.features),
            "known_feature_rows":sum(r.known_at is not None for r in run.features),
            "label_rows":len(run.labels),"requested_train_sessions":spec.train_sessions,
            "requested_test_sessions":spec.test_sessions,
            "sequence_length":spec.sequence_length,"min_train_samples":spec.min_train_samples,
            "retrospective_flag":spec.retrospective}
    if run.spec.mode=="retrospective" and not spec.retrospective:
        report.update(status="mode_mismatch",hint="Add --retrospective only for explicitly retrospective research.")
        return report
    samples=samples_for_run(run,spec)
    folds=walk_forward(run,samples,spec)
    report.update(eligible_samples=len(samples),labelled_samples=sum(s.label is not None for s in samples),
                  folds=[{"fold":f.number,"test_start":f.test_start.isoformat(),"test_end":f.test_end.isoformat(),
                          "train_samples":len(f.train),"test_samples":len(f.test),
                          "eligible":len(f.train)>=spec.min_train_samples and bool(f.test)
                          and (spec.task!="classification" or len({s.label>spec.threshold for s in f.train})>=2)}
                         for f in folds])
    if len(days)<=spec.train_sessions:
        report.update(status="no_test_sessions",hint=f"Only {len(days)} sessions versus {spec.train_sessions} initial training sessions. Choose fewer training sessions or build a longer FeatureRun.")
    elif not samples:
        report.update(status="no_eligible_samples",hint="Check observed_at, feature warm-up, missing sessions and sequence length; a strict historical batch download may have no eligible features.")
    elif not any(f["eligible"] for f in report["folds"]):
        report.update(status="no_eligible_folds",hint="Check each fold's sample counts, purged labels and training classes.")
    else:
        report["status"]="eligible_folds"
    return report

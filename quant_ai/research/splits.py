"""Expanding nested time blocks; M04 training samples purged per boundary."""
from dataclasses import dataclass,replace
from datetime import timedelta
from quant_ai.ml.dataset import samples_for_run
from quant_ai.ml.domain import Fold
from quant_ai.features.domain import utc

@dataclass(frozen=True)
class Block:
    number: int
    start: int
    stop: int   # exclusive

@dataclass(frozen=True)
class NestedFold:
    outer: Block
    inner: tuple

def nested_folds(total,cfg):
    total=total-cfg.holdout_sessions
    if total<cfg.outer_train+cfg.outer_test:
        raise ValueError("Not enough sessions for one complete outer test block")
    rows=[]
    # Drop incomplete final block explicitly (summary records discarded count).
    for j,i in enumerate(range(cfg.outer_train,total-cfg.outer_test+1,cfg.outer_test)):
        end=i-cfg.embargo
        start=end-cfg.inner_folds*cfg.inner_test
        inner=tuple(Block(j*cfg.inner_folds+k,start+k*cfg.inner_test,
                          start+(k+1)*cfg.inner_test) for k in range(cfg.inner_folds))
        if start<cfg.inner_train: raise ValueError("Insufficient inner training prefix")
        rows.append(NestedFold(Block(j,i,i+cfg.outer_test),inner))
    return tuple(rows)

def make_fold(run,block,spec):
    """Only labels observable before this block's boundary enter M04 fit.
    The frozen full FeatureRun identity remains unchanged. Fold test is unlabeled.
    """
    if run.spec.mode!="strict" or spec.retrospective:
        raise ValueError("Nested research requires strict FeatureRun")
    sessions=run.snapshot.sessions
    if not spec.embargo_sessions<=block.start<block.stop<=len(sessions):
        raise ValueError("Invalid fold boundary")
    start=sessions[block.start].day
    boundary=sessions[block.start-spec.embargo_sessions].day
    cutoff=sessions[block.start].close_at+timedelta(minutes=run.spec.decision_delay_minutes)-timedelta(microseconds=1)
    allowed=tuple(l for l in run.labels if l.session<start and l.exit_session<boundary
                  and utc(l.known_at)<=cutoff)
    rows=samples_for_run(replace(run,labels=allowed),spec)
    train=tuple(s for s in rows if s.session<start and s.label is not None
                and s.exit_session<boundary and s.label_known_at<=cutoff
                and s.known_at<=cutoff and s.decision_at<=cutoff)
    test=tuple(replace(s,label=None,exit_session=None,label_known_at=None) for s in rows
               if start<=s.session<=sessions[block.stop-1].day)
    if len(train)<spec.min_train_samples or not test:
        raise ValueError(f"Insufficient eligible samples in block {block.number}: train={len(train)}, test={len(test)}")
    return Fold(block.number,sessions[0].day,start,sessions[block.stop-1].day,cutoff,train,test)

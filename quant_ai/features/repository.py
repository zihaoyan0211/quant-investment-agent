"""Content-addressed, atomic feature publication; no updatable feature rows."""
from dataclasses import asdict
from datetime import datetime, timezone
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from .models import FeatureRunRow, FeatureValueRow, FeatureLabelRow
from .domain import FeatureRow, LabelRow, FeatureSpec, Snapshot, canonical, digest, utc
from .pipeline import run_identity


def output_hash(run):
    def features(row):
        return {"symbol":row.symbol,"session":row.session.isoformat(),"decision_at":utc(row.decision_at).isoformat(),
                "known_at":utc(row.known_at).isoformat() if row.known_at else None,"values":row.values}
    def label(row):
        return {"symbol":row.symbol,"session":row.session.isoformat(),"entry":row.entry_session.isoformat(),
                "exit":row.exit_session.isoformat(),"known_at":utc(row.known_at).isoformat(),"return":row.forward_return}
    return digest({"features":[features(r) for r in sorted(run.features,key=lambda r:(r.session,r.symbol))],
                   "labels":[label(r) for r in sorted(run.labels,key=lambda r:(r.session,r.symbol))]})


class FeatureStore:
    def __init__(self,sessions):
        self.sessions=sessions

    def publish(self,run):
        if run.run_id!=run_identity(run.snapshot,run.spec,run.engine):
            raise ValueError("Run identity mismatch")
        # Reject NaN/Inf and non-JSON values before DB work.
        for row in run.features:
            canonical(row.values)
            if run.spec.mode=="strict" and row.known_at is not None and row.known_at>row.decision_at:
                raise ValueError("Unsafe strict feature")
        for row in run.labels:
            canonical(row.forward_return)
        checksum=output_hash(run)
        with self.sessions.begin() as db:
            stmt=insert(FeatureRunRow).values(run_id=run.run_id,engine=run.engine,spec=asdict(run.spec),
                    snapshot=run.snapshot.payload(),output_hash=checksum,created_at=datetime.now(timezone.utc)).on_conflict_do_nothing(
                    index_elements=["run_id"]).returning(FeatureRunRow.run_id)
            if db.scalar(stmt) is None:
                existing=db.get(FeatureRunRow,run.run_id)
                if existing.output_hash!=checksum:
                    raise ValueError("Same run identity but different outputs")
                return False
            # Core execute in batches to avoid too many PostgreSQL bind params.
            for model,rows in ((FeatureValueRow,run.features),(FeatureLabelRow,run.labels)):
                for start in range(0,len(rows),500):
                    db.execute(insert(model),[dict(asdict(r),run_id=run.run_id) for r in rows[start:start+500]])
            return True

    def manifest(self,run_id):
        with self.sessions() as db:
            run=db.get(FeatureRunRow,run_id)
            if not run: raise KeyError("Unknown feature run")
            snap=Snapshot.from_payload(run.snapshot)
            spec=FeatureSpec(**run.spec)
            if run_identity(snap,spec,run.engine)!=run_id:
                raise ValueError("Corrupt run manifest")
            return snap,spec,run.engine

    def features(self,run_id,*,start=None,end=None,strict=True):
        _,spec,_=self.manifest(run_id)
        if strict and spec.mode!="strict":
            raise ValueError("Retrospective runs not eligible for strict strategy input")
        with self.sessions() as db:
            query=select(FeatureValueRow).where(FeatureValueRow.run_id==run_id)
            if start is not None: query=query.where(FeatureValueRow.session>=start)
            if end is not None: query=query.where(FeatureValueRow.session<=end)
            rows=db.scalars(query.order_by(FeatureValueRow.session,FeatureValueRow.symbol))
            return tuple(FeatureRow(r.symbol,r.session,r.decision_at,r.known_at,r.values) for r in rows
                         if not strict or (r.known_at is not None and r.known_at<=r.decision_at))

    def features_at(self,run_id,session,cutoff):
        """Module 04 strategy boundary: reject retrospective data and early use."""
        cutoff=utc(cutoff)
        return tuple(r for r in self.features(run_id,start=session,end=session,strict=True)
                     if r.decision_at<=cutoff and r.known_at<=cutoff)

    def labels(self,run_id):
        # Explicit research-only method, separate from strategy-facing features().
        self.manifest(run_id)
        with self.sessions() as db:
            rows=db.scalars(select(FeatureLabelRow).where(FeatureLabelRow.run_id==run_id).
                            order_by(FeatureLabelRow.session,FeatureLabelRow.symbol))
            return tuple(LabelRow(r.symbol,r.session,r.entry_session,r.exit_session,r.known_at,r.forward_return) for r in rows)

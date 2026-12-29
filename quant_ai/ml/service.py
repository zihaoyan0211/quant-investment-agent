"""Chronological training orchestration and feature-only OOS inference API."""
from dataclasses import asdict,replace
from datetime import datetime,date
from .dataset import samples_for_run,walk_forward
from .models import fit
from .evaluation import metrics
from .domain import Prediction
from .preprocess import array
from .registry import feature_digest
from quant_ai.features.domain import utc


def _predictions(model,m,run,samples):
    vals=model.predict(array(samples)) if samples else []
    cutoff=datetime.fromisoformat(m["training_cutoff"])
    return tuple(Prediction(m["model_id"],run.run_id,s.symbol,s.session,s.decision_at,s.known_at,cutoff,
                            model.spec.task,float(v),bool(m["research_only"])) for s,v in zip(samples,vals))


def train_walk_forward(run,spec,registry,tracker=None,with_shap=False):
    feature_digest(run)  # verify manifest and finite inputs
    samples=samples_for_run(run,spec)
    total=len(run.snapshot.sessions)
    if total<=spec.train_sessions:
        raise ValueError(f"No test sessions: FeatureRun has {total} sessions; --train-sessions={spec.train_sessions}. Use a shorter training window or a longer FeatureRun. Run inspect for details.")
    if not samples:
        raise ValueError("No eligible feature sequences; check strict observation time, warmup and missing sessions. Run inspect for details.")
    folds=walk_forward(run,samples,spec)
    all_samples=[]; all_preds=[]; fold_reports=[]; skipped=[]
    for fold in folds:
        if len(fold.train)<spec.min_train_samples or not fold.test:
            skipped.append({"fold":fold.number,"reason":"insufficient training/test samples","train_samples":len(fold.train),"test_samples":len(fold.test)}); continue
        if spec.task=="classification" and len({s.label>spec.threshold for s in fold.train})<2:
            skipped.append({"fold":fold.number,"reason":"training has a single class"}); continue
        model=fit(spec,fold.train)
        mid=registry.register(model,run,fold)
        manifest=registry.manifest(mid)
        preds=_predictions(model,manifest,run,fold.test)
        result=metrics(fold.test,[p.value for p in preds],spec)
        report={"fold":fold.number,"model_id":mid,"train_start":fold.train_start.isoformat(),
                "test_start":fold.test_start.isoformat(),"test_end":fold.test_end.isoformat(),
                "cutoff":fold.cutoff.isoformat(),"train_samples":len(fold.train),"test_samples":len(fold.test),
                "selected_features":list(model.preprocessor.names),"device":model.device,"metrics":result}
        explanation=None
        if with_shap:
            from .explain import explain
            explanation=explain(model,fold.train,fold.test)
            report["shap"]=explanation
        if tracker:
            report["mlflow_run_id"]=tracker.log(manifest,result,registry.root/mid/"model.joblib",explanation)
        fold_reports.append(report); all_samples.extend(fold.test); all_preds.extend(preds)
    if not fold_reports:
        raise ValueError(f"No eligible folds: {skipped}; check history length, availability, warmup, classes")
    keys=[(p.symbol,p.session) for p in all_preds]
    if len(keys)!=len(set(keys)): raise RuntimeError("Overlapping OOS predictions")
    return {"feature_run_id":run.run_id,"model":spec.model,"task":spec.task,"research_only":spec.retrospective or run.spec.mode!="strict",
            "folds":fold_reports,"skipped_folds":skipped,
            "metrics":metrics(all_samples,[p.value for p in all_preds],spec)},tuple(all_preds)


class PredictionService:
    """Read-only Module 05 interface; same frozen run, assigned OOS dates only."""
    def __init__(self,registry):
        self.registry=registry

    def predict_at(self,model_id,run,session,cutoff,*,trusted=False,allow_retrospective=False):
        cutoff=utc(cutoff)
        model,m=self.registry.load(model_id,trusted=trusted)
        if (m["feature_run_id"]!=run.run_id or m["feature_engine"]!=run.engine
            or m["feature_digest"]!=feature_digest(run)):
            raise ValueError("Wrong feature snapshot/engine")
        if m["research_only"] and not allow_retrospective:
            raise ValueError("Retrospective model is research-only")
        if not date.fromisoformat(m["test_start"])<=session<=date.fromisoformat(m["test_end"]):
            raise ValueError("Session outside assigned OOS interval")
        trained=datetime.fromisoformat(m["training_cutoff"])
        if cutoff<=trained: raise ValueError("Model not yet fitted at cutoff")
        # No label data access for inference.
        samples=samples_for_run(replace(run,labels=()),model.spec)
        selected=[s for s in samples if s.session==session and s.decision_at<=cutoff and
                  (allow_retrospective or s.known_at<=cutoff)]
        return _predictions(model,m,run,selected)

import argparse
from dataclasses import asdict
from pathlib import Path
import json
from .domain import MLSpec,MODELS
from .registry import ModelRegistry
from .service import train_walk_forward


def main():
    p=argparse.ArgumentParser(description="Chronological prediction research")
    p.add_argument("command",choices=["demo","train","inspect","doctor"])
    p.add_argument("--feature-run-id")
    p.add_argument("--model",choices=MODELS,default="linear")
    p.add_argument("--task",choices=["regression","classification"],default="regression")
    p.add_argument("--train-sessions",type=int,default=90)
    p.add_argument("--test-sessions",type=int,default=20)
    p.add_argument("--sequence-length",type=int,default=5)
    p.add_argument("--top-k",type=int,default=8)
    p.add_argument("--embargo",type=int,default=0)
    p.add_argument("--threshold",type=float,default=0.)
    p.add_argument("--rolling",action="store_true")
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--device",choices=["auto","cpu","mps"],default="auto")
    p.add_argument("--retrospective",action="store_true")
    p.add_argument("--registry",type=Path,default=Path("artifacts/model_registry"))
    p.add_argument("--tracking-uri")
    p.add_argument("--shap",action="store_true")
    p.add_argument("--output",type=Path,help="Optional JSON OOS report and predictions; no realized labels in predictions")
    args=p.parse_args()
    sessions=None
    try:
        if args.command=="doctor":
            from .models import neural_healthcheck
            health=neural_healthcheck()
            print(json.dumps(health,indent=2))
            return 0 if health["ok"] else 1
        spec=MLSpec(task=args.task,model=args.model,train_sessions=args.train_sessions,test_sessions=args.test_sessions,
                    sequence_length=args.sequence_length,top_k=args.top_k,embargo_sessions=args.embargo,
                    threshold=args.threshold,expanding=not args.rolling,epochs=args.epochs,device=args.device,
                    retrospective=args.retrospective)
        if args.command=="demo":
            from quant_ai.features.demo import demo_snapshot
            from quant_ai.features.domain import FeatureSpec
            from quant_ai.features.pipeline import build_features
            run=build_features(demo_snapshot(150),FeatureSpec(horizon=3))
        else:
            if not args.feature_run_id: p.error("train/inspect requires --feature-run-id")
            from quant_ai.market_data.config import MarketSettings
            from quant_ai.market_data.db import make_sessions
            from .dataset import load_feature_run
            sessions=make_sessions(MarketSettings.from_env().database_url)
            run=load_feature_run(sessions,args.feature_run_id)
        if args.command=="inspect":
            from .dataset import describe_run
            print(json.dumps(describe_run(run,spec),indent=2,allow_nan=False))
            return
        if spec.model in ("mlp","lstm"):
            from .models import neural_healthcheck
            health=neural_healthcheck()
            if not health["ok"]:
                p.error(f"PyTorch native healthcheck failed (torch={health['torch_version']}, exit={health.get('returncode')}). Run python -m quant_ai.ml doctor. CPU fallback cannot recover a native import crash.")
        tracker=None
        if args.tracking_uri:
            from .tracking import MLflowTracker
            tracker=MLflowTracker(args.tracking_uri)
        report,preds=train_walk_forward(run,spec,ModelRegistry(args.registry),tracker,args.shap)
        report["warning"]="Latest-snapshot or synthetic research; no investment performance or actual execution."
        print(json.dumps(report,indent=2,allow_nan=False))
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            # Refuse overwriting an experiment file.
            with args.output.open("x",encoding="utf-8") as f:
                json.dump({"report":report,"predictions":[asdict(p) for p in preds]},f,indent=2,default=str,allow_nan=False)
    except (ValueError,ImportError,KeyError) as exc:
        p.error(str(exc))
    finally:
        if sessions is not None: sessions.kw["bind"].dispose()


if __name__=="__main__":
    raise SystemExit(main())

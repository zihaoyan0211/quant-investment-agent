import argparse
from dataclasses import replace
from datetime import date
from pathlib import Path
import json
from .domain import BacktestSpec,ActionEvent
from .engine import BacktestEngine
from .strategies import BuyAndHold,FactorStrategy,RegistryStrategy


def main():
    p=argparse.ArgumentParser(description="Research-only daily next-close backtest")
    p.add_argument("command",choices=["demo","run"])
    p.add_argument("--strategy",choices=["buy_hold","moving_average","momentum","mean_reversion","ml"],default="momentum")
    p.add_argument("--feature-run-id")
    p.add_argument("--model-ids",nargs="+")
    p.add_argument("--ml-report",type=Path,help="Module 04 --output JSON; use only fold model IDs")
    p.add_argument("--registry",type=Path,default=Path("artifacts/model_registry"))
    p.add_argument("--trust-local-models",action="store_true")
    p.add_argument("--retrospective",action="store_true")
    p.add_argument("--price-mode",choices=["raw_fixture","adjusted_units"])
    p.add_argument("--start",type=date.fromisoformat)
    p.add_argument("--end",type=date.fromisoformat)
    p.add_argument("--cash",default="100000")
    p.add_argument("--commission-bps",default="5")
    p.add_argument("--fixed-fee",default="0")
    p.add_argument("--slippage-bps",default="5")
    p.add_argument("--gross-limit",default=".95")
    p.add_argument("--max-weight",default="1")
    p.add_argument("--annual-rf",default="0")
    p.add_argument("--corporate-demo",action="store_true",help="Four-session raw fixture split/dividend scenario")
    p.add_argument("--actions-json",type=Path,help="Explicit raw-fixture corporate actions JSON list")
    p.add_argument("--no-benchmark",action="store_true")
    p.add_argument("--output",type=Path,help="Full audit JSON report; refuses overwrite")
    args=p.parse_args()
    sessions=None
    actions=[]
    try:
        if args.corporate_demo:
            if args.command!="demo" or args.strategy!="buy_hold" or args.actions_json:
                p.error("Corporate demo requires demo --strategy buy_hold; actions are supplied")
            from .demo import corporate_demo
            run,actions=corporate_demo()
        elif args.command=="demo":
            from quant_ai.features.demo import demo_snapshot
            from quant_ai.features.domain import FeatureSpec
            from quant_ai.features.pipeline import build_features
            run=build_features(demo_snapshot(150),FeatureSpec(horizon=3))
        else:
            if not args.feature_run_id: p.error("run requires --feature-run-id")
            from quant_ai.market_data.config import MarketSettings
            from quant_ai.market_data.db import make_sessions
            from quant_ai.ml.dataset import load_feature_run
            sessions=make_sessions(MarketSettings.from_env().database_url)
            run=load_feature_run(sessions,args.feature_run_id)
        mode=args.price_mode or ("raw_fixture" if run.spec.basis=="vendor_close" else "adjusted_units")
        spec=BacktestSpec(initial_cash=args.cash,commission_bps=args.commission_bps,fixed_fee=args.fixed_fee,
                          slippage_bps=args.slippage_bps,gross_limit=args.gross_limit,max_weight=args.max_weight,
                          annual_rf=args.annual_rf,price_mode=mode,retrospective=args.retrospective)
        start,end=args.start,args.end
        if args.strategy=="ml":
            from quant_ai.ml.registry import ModelRegistry
            registry=ModelRegistry(args.registry)
            ids=args.model_ids
            if args.ml_report:
                if ids: p.error("Choose model IDs or ML report, not both")
                report=json.loads(args.ml_report.read_text())["report"]
                if report["feature_run_id"]!=run.run_id: p.error("ML report belongs to another FeatureRun")
                ids=[f["model_id"] for f in report["folds"]]
            trusted=args.trust_local_models
            if args.command=="demo" and not ids:
                from quant_ai.ml.domain import MLSpec
                from quant_ai.ml.service import train_walk_forward
                report,_=train_walk_forward(run,MLSpec(),registry)
                ids=[f["model_id"] for f in report["folds"]]
                trusted=True  # models created by this very invocation
            strategy=RegistryStrategy(registry,run,ids,trusted=trusted)
            start=start or strategy.start; end=end or strategy.end
        elif args.strategy=="buy_hold":
            strategy=BuyAndHold()
        else:
            strategy=FactorStrategy(args.strategy)
        if args.actions_json:
            from quant_ai.market_data.domain import CorporateAction
            by_symbol={i.symbol:i for i in run.snapshot.instruments}
            for a in json.loads(args.actions_json.read_text()):
                actions.append(ActionEvent(by_symbol[a["symbol"]],CorporateAction(date.fromisoformat(a["session"]),
                                           a.get("dividend",0),a.get("split_ratio",1))))
        run=replace(run,labels=())
        engine=BacktestEngine(spec)
        report=engine.run(run,strategy,start=start,end=end,actions=actions)
        result={"strategy":report}
        if not args.no_benchmark and args.strategy!="buy_hold":
            result["benchmark"]=engine.run(run,BuyAndHold(),start=start,end=end,actions=actions)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            with args.output.open("x",encoding="utf-8") as handle:
                json.dump(result,handle,indent=2,allow_nan=False)
        summary={k:{"backtest_id":v["backtest_id"],"manifest":v["manifest"],
                    "research_only":v["research_only"],"retrospective":v["retrospective"],"synthetic_input":v["synthetic_input"],
                    "metrics":{n:x for n,x in v["metrics"].items() if n not in ("daily_returns","drawdowns")}}
                 for k,v in result.items()}
        print(json.dumps(summary,indent=2,allow_nan=False))
    except (ValueError,ImportError,KeyError,FileExistsError,ArithmeticError) as exc:
        p.error(str(exc))
    finally:
        if sessions is not None: sessions.kw["bind"].dispose()


if __name__=="__main__":
    main()

"""Module 06 research CLI; use the Module 04 registry and Module 05 engine."""
import argparse
from dataclasses import replace
from datetime import date
from pathlib import Path
import json
from .domain import PortfolioSpec, GroupLimit, METHODS
from .allocator import PortfolioAllocator
from quant_ai.backtest.domain import BacktestSpec, ActionEvent
from quant_ai.backtest.engine import BacktestEngine
from quant_ai.backtest.strategies import RegistryStrategy, BuyAndHold
from quant_ai.ml.registry import ModelRegistry


def optional_number(value):
    return None if value.lower()=="none" else float(value)


def read_constraints(path):
    if path is None:
        return {}
    obj=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj,dict) or set(obj)-{"groups","asset_caps","risk_budgets"}:
        raise ValueError("Constraints JSON supports groups, asset_caps, risk_budgets")
    return {"groups":tuple(GroupLimit(g["name"],tuple(g["symbols"]),g["limit"])
                           for g in obj.get("groups",[])),
            "asset_caps":tuple(obj.get("asset_caps",{}).items()),
            "risk_budgets":tuple(obj.get("risk_budgets",{}).items())}


def main():
    p=argparse.ArgumentParser(description="Strict OOS portfolio optimization and risk simulation")
    p.add_argument("command",choices=["demo","run"])
    p.add_argument("--method",choices=METHODS,default="mean_variance")
    p.add_argument("--feature-run-id")
    p.add_argument("--registry",type=Path,default=Path("artifacts/m06_demo_registry"))
    p.add_argument("--model-ids",nargs="+")
    p.add_argument("--ml-report",type=Path)
    p.add_argument("--trust-local-models",action="store_true")
    p.add_argument("--task",choices=["regression","classification"],default="regression",
                   help="Only for training the demo; run uses the registered task")
    p.add_argument("--lookback",type=int,default=60)
    p.add_argument("--min-observations",type=int,default=30)
    p.add_argument("--shrinkage",type=float,default=.2)
    p.add_argument("--risk-aversion",type=float,default=4.)
    p.add_argument("--turnover-penalty",type=float,default=0.)
    p.add_argument("--bl-tau",type=float,default=.05)
    p.add_argument("--bl-confidence",type=float,default=.5)
    p.add_argument("--confidence",type=float,default=.95)
    p.add_argument("--target-volatility",type=optional_number,default=.15,
                   help="Annual volatility cap, or 'none'")
    p.add_argument("--daily-var-limit",type=optional_number)
    p.add_argument("--daily-cvar-limit",type=optional_number)
    p.add_argument("--exposure-buffer",type=float,default=.02)
    p.add_argument("--rebalance-every",type=int,default=5)
    p.add_argument("--drift-threshold",type=float,default=.02)
    p.add_argument("--frontier-points",type=int,default=7)
    p.add_argument("--constraints-json",type=Path)
    p.add_argument("--actions-json",type=Path,help="Explicit raw fixture corporate actions (M05 format)")
    p.add_argument("--cash",default="100000")
    p.add_argument("--gross-limit",default=".95")
    p.add_argument("--max-weight",default=".35")
    p.add_argument("--commission-bps",default="5")
    p.add_argument("--slippage-bps",default="5")
    p.add_argument("--fixed-fee",default="0")
    p.add_argument("--annual-rf",default="0")
    p.add_argument("--start",type=date.fromisoformat)
    p.add_argument("--end",type=date.fromisoformat)
    p.add_argument("--output",type=Path)
    p.add_argument("--no-benchmarks",action="store_true")
    args=p.parse_args()
    sessions=None
    try:
        if args.output and args.output.exists():
            p.error("Output already exists; choose a new report filename")
        cfg=PortfolioSpec(method=args.method,lookback=args.lookback,min_observations=args.min_observations,
                          shrinkage=args.shrinkage,risk_aversion=args.risk_aversion,
                          turnover_penalty=args.turnover_penalty,bl_tau=args.bl_tau,bl_confidence=args.bl_confidence,
                          confidence=args.confidence,target_volatility=args.target_volatility,
                          daily_var_limit=args.daily_var_limit,daily_cvar_limit=args.daily_cvar_limit,
                          exposure_buffer=args.exposure_buffer,rebalance_every=args.rebalance_every,drift_threshold=args.drift_threshold,
                          frontier_points=args.frontier_points,**read_constraints(args.constraints_json))
        if args.command=="demo":
            from quant_ai.features.demo import demo_snapshot
            from quant_ai.features.domain import FeatureSpec
            from quant_ai.features.pipeline import build_features
            run=build_features(demo_snapshot(150),FeatureSpec(horizon=3))
        else:
            if not args.feature_run_id:
                p.error("run requires --feature-run-id")
            from quant_ai.market_data.config import MarketSettings
            from quant_ai.market_data.db import make_sessions
            from quant_ai.ml.dataset import load_feature_run
            sessions=make_sessions(MarketSettings.from_env().database_url)
            run=load_feature_run(sessions,args.feature_run_id)
        cfg.validate_universe(i.symbol for i in run.snapshot.instruments)
        if run.spec.mode!="strict":
            p.error("Module 06 requires a strict FeatureRun; no retrospective bypass")
        spec=BacktestSpec(initial_cash=args.cash,gross_limit=args.gross_limit,max_weight=args.max_weight,
                          commission_bps=args.commission_bps,slippage_bps=args.slippage_bps,
                          fixed_fee=args.fixed_fee,annual_rf=args.annual_rf,
                          price_mode="raw_fixture" if run.spec.basis=="vendor_close" else "adjusted_units")
        registry=ModelRegistry(args.registry)
        ids=args.model_ids
        trusted=args.trust_local_models
        if args.ml_report:
            if ids:
                p.error("Choose --model-ids or --ml-report")
            report=json.loads(args.ml_report.read_text(encoding="utf-8"))["report"]
            if report["feature_run_id"]!=run.run_id or report["research_only"]:
                p.error("ML report must refer to this strict FeatureRun")
            ids=[f["model_id"] for f in report["folds"]]
        if args.command=="demo" and not ids:
            from quant_ai.ml.domain import MLSpec
            from quant_ai.ml.service import train_walk_forward
            model="linear" if args.task=="regression" else "logistic"
            report,_=train_walk_forward(run,MLSpec(task=args.task,model=model),registry)
            ids=[f["model_id"] for f in report["folds"]]
            trusted=True
        if not ids:
            p.error("run requires existing Module 04 --ml-report or --model-ids")
        strategy=RegistryStrategy(registry,run,ids,trusted=trusted)
        start,end=args.start or strategy.start,args.end or strategy.end
        actions=[]
        if args.actions_json:
            from quant_ai.market_data.domain import CorporateAction
            by_symbol={i.symbol:i for i in run.snapshot.instruments}
            for item in json.loads(args.actions_json.read_text(encoding="utf-8")):
                actions.append(ActionEvent(by_symbol[item["symbol"]],
                    CorporateAction(date.fromisoformat(item["session"]),item.get("dividend",0),item.get("split_ratio",1))))
        frozen=replace(run,labels=())
        result={"portfolio":BacktestEngine(spec,PortfolioAllocator(cfg)).run(
            frozen,strategy,start=start,end=end,actions=actions)}
        if not args.no_benchmarks:
            # Same OOS interval, capital, commissions, gross and single-asset cap.
            # No M06 optimization, group/asset overrides or risk/rebalance controls.
            engine=BacktestEngine(spec)
            result["ml_equal_weight"]=engine.run(frozen,strategy,start=start,end=end,actions=actions)
            result["buy_hold"]=engine.run(frozen,BuyAndHold(),start=start,end=end,actions=actions)
        if args.output:
            data=json.dumps(result,indent=2,allow_nan=False)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            with args.output.open("x",encoding="utf-8") as f:
                f.write(data)
        summary={}
        for name,report in result.items():
            item={"backtest_id":report["backtest_id"],"manifest":report["manifest"],
                  "metrics":{k:v for k,v in report["metrics"].items() if k not in ("daily_returns","drawdowns")}}
            if name=="portfolio":
                decisions=report["risk_decisions"]
                reasons={}
                for decision in decisions:
                    reason=decision["reason"]
                    reasons[reason]=reasons.get(reason,0)+1
                item.update(realized_risk=report["realized_risk"],decision_reasons=reasons,
                            efficient_frontier=report["efficient_frontier"])
            summary[name]=item
        print(json.dumps(summary,indent=2,allow_nan=False))
    except (ValueError,KeyError,TypeError,ImportError,ArithmeticError,OSError) as exc:
        p.error(str(exc))
    finally:
        if sessions is not None:
            sessions.kw["bind"].dispose()


if __name__=="__main__":
    main()

"""M07 command line: nested research without modifying M03/M04/M05/M06 data."""
import argparse
from pathlib import Path
import json
from dataclasses import asdict
from .domain import ResearchSpec,SearchSpace,SEARCHES
from .service import configuration,nested_research
from .tracking import ResearchTracker
from quant_ai.ml.registry import ModelRegistry
from quant_ai.backtest.domain import BacktestSpec,ActionEvent
from quant_ai.portfolio.domain import PortfolioSpec
from quant_ai.portfolio.__main__ import read_constraints

def main():
    p=argparse.ArgumentParser(description="Nested chronological strict OOS research")
    p.add_argument("command",choices=["demo","run"])
    p.add_argument("--feature-run-id")
    p.add_argument("--demo-sessions",type=int,default=100)
    p.add_argument("--search",choices=SEARCHES,default="grid")
    p.add_argument("--trials",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--outer-train",type=int,default=60)
    p.add_argument("--outer-test",type=int,default=20)
    p.add_argument("--inner-train",type=int,default=30)
    p.add_argument("--inner-test",type=int,default=12)
    p.add_argument("--inner-folds",type=int,default=2)
    p.add_argument("--embargo",type=int,default=0)
    p.add_argument("--holdout-sessions",type=int,default=0,help="Reserve final sessions; do not evaluate them")
    p.add_argument("--sequence-length",type=int,default=3)
    p.add_argument("--min-train-samples",type=int,default=30)
    p.add_argument("--drawdown-penalty",type=float,default=1.)
    p.add_argument("--space-json",type=Path)
    p.add_argument("--registry",type=Path,default=Path("artifacts/m07_registry"))
    p.add_argument("--tracking-db",type=Path,default=Path("artifacts/m07_experiments.db"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--lookback",type=int,default=30)
    p.add_argument("--min-observations",type=int,default=20)
    p.add_argument("--target-volatility",type=float,default=.15)
    p.add_argument("--constraints-json",type=Path)
    p.add_argument("--actions-json",type=Path)
    p.add_argument("--cash",default="100000")
    p.add_argument("--gross-limit",default=".95")
    p.add_argument("--max-weight",default=".35")
    p.add_argument("--commission-bps",default="5")
    p.add_argument("--slippage-bps",default="5")
    p.add_argument("--fixed-fee",default="0")
    p.add_argument("--cost-multipliers",type=float,nargs="+",default=[0,1,2,4])
    p.add_argument("--simulations",type=int,default=500)
    p.add_argument("--block-size",type=int,default=5)
    p.add_argument("--confidence",type=float,default=.95)
    p.add_argument("--regime-window",type=int,default=20)
    p.add_argument("--regime-vol-threshold",type=float,default=.20)
    a=p.parse_args()
    tracker=None; sessions=None
    try:
        if a.output.exists(): raise ValueError("Output already exists; choose new report path")
        if a.search=="optuna":
            try: import optuna
            except ImportError as exc: raise ImportError("Optuna not installed: pip install -e '.[research-optuna]'") from exc
        cfg=ResearchSpec(search=a.search,trials=a.trials,seed=a.seed,outer_train=a.outer_train,
            outer_test=a.outer_test,inner_train=a.inner_train,inner_test=a.inner_test,inner_folds=a.inner_folds,
            embargo=a.embargo,holdout_sessions=a.holdout_sessions,sequence_length=a.sequence_length,min_train_samples=a.min_train_samples,
            drawdown_penalty=a.drawdown_penalty,cost_multipliers=tuple(a.cost_multipliers),
            simulations=a.simulations,block_size=a.block_size,confidence=a.confidence,
            regime_window=a.regime_window,regime_vol_threshold=a.regime_vol_threshold)
        space=SearchSpace(**json.loads(a.space_json.read_text())) if a.space_json else SearchSpace()
        if a.command=="demo":
            from quant_ai.features.demo import demo_snapshot
            from quant_ai.features.pipeline import build_features
            from quant_ai.features.domain import FeatureSpec
            if not 2<=a.demo_sessions<=500: raise ValueError("Demo sessions 2..500")
            run=build_features(demo_snapshot(a.demo_sessions),FeatureSpec(horizon=3))
        else:
            if not a.feature_run_id: raise ValueError("run requires --feature-run-id")
            from quant_ai.market_data.config import MarketSettings
            from quant_ai.market_data.db import make_sessions
            from quant_ai.ml.dataset import load_feature_run
            sessions=make_sessions(MarketSettings.from_env().database_url)
            run=load_feature_run(sessions,a.feature_run_id)
        if run.spec.mode!="strict": raise ValueError("Research requires strict FeatureRun")
        bt=BacktestSpec(initial_cash=a.cash,gross_limit=a.gross_limit,max_weight=a.max_weight,
                        commission_bps=a.commission_bps,slippage_bps=a.slippage_bps,fixed_fee=a.fixed_fee,
                        price_mode="raw_fixture" if run.spec.basis=="vendor_close" else "adjusted_units")
        portfolio=PortfolioSpec(lookback=a.lookback,min_observations=a.min_observations,
                              target_volatility=a.target_volatility,**read_constraints(a.constraints_json))
        actions=[]
        if a.actions_json:
            from datetime import date
            from quant_ai.market_data.domain import CorporateAction
            by_symbol={i.symbol:i for i in run.snapshot.instruments}
            for item in json.loads(a.actions_json.read_text()):
                actions.append(ActionEvent(by_symbol[item["symbol"]],CorporateAction(
                    date.fromisoformat(item["session"]),item.get("dividend",0),item.get("split_ratio",1))))
        tracker=ResearchTracker(a.tracking_db,configuration(run,cfg,space,bt,portfolio,actions))
        report=nested_research(run,ModelRegistry(a.registry),cfg,space,bt,portfolio,tracker,actions)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2,allow_nan=False)
        tracker.finish("completed",report["report_id"])
        print(json.dumps({"experiment_id":tracker.id,"report_id":report["report_id"],
            "synthetic_input":report["synthetic_input"],"oos_summary":report["oos_summary"],
            "selected":[dict(fold=x["fold"],**x["selection"]) for x in report["folds"]],
            "cost_sensitivity":[{"multiplier":x["multiplier"],"delta_vs_base":x["delta_vs_base"]}
                                for x in report["cost_sensitivity"]],
            "resampling":report["resampling"]},indent=2,allow_nan=False))
    except (ValueError,TypeError,ImportError,KeyError,OSError,ArithmeticError) as exc:
        if tracker: tracker.finish("failed")
        p.error(str(exc))
    except BaseException:
        if tracker: tracker.finish("failed")
        raise
    finally:
        if tracker: tracker.close()
        if sessions is not None: sessions.kw["bind"].dispose()

if __name__=="__main__": main()

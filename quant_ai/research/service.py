"""Nested joint ML / portfolio search using M04-M06 contracts, no outer feedback."""
from dataclasses import asdict,replace
from importlib.metadata import version,PackageNotFoundError
import math
from quant_ai.features.domain import digest
from quant_ai.ml.domain import MLSpec
from quant_ai.ml.models import fit
from quant_ai.ml.registry import feature_digest,training_digest
from quant_ai.backtest.engine import BacktestEngine,serial
from quant_ai.backtest.strategies import RegistryStrategy,BuyAndHold
from quant_ai.portfolio.allocator import PortfolioAllocator
from .splits import nested_folds,make_fold
from .search import search
from .robustness import summarize_folds,simulate,regime_analysis,stress_report

def environment():
    result={}
    for pkg in ("numpy","pandas","scipy","scikit-learn","joblib","optuna"):
        try: result[pkg]=version(pkg)
        except PackageNotFoundError: result[pkg]=None
    return result

def configuration(run,cfg,space,backtest,portfolio,actions=()):
    return serial({"engine":"m07-v1","feature_run_id":run.run_id,"feature_digest":feature_digest(run),
        "research":asdict(cfg),"search_space":asdict(space),"backtest":asdict(backtest),
        "portfolio_base":asdict(portfolio),"actions":[asdict(a) for a in actions],"environment":environment(),
        "objective":"mean across inner folds of (log(1+net return) - drawdown_penalty*abs(MDD))/number_of_daily_returns",
        "outer_policy":"independent cash resets; no outer metrics in model/parameter selection"})

def score_report(report,penalty):
    m=report["metrics"]
    n=len(m["daily_returns"])
    if n<1: raise ValueError("No inner validation returns")
    if any(d["reason"]=="solver_failure_cash" for d in report["risk_decisions"]):
        raise ValueError("Inner optimizer failure; abort instead of comparing invalid trials")
    return (math.log1p(m["cumulative_return"])-penalty*abs(m["max_drawdown"]))/n

def train_model(run,registry,cfg,block,params):
    spec=MLSpec(model=params["model"],task="regression",top_k=params["top_k"],
        sequence_length=cfg.sequence_length,train_sessions=block.start,
        test_sessions=block.stop-block.start,embargo_sessions=cfg.embargo,
        min_train_samples=cfg.min_train_samples,seed=cfg.seed,device="cpu")
    fold=make_fold(run,block,spec)
    model=fit(spec,fold.train)
    mid=registry.register(model,run,fold)
    proof={"model_id":mid,"train_samples":len(fold.train),
        "max_label_exit":max(s.exit_session for s in fold.train).isoformat(),
        "max_label_known":max(s.label_known_at for s in fold.train).isoformat(),
        "training_digest":training_digest(fold.train),"training_cutoff":fold.cutoff.isoformat(),
        "test_start":fold.test_start.isoformat(),"test_end":fold.test_end.isoformat()}
    return mid,proof

def backtest_model(run,registry,mid,bt,portfolio,actions=()):
    strategy=RegistryStrategy(registry,replace(run,labels=()),[mid],trusted=True)
    return BacktestEngine(bt,PortfolioAllocator(portfolio)).run(
        replace(run,labels=()),strategy,start=strategy.start,end=strategy.end,actions=actions)

def chosen_portfolio(base,params):
    return replace(base,method=params["method"],risk_aversion=params["risk_aversion"],
                   rebalance_every=params["rebalance_every"])

def nested_research(run,registry,cfg,space,bt,portfolio,tracker=None,actions=()):
    if run.spec.mode!="strict" or bt.retrospective:
        raise ValueError("Module 07 requires strict OOS FeatureRun; no retrospective bypass")
    if cfg.search=="optuna":
        try: import optuna
        except ImportError as exc: raise ImportError("Install [research-optuna] to use real Optuna") from exc
    config=configuration(run,cfg,space,bt,portfolio,actions)
    portfolio.validate_universe(i.symbol for i in run.snapshot.instruments)
    blocks=nested_folds(len(run.snapshot.sessions),cfg)
    entries=[]; outer_reports=[]; benchmark_reports=[]; cost_reports={x:[] for x in cfg.cost_multipliers}
    # Prevalidate every cost schedule before fitting anything.
    for multiplier in cfg.cost_multipliers:
        scale=str_to_decimal(multiplier)
        replace(bt,commission_bps=bt.commission_bps*scale,slippage_bps=bt.slippage_bps*scale,fixed_fee=bt.fixed_fee*scale)
    # No outer-report values are passed to objective or search sampler.
    for split in blocks:
        outer=split.outer
        cache={}
        def evaluate(params):
            values=[]
            for inner in split.inner:
                key=(inner.start,inner.stop,params["model"],params["top_k"])
                if key not in cache:
                    cache[key]=train_model(run,registry,cfg,inner,params)
                mid,proof=cache[key]
                # Suppress expensive diagnostic frontier during search only.
                pc=replace(chosen_portfolio(portfolio,params),frontier_points=0)
                report=backtest_model(run,registry,mid,bt,pc,actions)
                part=score_report(report,cfg.drawdown_penalty)
                values.append(dict(proof,backtest_id=report["backtest_id"],score=part,
                                   net_return=report["metrics"]["cumulative_return"],
                                   max_drawdown=report["metrics"]["max_drawdown"]))
            return {"score":sum(v["score"] for v in values)/len(values),"details":values}
        def record(row):
            if tracker: tracker.event("inner_trial",outer.number,row)
        winner,trials=search(space,cfg,evaluate,record,(cfg.seed+outer.number)%(2**32))
        params=winner["params"]
        selection={"params":params,"inner_score":winner["score"],"winning_trial":winner["trial"]}
        # Persist winner BEFORE fitting or evaluating outer block.
        if tracker: tracker.event("selection_locked",outer.number,selection)
        mid,proof=train_model(run,registry,cfg,outer,params)
        pc=chosen_portfolio(portfolio,params)
        report=backtest_model(run,registry,mid,bt,pc,actions)
        outer_reports.append(report)
        benchmark=BacktestEngine(bt).run(replace(run,labels=()),BuyAndHold(),
            start=run.snapshot.sessions[outer.start].day,end=run.snapshot.sessions[outer.stop-1].day,actions=actions)
        benchmark_reports.append(benchmark)
        outer_score=score_report(report,cfg.drawdown_penalty) if not any(
            d["reason"]=="solver_failure_cash" for d in report["risk_decisions"]) else None
        entry={"fold":outer.number,"outer_model":proof,"selection":selection,"trials":trials,
               "outer_score":outer_score,"generalization_gap":winner["score"]-outer_score if outer_score is not None else None,
               "outer_report":report,"benchmark_report":benchmark}
        entries.append(entry)
        if tracker: tracker.event("outer_evaluated",outer.number,{"model_id":mid,"backtest_id":report["backtest_id"],
            "outer_score":outer_score,"metrics":{k:v for k,v in report["metrics"].items() if k not in ("daily_returns","drawdowns")}})
        # All scenarios use same locked params and OOS model; re-execute actual M05 costs.
        for multiplier in cfg.cost_multipliers:
            shocked=replace(bt,commission_bps=bt.commission_bps*str_to_decimal(multiplier),
                slippage_bps=bt.slippage_bps*str_to_decimal(multiplier),fixed_fee=bt.fixed_fee*str_to_decimal(multiplier))
            alternative=report if multiplier==1 else backtest_model(run,registry,mid,shocked,pc,actions)
            cost_reports[multiplier].append(alternative)
            if tracker: tracker.event("cost_scenario",outer.number,{"multiplier":multiplier,"model_id":mid,
                 "backtest_id":alternative["backtest_id"],"net_return":alternative["metrics"]["cumulative_return"]})
    summary=summarize_folds(outer_reports)
    cost=[]
    for multiplier,reports in cost_reports.items():
        metrics=summarize_folds(reports)
        cost.append({"multiplier":multiplier,"summary":metrics,
            "delta_vs_base":metrics["fold_reset_compounded_return"]-summary["fold_reset_compounded_return"],
            "backtest_ids":[r["backtest_id"] for r in reports],
            "folds":[{"fold":i,"model_ids":r["manifest"]["model_ids"],"backtest_id":r["backtest_id"],
                       "net_return":r["metrics"]["cumulative_return"],"fees":r["metrics"]["fees"],
                       "slippage":r["metrics"]["slippage_cost"],"turnover":r["metrics"]["total_turnover"]}
                      for i,r in enumerate(reports)]})
    selections={}
    for e in entries:
        k=digest(e["selection"]["params"])
        selections.setdefault(k,{"params":e["selection"]["params"],"count":0})["count"]+=1
    result={"configuration":config,"research_only":True,
        "synthetic_input":all(i.source=="fixture" for i in run.snapshot.instruments),
        "discarded_tail_sessions":len(run.snapshot.sessions)-cfg.holdout_sessions-blocks[-1].outer.stop,
        "reserved_holdout":{"sessions":cfg.holdout_sessions,
            "start":run.snapshot.sessions[-cfg.holdout_sessions].day.isoformat() if cfg.holdout_sessions else None,
            "end":run.snapshot.sessions[-1].day.isoformat() if cfg.holdout_sessions else None,
            "evaluated":False},
        "folds":entries,"oos_summary":summary,"buy_hold_summary":summarize_folds(benchmark_reports),"cost_sensitivity":cost,
        "resampling":simulate([r["metrics"]["daily_returns"] for r in outer_reports],cfg),
        "regime_analysis":regime_analysis(run,bt,outer_reports,cfg,actions),
        "stress":stress_report(outer_reports),"selection_stability":list(selections.values()),
        "limitations":["All fold accounts reset; no continuous NAV/terminal forced liquidation.",
            "Outer OOS evaluation and stress/resampling never select parameters; optional reserved holdout is never evaluated.",
            "Strict fixtures or point-in-time-eligible snapshots only; no performance or future guarantees."]}
    result["report_id"]=digest(result)
    return result

def str_to_decimal(v):
    from quant_ai.backtest.domain import D
    return D(v)

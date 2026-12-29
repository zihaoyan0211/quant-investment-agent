"""Post-selection diagnostics. None of these feed search or model fitting."""
from collections import defaultdict
import math
import numpy as np
from quant_ai.backtest.history import causal_returns

def _segments(series):
    xs=[np.asarray(x,dtype=float) for x in series]
    if not xs or any(x.ndim!=1 or not len(x) or not np.isfinite(x).all() or np.any(x<=-1) for x in xs):
        raise ValueError("Invalid fold return segments")
    return xs

def compound(x):
    return float(np.expm1(np.log1p(x).sum()))

def drawdown(x):
    wealth=np.r_[0.,np.cumsum(np.log1p(x))]
    return float(np.expm1(np.min(wealth-np.maximum.accumulate(wealth))))

def interval(x,confidence):
    low,median,high=np.quantile(x,[(1-confidence)/2,.5,(1+confidence)/2])
    return {"lower":float(low),"median":float(median),"upper":float(high)}

def block_sample(x,block,rng):
    """Moving-block bootstrap within one fold; never bridges fold resets."""
    size=min(block,len(x))
    starts=rng.integers(0,len(x)-size+1,size=math.ceil(len(x)/size))
    return np.concatenate([x[i:i+size] for i in starts])[:len(x)]

def simulate(series,cfg):
    xs=_segments(series)
    rng=np.random.default_rng(cfg.seed)
    perm_dd=[]; perm_return=[]; boot_ret=[]; boot_dd=[]; boot_mean=[]
    for _ in range(cfg.simulations):
        perm=[rng.permutation(x) for x in xs]
        boot=[block_sample(x,cfg.block_size,rng) for x in xs]
        xp=np.concatenate(perm); xb=np.concatenate(boot)
        perm_dd.append(drawdown(xp)); perm_return.append(compound(xp))
        boot_ret.append(compound(xb)); boot_dd.append(drawdown(xb))
        boot_mean.append(float(np.mean(np.log1p(xb))))
    return {"simulations":cfg.simulations,"confidence":cfg.confidence,
        "permutation":{"terminal_return":interval(perm_return,cfg.confidence),
                       "synthetic_chain_mdd":interval(perm_dd,cfg.confidence)},
        "moving_block_bootstrap":{"block_size":cfg.block_size,
            "terminal_return":interval(boot_ret,cfg.confidence),
            "mean_daily_log_return":interval(boot_mean,cfg.confidence),
            "synthetic_chain_mdd":interval(boot_dd,cfg.confidence)},
        "scope":"conditional resampling of fold-reset OOS daily returns; illustrative percentile intervals, not future probabilities or continuous live NAV"}

def summarize_folds(reports):
    x=_segments([r["metrics"]["daily_returns"] for r in reports])
    fold_returns=[compound(v) for v in x]
    return {"fold_count":len(x),"observations":sum(map(len,x)),
            "mean_fold_return":float(np.mean(fold_returns)),
            "std_fold_return":float(np.std(fold_returns,ddof=1)) if len(x)>1 else None,
            "positive_fold_fraction":float(np.mean(np.array(fold_returns)>0)),
            "fold_reset_compounded_return":compound(np.concatenate(x)),
            "worst_fold_mdd":min(drawdown(v) for v in x),
            "total_fees":sum(r["metrics"]["fees"] for r in reports),
            "total_slippage":sum(r["metrics"]["slippage_cost"] for r in reports),
            "total_turnover":sum(r["metrics"]["total_turnover"] for r in reports),
            "fold_returns":fold_returns,
            "scope":"independent reset portfolios; compounded statistic not continuous account"}

def regime_at(run,backtest,decision_day,cfg,actions=()):
    sessions=run.snapshot.sessions
    idx={s.day:i for i,s in enumerate(sessions)}[decision_day]
    observations={(o.instrument.symbol,o.bar.session):o for o in run.snapshot.observations}
    symbols=tuple(sorted(i.symbol for i in run.snapshot.instruments))
    amap={(e.instrument.symbol,e.action.session):e.action for e in actions}
    history=causal_returns(sessions,observations,symbols,amap,backtest,
                           run.spec.decision_delay_minutes,idx,cfg.regime_window)
    if len(history)<cfg.regime_window: return {"regime":"unknown","count":len(history)}
    x=np.array([np.mean([r for _,r in row.returns]) for row in history])
    trend=compound(x)
    vol=float(x.std(ddof=1)*np.sqrt(252))
    return {"regime":("up" if trend>=0 else "down")+"_"+("high_vol" if vol>=cfg.regime_vol_threshold else "low_vol"),
            "trend":trend,"annual_vol":vol,"count":len(history),
            "known_through":max(row.known_at for row in history).isoformat()}

def regime_analysis(run,backtest,reports,cfg,actions=()):
    from datetime import date
    groups=defaultdict(list); evidence=[]
    for i,report in enumerate(reports):
        nav=report["nav"]
        for k,r in enumerate(report["metrics"]["daily_returns"]):
            # Return from close t to close t+1 classified by t, never t+1.
            day=date.fromisoformat(nav[k]["session"])
            context=regime_at(run,backtest,day,cfg,actions)
            groups[context["regime"]].append(r)
            evidence.append(dict(fold=i,decision_session=day.isoformat(),return_session=nav[k+1]["session"],
                                 oos_return=r,**context))
    return {"groups":{k:{"count":len(v),"mean_daily_return":float(np.mean(v)),
                          "conditional_compounded_return":compound(np.asarray(v))}
                      for k,v in sorted(groups.items())},"evidence":evidence,
            "scope":"equal-weight universe proxy, fixed thresholds; noncontiguous conditional cohorts"}

def stress_snapshot(nav,shocks):
    """Static mark-to-market shock on actual units/marks; unchanged cash.
    No signal, fill, extra leverage, or artificial registry feature mutations.
    """
    before=float(nav["nav"])
    positions={p["symbol"]:float(p["units"])*float(p["mark"]) for p in nav["positions"]}
    if any(not math.isfinite(v) or v < -1 for v in shocks.values()):
        raise ValueError("Invalid shock")
    pnl=sum(v*float(shocks.get(s,0.)) for s,v in positions.items())
    if before<=0: raise ValueError("Invalid NAV")
    return {"nav_before":before,"shocked_nav":before+pnl,"pnl":pnl,"return":pnl/before,
            "shocks":dict(shocks),"positions_value":positions}

def stress_report(reports):
    results=[]
    for i,r in enumerate(reports):
        n=r["nav"][-1]
        symbols=[p["symbol"] for p in n["positions"]]
        # Largest end-of-fold holding, deterministic tie break.
        largest=max(n["positions"],key=lambda p:(float(p["units"])*float(p["mark"]),p["symbol"]),
                    default=None)
        scenarios={"market_down_5pct":{s:-.05 for s in symbols},
                   "market_down_15pct":{s:-.15 for s in symbols},
                   "largest_holding_down_25pct":{largest["symbol"]:-.25} if largest else {}}
        results.append({"fold":i,"session":n["session"],
                        "scenarios":{k:stress_snapshot(n,v) for k,v in scenarios.items()}})
    return {"scope":"instant mark shock on actual final holdings; no simulated execution/forced liquidation",
            "folds":results}

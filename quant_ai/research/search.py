"""Finite grid/random search and optional real Optuna TPE adapter."""
import numpy as np
from quant_ai.features.domain import canonical

def search(space,cfg,objective,record,seed):
    candidates=space.candidates()
    rows=[]
    cache={}
    def evaluate(candidate):
        key=canonical(candidate)
        duplicate=key in cache
        if not duplicate:
            cache[key]=objective(candidate)
        outcome=cache[key]
        row={"trial":len(rows),"params":candidate,"score":outcome["score"],
             "details":outcome["details"],"cached":duplicate}
        rows.append(row)
        record(row)
        return row["score"]
    if cfg.search=="grid":
        for c in candidates: evaluate(c)
    elif cfg.search=="random":
        rng=np.random.default_rng(seed)
        for i in rng.permutation(len(candidates))[:min(cfg.trials,len(candidates))]:
            evaluate(candidates[int(i)])
    else:
        try:
            import optuna
        except ImportError as exc:
            raise ImportError("Optuna not installed: install project [research-optuna] extra; no silent substitute") from exc
        study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=min(3,max(1,cfg.trials//2))))
        def trial_fn(t):
            return evaluate(dict(model=t.suggest_categorical("model",list(space.models)),
                top_k=t.suggest_categorical("top_k",list(space.top_ks)),
                method=t.suggest_categorical("method",list(space.methods)),
                risk_aversion=float(t.suggest_categorical("risk_aversion",list(space.risk_aversions))),
                rebalance_every=t.suggest_categorical("rebalance_every",list(space.rebalance_intervals))))
        study.optimize(trial_fn,n_trials=cfg.trials,n_jobs=1)
    # Deterministic tie break (not dependent on outer OOS results).
    return min(rows,key=lambda r:(-r["score"],canonical(r["params"]))),rows

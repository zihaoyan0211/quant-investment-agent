from dataclasses import dataclass
from itertools import product
import math
from quant_ai.portfolio.domain import METHODS
from quant_ai.ml.domain import FEATURES

SEARCHES=("grid","random","optuna")

@dataclass(frozen=True)
class SearchSpace:
    models: tuple=("linear","random_forest")
    top_ks: tuple=(4,8)
    methods: tuple=("mean_variance",)
    risk_aversions: tuple=(4.,)
    rebalance_intervals: tuple=(5,)
    def __post_init__(self):
        for k in ("models","top_ks","methods","risk_aversions","rebalance_intervals"):
            v=tuple(getattr(self,k))
            if not v or len(v)!=len(set(v)):
                raise ValueError(f"Empty or duplicate search axis: {k}")
            object.__setattr__(self,k,v)
        if not set(self.models)<={"linear","random_forest"}:
            raise ValueError("M07 supports CPU regression linear/random_forest")
        if not set(self.methods)<=set(METHODS):
            raise ValueError("Invalid portfolio method")
        if any(type(x)!=int or not 1<=x<=len(FEATURES) for x in self.top_ks):
            raise ValueError("Invalid top_k")
        if any(type(x)!=int or not 1<=x<=100 for x in self.rebalance_intervals):
            raise ValueError("Invalid rebalance interval")
        if any(not math.isfinite(x) or x<=0 for x in self.risk_aversions):
            raise ValueError("Invalid risk aversion")
        if len(self.candidates())>128:
            raise ValueError("Search space limited to 128 combinations")
    def candidates(self):
        return tuple(dict(model=m,top_k=k,method=p,risk_aversion=float(a),rebalance_every=r)
                     for m,k,p,a,r in product(self.models,self.top_ks,self.methods,
                                             self.risk_aversions,self.rebalance_intervals))

@dataclass(frozen=True)
class ResearchSpec:
    search: str="grid"
    trials: int=4
    seed: int=42
    outer_train: int=60
    outer_test: int=20
    inner_train: int=30
    inner_test: int=12
    inner_folds: int=2
    embargo: int=0
    holdout_sessions: int=0  # reserved only, never evaluated by this experiment
    sequence_length: int=3
    min_train_samples: int=30
    drawdown_penalty: float=1.
    cost_multipliers: tuple=(0.,1.,2.,4.)
    simulations: int=500
    block_size: int=5
    confidence: float=.95
    regime_window: int=20
    regime_vol_threshold: float=.20
    def __post_init__(self):
        if self.search not in SEARCHES: raise ValueError("Invalid search")
        for n in ("trials","outer_train","outer_test","inner_train","inner_test","inner_folds",
                  "sequence_length","min_train_samples","simulations","block_size","regime_window"):
            if type(getattr(self,n))!=int or getattr(self,n)<1: raise ValueError(f"Invalid {n}")
        if not 1<=self.trials<=128 or not 20<=self.simulations<=10000:
            raise ValueError("trials 1..128; simulations 20..10000")
        if type(self.seed)!=int or not 0<=self.seed<2**32:
            raise ValueError("Invalid seed")
        if type(self.holdout_sessions)!=int or self.holdout_sessions<0:
            raise ValueError("Invalid reserved holdout")
        if type(self.embargo)!=int or not 0<=self.embargo<self.inner_train:
            raise ValueError("Invalid embargo")
        if min(self.inner_test,self.outer_test,self.regime_window)<2:
            raise ValueError("Test blocks/regime window need >=2 sessions")
        if self.outer_train<self.inner_train+self.inner_folds*self.inner_test+self.embargo:
            raise ValueError("Outer train too short for all inner folds plus embargo")
        if self.sequence_length>self.inner_train:
            raise ValueError("Sequence length exceeds inner training")
        if not math.isfinite(self.drawdown_penalty) or self.drawdown_penalty<0:
            raise ValueError("Invalid drawdown penalty")
        if not 0<self.confidence<1 or not math.isfinite(self.regime_vol_threshold) or self.regime_vol_threshold<=0:
            raise ValueError("Invalid risk settings")
        vals=tuple(float(v) for v in self.cost_multipliers)
        if not vals or 1. not in vals or len(set(vals))!=len(vals) or any(not math.isfinite(x) or x<0 for x in vals):
            raise ValueError("Cost multipliers must be distinct nonnegative and include 1")
        if len(vals)>12: raise ValueError("At most 12 cost scenarios")
        object.__setattr__(self,"cost_multipliers",vals)

from dataclasses import dataclass
from datetime import date, datetime
from typing import Tuple, Optional
import math

VERSION = "m04-v1"
FEATURES = ("return_1","log_return_1","sma_ratio","macd_hist","rsi","momentum","volatility",
            "mean_reversion","momentum_ts_z","momentum_cs_z","volatility_cs_z","mean_reversion_cs_z","sma_ratio_cs_z")
MODELS = ("baseline","linear","logistic","random_forest","xgboost","lightgbm","mlp","lstm")


@dataclass(frozen=True)
class MLSpec:
    task: str = "regression"
    model: str = "linear"
    features: Tuple[str,...] = FEATURES
    sequence_length: int = 5
    top_k: int = 8
    threshold: float = 0.
    train_sessions: int = 90
    test_sessions: int = 20
    embargo_sessions: int = 0
    expanding: bool = True
    min_train_samples: int = 30
    seed: int = 42
    epochs: int = 10
    device: str = "auto"
    retrospective: bool = False

    def __post_init__(self):
        if self.task not in ("regression","classification") or self.model not in MODELS:
            raise ValueError("Unsupported task/model")
        if (self.model,self.task) in (("linear","classification"),("logistic","regression")):
            raise ValueError("linear is regression-only; logistic is classification-only")
        if self.device not in ("auto","mps","cpu"):
            raise ValueError("device must be auto/mps/cpu")
        if not self.features or len(set(self.features))!=len(self.features) or not set(self.features)<=set(FEATURES):
            raise ValueError("Feature allowlist violation")
        if not math.isfinite(self.threshold):
            raise ValueError("Invalid class threshold")
        for name in ("sequence_length","top_k","train_sessions","test_sessions","min_train_samples","epochs"):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError(f"Invalid {name}")
        if type(self.embargo_sessions) is not int or self.embargo_sessions<0 or self.embargo_sessions>=self.train_sessions:
            raise ValueError("Invalid embargo")
        if type(self.seed) is not int or not 0<=self.seed<2**32:
            raise ValueError("Invalid seed")


@dataclass(frozen=True)
class Sample:
    symbol: str
    session: date
    decision_at: datetime
    known_at: datetime
    window: Tuple[Tuple[Optional[float],...],...]
    label: Optional[float]
    exit_session: Optional[date]
    label_known_at: Optional[datetime]


@dataclass(frozen=True)
class Fold:
    number: int
    train_start: date
    test_start: date
    test_end: date
    cutoff: datetime
    train: Tuple[Sample,...]
    test: Tuple[Sample,...]


@dataclass(frozen=True)
class Prediction:
    model_id: str
    feature_run_id: str
    symbol: str
    session: date
    decision_at: datetime
    known_at: datetime
    trained_through: datetime
    task: str
    value: float
    research_only: bool

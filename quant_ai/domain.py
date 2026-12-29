"""Domain objects shared by data, strategy, risk and agent layers."""
from dataclasses import dataclass
from datetime import date
import math
import re
from typing import Tuple


@dataclass(frozen=True)
class ResearchRequest:
    symbol: str
    start: date
    end: date

    def __post_init__(self):
        if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,15}", self.symbol):
            raise ValueError("Invalid symbol")
        if self.start > self.end:
            raise ValueError("start must not be after end")


@dataclass(frozen=True)
class PriceBar:
    symbol: str
    session: date
    close: float

    def __post_init__(self):
        if not math.isfinite(self.close) or self.close <= 0:
            raise ValueError("close must be finite and positive")


@dataclass(frozen=True)
class PriceSeries:
    symbol: str
    bars: Tuple[PriceBar, ...]
    source: str
    currency: str

    def __post_init__(self):
        if len(self.bars) < 2:
            raise ValueError("At least two price observations required")
        if any(bar.symbol != self.symbol for bar in self.bars):
            raise ValueError("Mixed symbols")
        if any(a.session >= b.session for a, b in zip(self.bars, self.bars[1:])):
            raise ValueError("Dates must be unique and strictly increasing")


@dataclass(frozen=True)
class ResearchMetrics:
    observations: int
    cumulative_return: float
    annualized_volatility: float
    max_drawdown: float
    sharpe_ratio: float

"""Deterministic calculations, independent of any language model."""
import math
import statistics
from typing import Sequence, Tuple
from .config import ResearchConfig
from .domain import PriceSeries, ResearchMetrics


def simple_returns(prices: Sequence[float]) -> Tuple[float, ...]:
    return tuple(b / a - 1 for a, b in zip(prices, prices[1:]))


def maximum_drawdown(prices: Sequence[float]) -> float:
    peak = prices[0]
    worst = 0.0
    for price in prices:
        peak = max(peak, price)
        worst = min(worst, price / peak - 1)
    return worst


def calculate_metrics(series: PriceSeries, config: ResearchConfig) -> ResearchMetrics:
    prices = tuple(bar.close for bar in series.bars)
    returns = simple_returns(prices)
    if len(returns) < 2:
        raise ValueError("At least three observations required for sample volatility")
    std = statistics.stdev(returns)
    if std <= 1e-12:
        raise ValueError("Sharpe ratio undefined for zero or near-zero volatility")
    periods = config.periods_per_year
    daily_rf = (1 + config.annual_risk_free_rate) ** (1 / periods) - 1
    return ResearchMetrics(
        observations=len(prices),
        cumulative_return=prices[-1] / prices[0] - 1,
        annualized_volatility=std * math.sqrt(periods),
        max_drawdown=maximum_drawdown(prices),
        sharpe_ratio=(statistics.mean(returns) - daily_rf) / std * math.sqrt(periods),
    )

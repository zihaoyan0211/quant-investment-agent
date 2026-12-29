"""Validated configuration for the Module 06 decision-time allocator."""
from dataclasses import dataclass
from typing import Optional, Tuple
import math

METHODS = ("mean_variance", "minimum_variance", "risk_parity", "black_litterman")
ANNUAL_SESSIONS = 252


def finite(value, name):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class GroupLimit:
    name: str
    symbols: Tuple[str, ...]
    limit: float

    def __post_init__(self):
        object.__setattr__(self, "symbols", tuple(self.symbols))
        object.__setattr__(self, "limit", finite(self.limit, "group limit"))
        if not self.name or not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("Group must have a name and distinct symbols")
        if not 0 <= self.limit <= 1:
            raise ValueError("Group limit must be in [0,1]")


@dataclass(frozen=True)
class PortfolioSpec:
    method: str = "mean_variance"
    lookback: int = 60
    min_observations: int = 30
    shrinkage: float = 0.20
    eigen_floor: float = 1e-8  # annual covariance eigenvalue floor
    risk_aversion: float = 4.0
    turnover_penalty: float = 0.0  # quadratic utility penalty (MVO/BL only)
    bl_tau: float = 0.05
    bl_confidence: float = 0.50
    confidence: float = 0.95  # historical loss VaR/ES
    target_volatility: Optional[float] = 0.15  # annual fraction
    daily_var_limit: Optional[float] = None
    daily_cvar_limit: Optional[float] = None
    exposure_buffer: float = 0.02  # relative haircut after risk scaling
    rebalance_every: int = 5
    drift_threshold: float = 0.02  # total L1 asset weight difference
    frontier_points: int = 7
    groups: Tuple[GroupLimit, ...] = ()
    asset_caps: Tuple[Tuple[str, float], ...] = ()
    risk_budgets: Tuple[Tuple[str, float], ...] = ()

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError("Unknown portfolio method")
        for name in ("lookback", "min_observations", "rebalance_every", "frontier_points"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be integer")
        if not 2 <= self.min_observations <= self.lookback <= 2000:
            raise ValueError("Require 2 <= min_observations <= lookback <= 2000")
        if self.rebalance_every < 1 or not 0 <= self.frontier_points <= 50:
            raise ValueError("Invalid rebalance interval or frontier points")
        if self.frontier_points == 1:
            raise ValueError("Frontier points must be 0 (off) or at least 2")
        for name in ("shrinkage", "eigen_floor", "risk_aversion", "turnover_penalty",
                     "bl_tau", "bl_confidence", "confidence", "drift_threshold", "exposure_buffer"):
            object.__setattr__(self, name, finite(getattr(self, name), name))
        for name in ("target_volatility", "daily_var_limit", "daily_cvar_limit"):
            value = getattr(self, name)
            if value is not None:
                value = finite(value, name)
                if value < 0:
                    raise ValueError("Risk limits cannot be negative")
                object.__setattr__(self, name, value)
        if not 0 <= self.shrinkage <= 1 or self.eigen_floor <= 0:
            raise ValueError("Invalid covariance regularization")
        if self.risk_aversion <= 0 or self.turnover_penalty < 0 or self.bl_tau <= 0:
            raise ValueError("Invalid optimizer parameters")
        if not 0 < self.bl_confidence < 1 or not 0 < self.confidence < 1:
            raise ValueError("Confidence must be inside (0,1)")
        if not 0 <= self.exposure_buffer < 1:
            raise ValueError("Exposure buffer must be in [0,1)")
        if not 0 <= self.drift_threshold <= 2:
            raise ValueError("Invalid drift threshold")
        groups = tuple(self.groups)
        if any(not isinstance(g, GroupLimit) for g in groups):
            raise ValueError("Use GroupLimit objects")
        if len({g.name for g in groups}) != len(groups):
            raise ValueError("Duplicate group names")
        object.__setattr__(self, "groups", groups)
        for name in ("asset_caps", "risk_budgets"):
            items = tuple((s, finite(v, name)) for s, v in getattr(self, name))
            if len({s for s, _ in items}) != len(items):
                raise ValueError(f"Duplicate {name}")
            if any(not (0 <= v <= 1 if name == "asset_caps" else v > 0) for _, v in items):
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, items)

    def validate_universe(self, symbols):
        universe = set(symbols)
        named = {s for g in self.groups for s in g.symbols} | set(dict(self.asset_caps))
        if not named <= universe:
            raise ValueError("Unknown symbol in exposure constraints")
        if self.risk_budgets and set(dict(self.risk_budgets)) != universe:
            raise ValueError("Explicit risk budgets must cover exactly the FeatureRun universe")

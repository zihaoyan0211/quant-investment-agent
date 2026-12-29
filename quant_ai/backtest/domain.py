"""Immutable backtest event and accounting contracts."""
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, ROUND_DOWN
from typing import Tuple, Optional
from quant_ai.ml.domain import Prediction
from quant_ai.market_data.domain import decimal_value, Instrument, CorporateAction

ZERO=Decimal("0")
ONE=Decimal("1")
BPS=Decimal("10000")
LOT=Decimal("0.00000001")


def D(x):
    return decimal_value(x)


def floor_units(x):
    return x.quantize(LOT,rounding=ROUND_DOWN)


@dataclass(frozen=True)
class BacktestSpec:
    initial_cash: Decimal = Decimal("100000")
    commission_bps: Decimal = Decimal("5")
    fixed_fee: Decimal = Decimal("0")
    slippage_bps: Decimal = Decimal("5")
    gross_limit: Decimal = Decimal("0.95")
    max_weight: Decimal = Decimal("1")
    annual_rf: Decimal = ZERO
    price_mode: str = "raw_fixture"
    retrospective: bool = False

    def __post_init__(self):
        for n in ("initial_cash","commission_bps","fixed_fee","slippage_bps","gross_limit","max_weight","annual_rf"):
            object.__setattr__(self,n,D(getattr(self,n)))
        if self.initial_cash<=0 or self.fixed_fee<0 or not ZERO<=self.commission_bps<BPS or not ZERO<=self.slippage_bps<BPS:
            raise ValueError("Invalid capital/cost parameters")
        if not ZERO<self.gross_limit<=ONE or not ZERO<self.max_weight<=ONE or self.annual_rf<=-ONE:
            raise ValueError("Invalid allocation/risk-free parameters")
        if self.price_mode not in ("raw_fixture","adjusted_units"):
            raise ValueError("Unsupported price mode")


@dataclass(frozen=True)
class ActionEvent:
    instrument: Instrument
    action: CorporateAction


@dataclass(frozen=True)
class Position:
    symbol: str
    units: Decimal
    mark: Decimal


@dataclass(frozen=True)
class PortfolioView:
    session: date
    cash: Decimal
    nav: Decimal
    positions: Tuple[Position,...]

    def units(self,symbol):
        return next((p.units for p in self.positions if p.symbol==symbol),ZERO)


@dataclass(frozen=True)
class Signal:
    symbol: str
    score: float
    model_id: Optional[str] = None


@dataclass(frozen=True)
class ReturnObservation:
    session: date
    known_at: datetime
    returns: Tuple[Tuple[str, float], ...]


@dataclass(frozen=True)
class DecisionContext:
    session: date
    cutoff: datetime
    universe: Tuple[str,...]
    features: Tuple[Tuple[str,Tuple[Tuple[str,Optional[float]],...]],...]
    portfolio: PortfolioView
    first_session: bool = False
    history: Tuple[ReturnObservation, ...] = ()
    predictions: Tuple[Prediction, ...] = ()
    prediction_horizon: int = 1

    def feature(self,symbol,name):
        return dict(dict(self.features).get(symbol,())).get(name)


@dataclass(frozen=True)
class TargetWeight:
    symbol: str
    weight: Decimal


@dataclass(frozen=True)
class Order:
    symbol: str
    signal_session: date
    execution_session: date
    units: Decimal  # signed; quantity fixed at decision, split-adjusted if needed


@dataclass(frozen=True)
class Fill:
    symbol: str
    signal_session: date
    session: date
    units: Decimal
    reference_price: Decimal
    fill_price: Decimal
    fee: Decimal
    slippage_cost: Decimal

    @property
    def notional(self):
        return abs(self.units*self.fill_price)


@dataclass(frozen=True)
class OrderOutcome:
    order: Order
    filled_units: Decimal
    status: str
    reason: str


@dataclass(frozen=True)
class ActionCash:
    symbol: str
    session: date
    units_before: Decimal
    units_after: Decimal
    cash_dividend: Decimal
    split_ratio: Decimal


@dataclass(frozen=True)
class NavPoint:
    session: date
    cash: Decimal
    nav: Decimal
    positions: Tuple[Position,...]
    turnover: Decimal


@dataclass(frozen=True)
class SignalEvent:
    session: date
    cutoff: datetime
    signals: Tuple[Signal,...]
    targets: Tuple[TargetWeight,...]
    orders: Tuple[Order,...]

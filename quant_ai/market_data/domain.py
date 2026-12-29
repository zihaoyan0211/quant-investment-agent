"""Daily bar contracts; dates are exchange-local session labels."""
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Optional, Tuple
from quant_ai.domain import ResearchRequest
import re


def decimal_value(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Numeric value must be finite")
    return result


@dataclass(frozen=True)
class Instrument:
    symbol: str
    source: str
    calendar: str
    currency: str

    def __post_init__(self):
        ResearchRequest(self.symbol, date.min, date.min)
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", self.source):
            raise ValueError("Invalid source")
        if not re.fullmatch(r"[A-Z0-9_]{1,16}", self.calendar):
            raise ValueError("Invalid calendar")
        if not re.fullmatch(r"[A-Z]{3}", self.currency):
            raise ValueError("Invalid currency")


@dataclass(frozen=True)
class OHLCV:
    session: date
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int
    adjusted_close: Optional[Decimal] = None

    def __post_init__(self):
        if type(self.session) is not date:
            raise ValueError("Expected exchange-local date")
        for name in ("open", "high", "low", "close", "adjusted_close"):
            value = getattr(self, name)
            if value is None and name == "adjusted_close":
                continue
            value = decimal_value(value)
            if value <= 0:
                raise ValueError("Prices must be positive")
            object.__setattr__(self, name, value)
        if self.low > min(self.open, self.close) or self.high < max(self.open, self.close):
            raise ValueError("Inconsistent OHLC bounds")
        if type(self.volume) is not int or self.volume < 0 or self.volume > 2**63-1:
            raise ValueError("Invalid volume")


@dataclass(frozen=True)
class CorporateAction:
    session: date
    dividend: Decimal = Decimal(0)
    split_ratio: Decimal = Decimal(1)

    def __post_init__(self):
        if type(self.session) is not date:
            raise ValueError("Expected exchange-local date")
        for name in ("dividend", "split_ratio"):
            object.__setattr__(self, name, decimal_value(getattr(self, name)))
        if self.dividend < 0 or self.split_ratio <= 0:
            raise ValueError("Invalid corporate action")


@dataclass(frozen=True)
class MarketBatch:
    instrument: Instrument
    bars: Tuple[OHLCV, ...]
    actions: Tuple[CorporateAction, ...]
    observed_at: datetime

    def __post_init__(self):
        if self.observed_at.utcoffset() is None:
            raise ValueError("Observation timestamp must be timezone-aware")
        object.__setattr__(self, "observed_at", self.observed_at.astimezone(timezone.utc))


@dataclass(frozen=True)
class SyncResult:
    start: date
    end: date
    received: int
    missing: Tuple[date, ...]
    run_id: Optional[int]


@dataclass(frozen=True)
class BarObservation:
    """Latest stored snapshot, not a historical point-in-time version."""
    instrument: Instrument
    bar: OHLCV
    available_at: datetime  # exchange close; lower bound, not observed delivery
    observed_at: datetime   # actual fetch completion

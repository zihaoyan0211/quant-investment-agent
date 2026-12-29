"""Versioned feature and snapshot contracts."""
from dataclasses import dataclass, asdict
from datetime import date, datetime, timezone
from typing import Tuple, Optional, Dict
import hashlib
import json
from quant_ai.market_data.domain import Instrument, BarObservation, OHLCV

ENGINE_VERSION = "m03-v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def utc(value):
    if value.utcoffset() is None:
        raise ValueError("timezone-aware timestamp required")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class FeatureSpec:
    basis: str = "vendor_close"
    mode: str = "strict"
    decision_delay_minutes: int = 30
    short_window: int = 5
    long_window: int = 20
    momentum_window: int = 10
    volatility_window: int = 20
    rsi_window: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bollinger_window: int = 20
    z_window: int = 20
    min_cross_section: int = 3
    horizon: int = 1

    def __post_init__(self):
        if self.basis not in {"vendor_close", "adjusted_close"} or self.mode not in {"strict", "retrospective"}:
            raise ValueError("Invalid basis/mode")
        for name, value in asdict(self).items():
            if name in {"basis", "mode"}:
                continue
            if type(value) is not int or value < (0 if name == "decision_delay_minutes" else 1):
                raise ValueError(f"Invalid integer: {name}")
        if self.decision_delay_minutes > 120 or self.min_cross_section < 3:
            raise ValueError("Decision delay <=120 minutes; cross section >=3")
        if self.short_window >= self.long_window or self.macd_fast >= self.macd_slow:
            raise ValueError("fast/short window must be smaller")
        if min(self.volatility_window, self.z_window, self.bollinger_window) < 2:
            raise ValueError("dispersion windows must be >=2")


@dataclass(frozen=True)
class Session:
    day: date
    close_at: datetime

    def __post_init__(self):
        if type(self.day) is not date:
            raise ValueError("session must be date")
        object.__setattr__(self,"close_at",utc(self.close_at))


@dataclass(frozen=True)
class Snapshot:
    instruments: Tuple[Instrument, ...]
    sessions: Tuple[Session, ...]
    observations: Tuple[BarObservation, ...]

    def __post_init__(self):
        if not self.instruments or not self.sessions:
            raise ValueError("Universe and sessions must be nonempty")
        if len({i.symbol for i in self.instruments}) != len(self.instruments):
            raise ValueError("Duplicate symbol; one provider per universe")
        if len({(i.source,i.calendar,i.currency) for i in self.instruments}) != 1:
            raise ValueError("One source, calendar and currency per run")
        days = [s.day for s in self.sessions]
        closes = [s.close_at for s in self.sessions]
        if days != sorted(set(days)) or closes != sorted(set(closes)):
            raise ValueError("Sessions must be sorted and unique")
        schedule = dict(zip(days,closes))
        seen = set()
        for o in self.observations:
            key = (o.instrument.symbol,o.bar.session)
            if o.instrument not in self.instruments or o.bar.session not in schedule or key in seen:
                raise ValueError("Invalid/duplicate observation")
            seen.add(key)
            if utc(o.available_at) != schedule[o.bar.session] or utc(o.observed_at) < utc(o.available_at):
                raise ValueError("Invalid observation time or calendar mismatch")

    def payload(self):
        def bar_dict(o):
            b=o.bar
            return {"symbol":o.instrument.symbol,"session":b.session.isoformat(),
                    **{k:str(getattr(b,k)) for k in ("open","high","low","close")},
                    "volume":b.volume,"adjusted_close":str(b.adjusted_close) if b.adjusted_close is not None else None,
                    "available_at":utc(o.available_at).isoformat(),"observed_at":utc(o.observed_at).isoformat()}
        return {"instruments":[asdict(i) for i in sorted(self.instruments,key=lambda x:x.symbol)],
                "sessions":[{"day":s.day.isoformat(),"close_at":s.close_at.isoformat()} for s in self.sessions],
                "observations":[bar_dict(o) for o in sorted(self.observations,key=lambda x:(x.instrument.symbol,x.bar.session))]}

    @classmethod
    def from_payload(cls, payload):
        instruments=tuple(Instrument(**i) for i in payload["instruments"])
        by_symbol={i.symbol:i for i in instruments}
        sessions=tuple(Session(date.fromisoformat(s["day"]),datetime.fromisoformat(s["close_at"])) for s in payload["sessions"])
        observations=[]
        for o in payload["observations"]:
            bar=OHLCV(date.fromisoformat(o["session"]),o["open"],o["high"],o["low"],o["close"],o["volume"],o["adjusted_close"])
            observations.append(BarObservation(by_symbol[o["symbol"]],bar,datetime.fromisoformat(o["available_at"]),datetime.fromisoformat(o["observed_at"])))
        return cls(instruments,sessions,tuple(observations))


@dataclass(frozen=True)
class FeatureRow:
    symbol: str
    session: date
    decision_at: datetime
    known_at: Optional[datetime]
    values: Dict[str, Optional[float]]


@dataclass(frozen=True)
class LabelRow:
    symbol: str
    session: date
    entry_session: date
    exit_session: date
    known_at: datetime
    forward_return: float


@dataclass(frozen=True)
class FeatureRun:
    run_id: str
    snapshot: Snapshot
    spec: FeatureSpec
    engine: str
    features: Tuple[FeatureRow, ...]
    labels: Tuple[LabelRow, ...]

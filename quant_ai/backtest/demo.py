"""Verifiable synthetic split/dividend scenario, with as-traded close prices."""
from datetime import date, datetime, timedelta, timezone
from quant_ai.features.domain import Snapshot, Session, FeatureSpec
from quant_ai.features.pipeline import build_features
from quant_ai.market_data.domain import Instrument, OHLCV, BarObservation, CorporateAction
from .domain import ActionEvent


def corporate_demo():
    instrument = Instrument("DEMO", "fixture", "SYNTH", "USD")
    sessions = tuple(Session(date(2024, 1, d), datetime(2024, 1, d, 21, tzinfo=timezone.utc))
                     for d in (2, 3, 4, 5))
    bars = tuple(BarObservation(instrument, OHLCV(s.day, price, price, price, price, 1000),
                               s.close_at, s.close_at + timedelta(minutes=5))
                 for s, price in zip(sessions, (100, 100, 50, 49)))
    run = build_features(Snapshot((instrument,), sessions, bars), FeatureSpec())
    actions = (ActionEvent(instrument, CorporateAction(sessions[2].day, split_ratio=2)),
               ActionEvent(instrument, CorporateAction(sessions[3].day, dividend=1)))
    return run, actions

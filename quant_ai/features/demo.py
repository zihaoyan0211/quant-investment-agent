"""Deterministic synthetic calendar and OHLCV; no market or profitability claims."""
from datetime import date, datetime, timedelta, timezone
import math
from quant_ai.market_data.domain import Instrument, OHLCV, BarObservation
from .domain import Snapshot,Session


def demo_snapshot(count=90):
    instruments=tuple(Instrument(f"DEMO{i}","fixture","SYNTH","USD") for i in range(5))
    days=[]; d=date(2024,1,2)
    while len(days)<count:
        if d.weekday()<5: days.append(d)
        d+=timedelta(days=1)
    sessions=tuple(Session(d,datetime(d.year,d.month,d.day,21,tzinfo=timezone.utc)) for d in days)
    observations=[]
    for j,i in enumerate(instruments):
        for t,s in enumerate(sessions):
            p=round(70+j*8+(.08+j*.04)*t+3*math.sin(t*.17+j),6)
            b=OHLCV(s.day,p,p+1,p-1,p,1000+t*3+j*90,p)
            observations.append(BarObservation(i,b,s.close_at,s.close_at+timedelta(minutes=5)))
    return Snapshot(instruments,sessions,tuple(observations))

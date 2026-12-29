"""Calendar port; actual holiday/early close rules from exchange_calendars."""
from datetime import date, datetime, timezone
from typing import Protocol, Tuple


class TradingCalendar(Protocol):
    name: str
    def sessions(self, start: date, end: date) -> Tuple[date, ...]: ...
    def close_at(self, session: date) -> datetime: ...


class ExchangeCalendar:
    def __init__(self, name: str):
        import exchange_calendars
        self.name = name
        self._calendar = exchange_calendars.get_calendar(name)

    def sessions(self, start, end):
        if end < start:
            return ()
        # Filter schedule directly to permit weekend-only requests.
        schedule = self._calendar.schedule
        first, last = schedule.index[0].date(), schedule.index[-1].date()
        if start < first or end > last:
            raise ValueError(f"Date outside calendar coverage: {first} .. {last}")
        index = schedule.index
        index = index[(index.date >= start) & (index.date <= end)]
        return tuple(x.date() for x in index)

    def close_at(self, session):
        import pandas as pd
        return self._calendar.session_close(pd.Timestamp(session)).to_pydatetime().astimezone(timezone.utc)

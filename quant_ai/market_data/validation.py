"""Fail closed on invalid rows; identical duplicates are safely collapsed."""
from .domain import MarketBatch


def _deduplicate(rows):
    unique = {}
    for row in rows:
        if row.session in unique and unique[row.session] != row:
            raise ValueError(f"Conflicting duplicate: {row.session}")
        unique[row.session] = row
    return tuple(unique[d] for d in sorted(unique))


def validate_batch(batch, instrument, calendar, start, end, now):
    if batch.instrument != instrument or calendar.name != instrument.calendar:
        raise ValueError("Instrument/calendar mismatch")
    if batch.observed_at > now:
        raise ValueError("Future observation timestamp")
    expected = {d for d in calendar.sessions(start, end) if calendar.close_at(d) <= now}
    bars, actions = _deduplicate(batch.bars), _deduplicate(batch.actions)
    for row in (*bars, *actions):
        if row.session not in expected:
            raise ValueError(f"Unexpected or unfinished session: {row.session}")
        if calendar.close_at(row.session) > batch.observed_at:
            raise ValueError("Observation precedes session close")
    return MarketBatch(instrument, bars, actions, batch.observed_at), tuple(sorted(expected - {b.session for b in bars}))

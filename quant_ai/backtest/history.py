"""Bounded, decision-time return windows for allocation extensions.

Only adjacent sessions with observations known by their own deadlines are
eligible. Raw fixture action schedules are used on the effective date only.
"""
from datetime import timedelta
from .domain import ReturnObservation, ONE, ZERO
from quant_ai.features.domain import utc
import math


def causal_returns(sessions, observations, symbols, action_map, spec, delay_minutes,
                   end_index, lookback):
    """Return at most lookback complete daily rows, including decision session.

    'observations' is an engine-private map. No snapshot or future values are
    passed to the allocator. Missing/late bars never bridge a return interval.
    """
    if type(lookback) is not int or lookback <= 0:
        raise ValueError("History lookback must be a positive integer")
    if not 0 <= end_index < len(sessions):
        raise ValueError("Invalid decision session index")
    result = []
    for j in range(max(1, end_index - lookback + 1), end_index + 1):
        previous, current = sessions[j-1], sessions[j]
        rows = []
        known_at = current.close_at
        for symbol in symbols:
            a = observations.get((symbol, previous.day))
            b = observations.get((symbol, current.day))
            if a is None or b is None:
                break
            deadline_a = previous.close_at + timedelta(minutes=delay_minutes)
            deadline_b = current.close_at + timedelta(minutes=delay_minutes)
            if utc(a.observed_at) > deadline_a or utc(b.observed_at) > deadline_b:
                break
            if spec.price_mode == "adjusted_units":
                if a.bar.adjusted_close is None or b.bar.adjusted_close is None:
                    break
                value = b.bar.adjusted_close / a.bar.adjusted_close - ONE
            else:
                action = action_map.get((symbol, current.day))
                ratio = action.split_ratio if action else ONE
                dividend = action.dividend if action else ZERO
                # Holding one pre-split share over this return interval:
                # receive ratio post-split shares plus per-share dividend.
                value = ratio * (b.bar.close + dividend) / a.bar.close - ONE
            if not math.isfinite(float(value)):
                raise ValueError("Invalid historical return")
            rows.append((symbol, float(value)))
            known_at = max(known_at, utc(a.observed_at), utc(b.observed_at))
        if len(rows) == len(symbols):
            result.append(ReturnObservation(current.day, known_at, tuple(rows)))
    return tuple(result)

"""Ingestion and query services (stable entry points for Module 03)."""
from datetime import datetime, timezone
from quant_ai.domain import PriceBar, PriceSeries
from .domain import SyncResult
from .validation import validate_batch


class IngestionService:
    def __init__(self, provider, calendar, repository, clock=lambda: datetime.now(timezone.utc)):
        self.provider, self.calendar, self.repository, self.clock = provider, calendar, repository, clock

    def sync(self, instrument, start, end, *, overlap=5, full=False):
        if start > end or overlap < 0 or instrument.calendar != self.calendar.name:
            raise ValueError("Invalid sync request")
        now = self.clock()
        expected = tuple(d for d in self.calendar.sessions(start, min(end, now.date()))
                         if self.calendar.close_at(d) <= now)
        if not expected:
            return SyncResult(start, end, 0, (), None)
        existing = self.repository.existing_dates(instrument, expected[0], expected[-1])
        gaps = [d for d in expected if d not in existing]
        candidates = gaps + list(expected[-overlap:] if overlap else ())
        if not full and not candidates:
            return SyncResult(start, end, 0, (), None)
        fetch_start = expected[0] if full else min(candidates)
        fetch_end = expected[-1]
        batch = self.provider.fetch(instrument, fetch_start, fetch_end)
        batch, missing = validate_batch(batch, instrument, self.calendar, fetch_start, fetch_end, self.clock())
        # Empty responses never overwrite data; log incomplete successful fetches.
        run_id = self.repository.publish(batch, self.calendar, fetch_start, fetch_end, missing)
        return SyncResult(fetch_start, fetch_end, len(batch.bars), missing, run_id)


class MarketDataService:
    def __init__(self, repository, cache=None):
        self.repository, self.cache = repository, cache

    def bars(self, instrument, start, end):
        if start > end:
            raise ValueError("Invalid range")
        revision = self.repository.revision(instrument) if self.cache else None
        if revision is None:
            return self.repository.read_bars(instrument, start, end)
        key = self.cache.key(instrument, start, end, revision)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        bars = self.repository.read_bars(instrument, start, end)
        # Don't cache if an ingestion committed while reading.
        if self.repository.revision(instrument) == revision:
            self.cache.put(key, bars)
        return bars

    def observations(self, instrument, start, end):
        if start > end:
            raise ValueError("Invalid range")
        return self.repository.read_observations(instrument, start, end)

    def universe_observations(self, instruments, start, end):
        if start > end:
            raise ValueError("Invalid range")
        return self.repository.read_universe_observations(instruments, start, end)

    def actions(self, instrument, start, end):
        if start > end:
            raise ValueError("Invalid range")
        return self.repository.read_actions(instrument, start, end)


class DatabaseMarketDataProvider:
    """Module 01 port adapter: choose close basis explicitly; never mix bases."""
    def __init__(self, service, instrument, *, adjusted=False):
        self.service, self.instrument, self.adjusted = service, instrument, adjusted

    def load(self, request):
        if request.symbol != self.instrument.symbol:
            raise ValueError("Instrument mismatch")
        bars = self.service.bars(self.instrument, request.start, request.end)
        if self.adjusted and any(b.adjusted_close is None for b in bars):
            raise ValueError("Adjusted close unavailable")
        return PriceSeries(request.symbol, tuple(PriceBar(request.symbol, b.session,
                    float(b.adjusted_close if self.adjusted else b.close)) for b in bars),
                    self.instrument.source + (":adjusted" if self.adjusted else ":vendor_close"),
                    self.instrument.currency)

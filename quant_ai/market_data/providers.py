"""Market data provider port and optional Yahoo adapter, no broker access."""
from datetime import date, datetime, timedelta, timezone
from typing import Protocol
from decimal import Decimal
from .domain import Instrument, MarketBatch, OHLCV, CorporateAction, decimal_value


class HistoricalMarketDataProvider(Protocol):
    def fetch(self, instrument: Instrument, start: date, end: date) -> MarketBatch: ...


class YahooMarketDataProvider:
    """Yahoo historical OHLC convention is vendor-native, not guaranteed raw as-traded.
    Adjusted close is a separate vendor-provided field; no auto-adjustment.
    """
    def __init__(self, ticker_factory=None):
        if ticker_factory is None:
            import yfinance as yf
            ticker_factory = yf.Ticker
        self.ticker_factory = ticker_factory

    def fetch(self, instrument, start, end):
        if instrument.source != "yahoo":
            raise ValueError("Yahoo adapter requires source=yahoo")
        ticker = self.ticker_factory(instrument.symbol)
        frame = ticker.history(start=start.isoformat(),
                               end=(end + timedelta(days=1)).isoformat(),
                               interval="1d", auto_adjust=False, actions=True, keepna=True,
                               raise_errors=True, timeout=20)
        metadata = ticker.history_metadata
        if metadata.get("currency") != instrument.currency:
            raise ValueError("Provider currency missing or inconsistent")
        # MVP intentionally supports NYSE/Nasdaq US equities only.
        if instrument.calendar != "XNYS" or metadata.get("exchangeTimezoneName") != "America/New_York":
            raise ValueError("Yahoo MVP requires US equity timezone/XNYS calendar")
        if metadata.get("instrumentType") != "EQUITY":
            raise ValueError("Yahoo MVP requires an equity instrument")
        if metadata.get("exchangeName") not in {"NYQ", "NMS", "NGM", "NCM", "ASE", "PCX", "BTS"}:
            raise ValueError("Unsupported US exchange")
        bars, actions = [], []
        for stamp, row in frame.iterrows():
            session = stamp.tz_convert("America/New_York").date()
            volume = decimal_value(row["Volume"])
            if volume != volume.to_integral_value():
                raise ValueError("Fractional volume unsupported")
            adj = row.get("Adj Close")
            if adj is None or adj != adj:
                adj = None
            bars.append(OHLCV(session, row["Open"], row["High"], row["Low"],
                              row["Close"], int(volume), adj))
            dividend = decimal_value(row.get("Dividends", 0))
            split = decimal_value(row.get("Stock Splits", 0))
            if dividend or split:
                actions.append(CorporateAction(session, dividend, split or Decimal(1)))
        return MarketBatch(instrument, tuple(bars), tuple(actions), datetime.now(timezone.utc))


class CSVHistoricalProvider:
    """Local, fully offline OHLCV fixture provider. Dates are exchange-local."""
    def __init__(self, path):
        self.path = path

    def fetch(self, instrument, start, end):
        import csv
        if instrument.source != "fixture":
            raise ValueError("CSV adapter requires source=fixture")
        bars, actions = [], []
        with open(self.path, encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"symbol", "session", "open", "high", "low", "close", "volume",
                        "adjusted_close", "dividend", "split_ratio"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("Invalid OHLCV CSV headers")
            for row in reader:
                d = date.fromisoformat(row["session"])
                if row["symbol"] != instrument.symbol or not start <= d <= end:
                    continue
                bars.append(OHLCV(d, row["open"], row["high"], row["low"], row["close"],
                                  int(row["volume"]), row["adjusted_close"] or None))
                a = CorporateAction(d, row["dividend"], row["split_ratio"])
                if a.dividend or a.split_ratio != 1:
                    actions.append(a)
        return MarketBatch(instrument, tuple(bars), tuple(actions), datetime.now(timezone.utc))

"""Provider port and local CSV adapter; no network or brokerage access."""
import csv
from datetime import date
from pathlib import Path
from typing import Protocol
from .domain import PriceBar, PriceSeries, ResearchRequest


class MarketDataProvider(Protocol):
    def load(self, request: ResearchRequest) -> PriceSeries:
        ...


class CSVMarketDataProvider:
    def __init__(self, path: Path):
        self.path = path

    def load(self, request: ResearchRequest) -> PriceSeries:
        bars = []
        with self.path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {"symbol", "session", "close"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("CSV must contain symbol, session, close")
            for row in reader:
                if row["symbol"] != request.symbol:
                    continue
                session = date.fromisoformat(row["session"])
                if request.start <= session <= request.end:
                    bars.append(PriceBar(request.symbol, session, float(row["close"])))
        return PriceSeries(request.symbol, tuple(bars), "synthetic_csv", "USD")

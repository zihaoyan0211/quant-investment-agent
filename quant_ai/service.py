"""Use case boundary, to be reused by FastAPI, MCP and LangGraph later."""
from dataclasses import asdict
from typing import Dict, Any
from .config import ResearchConfig
from .domain import ResearchRequest
from .metrics import calculate_metrics
from .providers import MarketDataProvider


class ResearchService:
    def __init__(self, provider: MarketDataProvider, config: ResearchConfig):
        self.provider = provider
        self.config = config

    def run(self, request: ResearchRequest) -> Dict[str, Any]:
        series = self.provider.load(request)
        metrics = calculate_metrics(series, self.config)
        return {
            "schema_version": "1.0",
            "symbol": series.symbol,
            "source": series.source,
            "currency": series.currency,
            "requested_start": request.start.isoformat(),
            "requested_end": request.end.isoformat(),
            "actual_start": series.bars[0].session.isoformat(),
            "actual_end": series.bars[-1].session.isoformat(),
            "config": asdict(self.config),
            "metrics": asdict(metrics),
            "limitations": [
                ("Synthetic daily close data; not real market data." if series.source == "synthetic_csv"
                 else "Vendor-sourced daily closes; revisions and availability may limit historical use."),
                "Price-only descriptive statistics; no dividends, fees or trading.",
                "Annualized estimates from a tiny sample are unstable.",
            ],
        }

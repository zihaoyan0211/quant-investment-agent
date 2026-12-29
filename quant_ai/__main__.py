import argparse
from datetime import date
import json
from pathlib import Path
from .config import ResearchConfig
from .domain import ResearchRequest
from .providers import CSVMarketDataProvider
from .service import ResearchService


def main():
    parser = argparse.ArgumentParser(description="Offline quantitative research demo")
    parser.add_argument("--csv", type=Path, default=Path("data/synthetic_prices.csv"))
    parser.add_argument("--symbol", default="DEMO")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 1, 2))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 1, 10))
    args = parser.parse_args()
    try:
        request = ResearchRequest(args.symbol, args.start, args.end)
        service = ResearchService(CSVMarketDataProvider(args.csv), ResearchConfig())
        report = service.run(request)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

import argparse
from dataclasses import asdict
from datetime import date
import json
from .config import MarketSettings
from .domain import Instrument
from .db import make_sessions
from .repository import MarketRepository
from .calendar import ExchangeCalendar
from .providers import YahooMarketDataProvider, CSVHistoricalProvider
from .service import IngestionService, MarketDataService


def main():
    parser = argparse.ArgumentParser(description="Research-only daily market data")
    parser.add_argument("command", choices=["sync", "bars", "actions"])
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--source", choices=["yahoo", "fixture"], default="yahoo")
    parser.add_argument("--csv", default="data/synthetic_ohlcv.csv")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--overlap", type=int, default=5)
    args = parser.parse_args()
    try:
        settings = MarketSettings.from_env()
        instrument = Instrument(args.symbol, args.source, "XNYS", "USD")
        sessions = make_sessions(settings.database_url)
        repo = MarketRepository(sessions)
        try:
            if args.command == "sync":
                provider = YahooMarketDataProvider() if args.source == "yahoo" else CSVHistoricalProvider(args.csv)
                result = IngestionService(provider, ExchangeCalendar("XNYS"), repo).sync(
                    instrument, args.start, args.end, overlap=args.overlap, full=args.full)
                print(json.dumps(asdict(result), default=str, indent=2))
                return 2 if result.missing else 0
            cache = None
            if settings.redis_url:
                from redis import Redis
                from .cache import RedisBarCache
                cache = RedisBarCache(Redis.from_url(settings.redis_url, socket_timeout=2,
                                      socket_connect_timeout=2), settings.cache_ttl)
            service = MarketDataService(repo, cache)
            result = getattr(service, args.command)(instrument, args.start, args.end)
            print(json.dumps([asdict(b) for b in result], default=str, indent=2))
            return 0
        finally:
            sessions.kw["bind"].dispose()
    except (ValueError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

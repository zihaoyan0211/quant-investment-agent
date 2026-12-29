from dataclasses import dataclass
import os


@dataclass(frozen=True)
class MarketSettings:
    database_url: str
    redis_url: str = ""
    cache_ttl: int = 300

    @classmethod
    def from_env(cls):
        url = os.environ.get("DATABASE_URL")
        if not url or not url.startswith("postgresql+psycopg://"):
            raise ValueError("Set DATABASE_URL (postgresql+psycopg://...)")
        ttl = int(os.environ.get("MARKET_CACHE_TTL", "300"))
        if ttl <= 0:
            raise ValueError("Cache TTL must be positive")
        return cls(url, os.environ.get("REDIS_URL", ""), ttl)

"""Best-effort Redis cache; DB revision namespacing prevents stale post-commit hits."""
import json
import logging
from dataclasses import asdict
from datetime import date
from redis.exceptions import RedisError
from .domain import OHLCV

log = logging.getLogger(__name__)


class RedisBarCache:
    def __init__(self, client, ttl=300):
        if ttl <= 0:
            raise ValueError("Positive TTL required")
        self.client, self.ttl = client, ttl

    @staticmethod
    def key(i, start, end, revision):
        return f"quant:bars:v1:{i.source}:{i.symbol}:{i.currency}:{i.calendar}:{start}:{end}:{revision}"

    def get(self, key):
        try:
            raw = self.client.get(key)
            if raw is None:
                return None
            return tuple(OHLCV(**dict(r, session=date.fromisoformat(r["session"]))) for r in json.loads(raw))
        except (RedisError, ValueError, TypeError, KeyError, ArithmeticError):
            log.warning("Market cache read failed; falling back to database")
            return None

    def put(self, key, bars):
        try:
            self.client.set(key, json.dumps([asdict(b) for b in bars], default=str), ex=self.ttl)
        except RedisError:
            log.warning("Market cache write failed")

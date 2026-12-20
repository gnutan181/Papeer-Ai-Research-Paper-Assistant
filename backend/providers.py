"""Limits shared by every process through Redis: request rates, pauses during
an outage, and usage counters.

Redis holds nothing here that matters after a restart. When it is down, these
helpers allow the call: the callers have their own retries and timeouts.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from functools import lru_cache

import redis

from backend.config import load_server_settings

logger = logging.getLogger(__name__)
PREFIX = "papeer:"
USAGE_TTL_SECONDS = 35 * 24 * 3600
MAX_PAUSE_SECONDS = 15 * 60
PAUSE_SECONDS = 30

# Hands out evenly spaced places. Uses the clock of Redis, so processes on
# different machines agree.
_RESERVE = """
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
local slot = math.max(now, tonumber(redis.call('GET', KEYS[1]) or 0))
redis.call('SET', KEYS[1], slot + ARGV[1], 'PX', math.ceil(slot - now + ARGV[1] + 1000))
return slot - now
"""


@lru_cache(maxsize=1)
def get_redis() -> redis.Redis:
    return redis.Redis.from_url(
        load_server_settings().redis_url,
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=10,
        health_check_interval=30,
    )


def reserve_call(name: str, per_minute: int) -> float | None:
    """Seconds to wait before calling ``name``; None when Redis cannot say."""
    if per_minute <= 0:
        return 0.0
    try:
        interval = round(60_000 / per_minute)
        return int(get_redis().eval(_RESERVE, 1, f"{PREFIX}rate:{name}", interval)) / 1000
    except Exception as exc:  # noqa: BLE001
        logger.warning("Shared rate limit unavailable (%s)", type(exc).__name__)
        return None


def pause(provider: str, retry_after: float | None) -> None:
    """Tell every worker to leave a struggling provider alone for a while."""
    seconds = min(max(retry_after or PAUSE_SECONDS, 1), MAX_PAUSE_SECONDS)
    try:
        key = f"{PREFIX}pause:{provider}"
        client = get_redis()
        if client.pttl(key) < seconds * 1000:  # never shorten a longer pause
            client.set(key, int(time.time() + seconds), px=int(seconds * 1000))
    except redis.RedisError as exc:
        logger.warning("Could not share a provider pause (%s)", type(exc).__name__)


def paused_for(*providers: str) -> float:
    """Seconds until all of these providers may be called again."""
    try:
        left = [get_redis().pttl(f"{PREFIX}pause:{name}") for name in providers]
        return max(0, *left) / 1000
    except redis.RedisError:
        return 0.0


def record_usage(provider: str, model: str, **amounts: int) -> None:
    """Count calls, tokens and 429s per day. Never raises."""
    key = f"{PREFIX}usage:{datetime.now(UTC):%Y-%m-%d}"
    try:
        with get_redis().pipeline(transaction=False) as pipe:
            for name, amount in amounts.items():
                if amount:
                    pipe.hincrby(key, f"{provider}|{model}|{name}", amount)
            pipe.expire(key, USAGE_TTL_SECONDS)
            pipe.execute()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Usage not recorded (%s)", type(exc).__name__)


def usage_today() -> dict[tuple[str, str, str], int]:
    rows = get_redis().hgetall(f"{PREFIX}usage:{datetime.now(UTC):%Y-%m-%d}")
    return {tuple(name.split("|", 2)): int(value) for name, value in rows.items()}


# ── Dispatcher wake-ups and worker presence ───────────────────────────────────

_WAKE = f"{PREFIX}dispatcher:wake"


def wake_dispatcher() -> None:
    """Best effort: without it the dispatcher finds the work by itself, later."""
    try:
        client = get_redis()
        client.lpush(_WAKE, 1)
        client.ltrim(_WAKE, 0, 0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not wake the dispatcher (%s)", type(exc).__name__)


def wait_for_wake(seconds: float) -> bool:
    """Sleep for at most a few seconds; True when somebody called."""
    return bool(get_redis().brpop([_WAKE], timeout=max(seconds, 0.1)))


def announce_worker(name: str, slots: int, ttl: int = 90) -> None:
    get_redis().set(f"{PREFIX}worker:{name}", slots, ex=ttl)


def worker_slots() -> int:
    client = get_redis()
    keys = [*client.scan_iter(f"{PREFIX}worker:*", count=100)]
    return sum(int(value) for value in client.mget(keys) if value) if keys else 0

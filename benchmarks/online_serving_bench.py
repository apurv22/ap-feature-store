"""Benchmark script for online feature serving latency."""

import statistics
import time

import msgpack
import redis

from featurestore.config import get_settings
from featurestore.store.online.redis_store import RedisOnlineStore


def setup_test_data(store: RedisOnlineStore, client: redis.Redis, n_entities: int = 1000) -> list[str]:
    """Populate Redis with test feature data."""
    entity_ids = [f"entity_{i}" for i in range(n_entities)]
    pipe = client.pipeline()
    for eid in entity_ids:
        key = f"feature:bench_view:{eid}"
        value = msgpack.packb({
            "feature_a": 1.23,
            "feature_b": 456,
            "feature_c": "hello",
            "feature_d": True,
            "feature_e": 7.89,
        })
        pipe.set(key, value)
        pipe.expire(key, 3600)
    pipe.execute()
    return entity_ids


def bench_single_reads(store: RedisOnlineStore, entity_ids: list[str], n_iterations: int = 1000) -> dict[str, float]:
    """Benchmark single-entity feature reads."""
    latencies = []
    for i in range(n_iterations):
        eid = entity_ids[i % len(entity_ids)]
        start = time.perf_counter()
        store.read_online_features("bench_view", [eid], ["feature_a", "feature_b", "feature_c"])
        elapsed = (time.perf_counter() - start) * 1000  # ms
        latencies.append(elapsed)
    return {
        "operation": "single_read",
        "iterations": n_iterations,
        "p50_ms": round(statistics.median(latencies), 3),
        "p95_ms": round(sorted(latencies)[int(n_iterations * 0.95)], 3),
        "p99_ms": round(sorted(latencies)[int(n_iterations * 0.99)], 3),
        "mean_ms": round(statistics.mean(latencies), 3),
    }


def bench_batch_reads(store: RedisOnlineStore, entity_ids: list[str], batch_size: int = 50, n_iterations: int = 200) -> dict[str, float]:
    """Benchmark batch feature reads."""
    latencies = []
    for i in range(n_iterations):
        offset = (i * batch_size) % len(entity_ids)
        batch = entity_ids[offset:offset + batch_size]
        start = time.perf_counter()
        store.read_online_features("bench_view", batch, ["feature_a", "feature_b", "feature_c"])
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)
    return {
        "operation": f"batch_read (batch_size={batch_size})",
        "iterations": n_iterations,
        "p50_ms": round(statistics.median(latencies), 3),
        "p95_ms": round(sorted(latencies)[int(n_iterations * 0.95)], 3),
        "p99_ms": round(sorted(latencies)[int(n_iterations * 0.99)], 3),
        "mean_ms": round(statistics.mean(latencies), 3),
    }


def main() -> None:
    """Run online serving benchmarks."""
    settings = get_settings()
    store = RedisOnlineStore(settings.redis_url)
    client = redis.from_url(settings.redis_url)

    print("Setting up test data...")
    entity_ids = setup_test_data(store, client, n_entities=1000)

    print("\nRunning benchmarks...\n")

    results = [
        bench_single_reads(store, entity_ids),
        bench_batch_reads(store, entity_ids, batch_size=10),
        bench_batch_reads(store, entity_ids, batch_size=50),
        bench_batch_reads(store, entity_ids, batch_size=100),
    ]

    for r in results:
        print(f"  {r['operation']}:")
        print(f"    iterations: {r['iterations']}")
        print(f"    p50: {r['p50_ms']}ms  p95: {r['p95_ms']}ms  p99: {r['p99_ms']}ms  mean: {r['mean_ms']}ms")
        print()

    # Cleanup
    pipe = client.pipeline()
    for eid in entity_ids:
        pipe.delete(f"feature:bench_view:{eid}")
    pipe.execute()
    client.close()
    print("Done. Test data cleaned up.")


if __name__ == "__main__":
    main()

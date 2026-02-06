#!/usr/bin/env python3
"""
RBSP Vector Search Performance Benchmarks.

Six benchmark tracks:

1. **Binary quantization speed** -- quantize and search 1K-10K vectors.
2. **HNSW build speed** -- insert 100, 1K, 10K vectors.
3. **HNSW search speed** -- query against 1K, 5K, 10K vector indices.
4. **Recall@10** -- HNSW recall vs exact brute-force.
5. **Hybrid mode** -- binary pre-filter + exact rerank speed and recall.
6. **Dimension scaling** -- how dim=32/64/128 affects performance.

Usage:
    python -m benchmarks.benchmark_vector
"""

import math
import os
import random
import statistics
import sys
import time

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))

from rbsp.core.hnsw import HNSWConfig, HNSWIndex, l2_distance
from rbsp.core.quantize import BinaryQuantizer, hamming_distance
from rbsp.indexer.vector_store import VectorStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _random_vector(dim, rng):
    """Generate a random unit-ish vector."""
    v = [rng.gauss(0, 1) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in v))
    if norm > 0:
        v = [x / norm for x in v]
    return v


def _format_time(seconds):
    """Format seconds into readable string."""
    if seconds >= 1.0:
        return f"{seconds:.2f}s"
    if seconds >= 0.001:
        return f"{seconds * 1000:.1f}ms"
    return f"{seconds * 1_000_000:.0f}us"


def _divider(char="=", width=80):
    print(char * width)


def _recall_at_k(exact_ids, approx_ids):
    """Compute recall@k: fraction of exact top-K found in approximate top-K."""
    if not exact_ids:
        return 1.0
    return len(set(exact_ids) & set(approx_ids)) / len(exact_ids)


# ---------------------------------------------------------------------------
# Benchmark 1: Binary Quantization Speed
# ---------------------------------------------------------------------------


def benchmark_binary_quantization():
    """Benchmark binary quantization: fit, quantize, search."""
    print()
    _divider()
    print("  Benchmark 1: Binary Quantization Speed")
    _divider()
    print()

    dim = 64
    rng = random.Random(42)
    sizes = [1000, 5000, 10000]

    header = (
        f"{'Vectors':>10} | {'Fit':>10} | {'Quantize All':>14} | "
        f"{'Search (k=10)':>14} | {'Ops/sec':>10}"
    )
    print(header)
    print("-" * len(header))

    for n in sizes:
        vecs = [_random_vector(dim, rng) for _ in range(n)]

        bq = BinaryQuantizer(dim)

        # Fit
        t0 = time.perf_counter()
        bq.fit(vecs)
        fit_time = time.perf_counter() - t0

        # Quantize all
        t0 = time.perf_counter()
        ids = [f"v_{i}" for i in range(n)]
        bq.batch_insert(ids, vecs)
        quant_time = time.perf_counter() - t0

        # Search
        num_queries = 100
        query = _random_vector(dim, rng)
        t0 = time.perf_counter()
        for _ in range(num_queries):
            bq.search(query, k=10)
        search_time = time.perf_counter() - t0
        avg_search = search_time / num_queries
        ops_per_sec = num_queries / search_time if search_time > 0 else 0

        print(
            f"{n:>10} | "
            f"{_format_time(fit_time):>10} | "
            f"{_format_time(quant_time):>14} | "
            f"{_format_time(avg_search):>14} | "
            f"{ops_per_sec:>8.0f}/s"
        )

    print()


# ---------------------------------------------------------------------------
# Benchmark 2: HNSW Build Speed
# ---------------------------------------------------------------------------


def benchmark_hnsw_build():
    """Benchmark HNSW index build time."""
    print()
    _divider()
    print("  Benchmark 2: HNSW Build Speed")
    _divider()
    print()

    dim = 64
    rng = random.Random(42)
    sizes = [100, 1000, 5000]

    header = f"{'Vectors':>10} | {'Build Time':>12} | {'Inserts/sec':>12}"
    print(header)
    print("-" * len(header))

    results = []
    for n in sizes:
        vecs = [_random_vector(dim, rng) for _ in range(n)]

        cfg = HNSWConfig(M=16, ef_construction=100, distance="l2")
        idx = HNSWIndex(cfg)

        t0 = time.perf_counter()
        for i, v in enumerate(vecs):
            idx.insert(f"v_{i}", v)
        elapsed = time.perf_counter() - t0

        ips = n / elapsed if elapsed > 0 else 0
        results.append({"n": n, "time": elapsed, "ips": ips})

        print(
            f"{n:>10} | "
            f"{_format_time(elapsed):>12} | "
            f"{ips:>10.0f}/s"
        )

    print()

    if len(results) >= 2:
        first, last = results[0], results[-1]
        size_ratio = last["n"] / first["n"]
        time_ratio = last["time"] / first["time"] if first["time"] > 0 else 0
        print(f"  Scaling: {size_ratio:.0f}x vectors -> {time_ratio:.1f}x build time")
        expected = size_ratio * math.log(last["n"]) / math.log(max(first["n"], 2))
        if time_ratio < expected * 1.2:
            print(f"  Verdict: O(n log n) scaling (expected)")
        else:
            print(f"  Verdict: SUPER-LOG ({time_ratio / size_ratio:.1f}x overhead)")

    print()
    return results


# ---------------------------------------------------------------------------
# Benchmark 3: HNSW Search Speed
# ---------------------------------------------------------------------------


def benchmark_hnsw_search():
    """Benchmark HNSW search latency."""
    print()
    _divider()
    print("  Benchmark 3: HNSW Search Speed")
    _divider()
    print()

    dim = 64
    rng = random.Random(42)
    sizes = [1000, 5000, 10000]
    num_queries = 200

    header = (
        f"{'Vectors':>10} | {'Avg Latency':>12} | {'Median':>10} | "
        f"{'p99':>10} | {'QPS':>10}"
    )
    print(header)
    print("-" * len(header))

    for n in sizes:
        vecs = [_random_vector(dim, rng) for _ in range(n)]

        cfg = HNSWConfig(M=16, ef_construction=100, ef_search=50, distance="l2")
        idx = HNSWIndex(cfg)
        for i, v in enumerate(vecs):
            idx.insert(f"v_{i}", v)

        # Warm-up
        for _ in range(10):
            idx.search(_random_vector(dim, rng), k=10)

        # Measure
        timings = []
        for _ in range(num_queries):
            q = _random_vector(dim, rng)
            t0 = time.perf_counter()
            idx.search(q, k=10)
            timings.append(time.perf_counter() - t0)

        avg = statistics.mean(timings)
        med = statistics.median(timings)
        p99 = sorted(timings)[int(len(timings) * 0.99)]
        qps = 1.0 / avg if avg > 0 else 0

        print(
            f"{n:>10} | "
            f"{_format_time(avg):>12} | "
            f"{_format_time(med):>10} | "
            f"{_format_time(p99):>10} | "
            f"{qps:>8.0f}/s"
        )

    print()


# ---------------------------------------------------------------------------
# Benchmark 4: Recall@10
# ---------------------------------------------------------------------------


def benchmark_recall():
    """Benchmark HNSW recall@10 vs exact brute-force."""
    print()
    _divider()
    print("  Benchmark 4: HNSW Recall@10 vs Exact")
    _divider()
    print()

    rng = random.Random(42)
    configs = [
        (32, 1000),
        (64, 1000),
        (64, 5000),
        (128, 1000),
    ]
    num_queries = 50

    header = f"{'Dim':>6} | {'Vectors':>8} | {'Recall@10':>10} | {'Avg':>10} | {'Min':>10}"
    print(header)
    print("-" * len(header))

    for dim, n in configs:
        vecs = [_random_vector(dim, rng) for _ in range(n)]

        cfg = HNSWConfig(M=16, ef_construction=200, ef_search=100, distance="l2")
        idx = HNSWIndex(cfg)
        for i, v in enumerate(vecs):
            idx.insert(f"v_{i}", v)

        recalls = []
        for _ in range(num_queries):
            q = _random_vector(dim, rng)

            # Exact brute-force
            exact = sorted(
                [(f"v_{i}", l2_distance(q, vecs[i])) for i in range(n)],
                key=lambda x: x[1],
            )[:10]
            exact_ids = [id_ for id_, _ in exact]

            # HNSW
            approx = idx.search(q, k=10)
            approx_ids = [id_ for id_, _ in approx]

            recalls.append(_recall_at_k(exact_ids, approx_ids))

        avg_recall = statistics.mean(recalls)
        min_recall = min(recalls)

        print(
            f"{dim:>6} | "
            f"{n:>8} | "
            f"{avg_recall:>9.2%} | "
            f"{avg_recall:>9.3f} | "
            f"{min_recall:>9.3f}"
        )

    print()


# ---------------------------------------------------------------------------
# Benchmark 5: Hybrid Mode (Binary Pre-filter + Exact Rerank)
# ---------------------------------------------------------------------------


def benchmark_hybrid():
    """Benchmark hybrid search: binary pre-filter -> exact rerank."""
    print()
    _divider()
    print("  Benchmark 5: Hybrid Mode (Binary Pre-filter + Exact Rerank)")
    _divider()
    print()

    dim = 64
    rng = random.Random(42)
    sizes = [1000, 5000, 10000]
    num_queries = 100

    header = (
        f"{'Vectors':>10} | {'Hybrid Lat':>12} | {'Exact Lat':>12} | "
        f"{'Speedup':>8} | {'Recall@10':>10}"
    )
    print(header)
    print("-" * len(header))

    for n in sizes:
        vecs = [_random_vector(dim, rng) for _ in range(n)]
        ids = [f"v_{i}" for i in range(n)]

        vs = VectorStore(dim=dim, distance="l2")
        vs.batch_insert(ids, vecs)

        # Warm-up
        for _ in range(5):
            vs.search(_random_vector(dim, rng), k=10, mode="hybrid")
            vs.search(_random_vector(dim, rng), k=10, mode="exact")

        hybrid_times = []
        exact_times = []
        recalls = []

        for _ in range(num_queries):
            q = _random_vector(dim, rng)

            t0 = time.perf_counter()
            exact_res = vs.search(q, k=10, mode="exact")
            exact_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            hybrid_res = vs.search(q, k=10, mode="hybrid")
            hybrid_times.append(time.perf_counter() - t0)

            exact_ids = [id_ for id_, _ in exact_res]
            hybrid_ids = [id_ for id_, _ in hybrid_res]
            recalls.append(_recall_at_k(exact_ids, hybrid_ids))

        avg_hybrid = statistics.mean(hybrid_times)
        avg_exact = statistics.mean(exact_times)
        speedup = avg_exact / avg_hybrid if avg_hybrid > 0 else 0
        avg_recall = statistics.mean(recalls)

        print(
            f"{n:>10} | "
            f"{_format_time(avg_hybrid):>12} | "
            f"{_format_time(avg_exact):>12} | "
            f"{speedup:>7.1f}x | "
            f"{avg_recall:>9.2%}"
        )

    print()


# ---------------------------------------------------------------------------
# Benchmark 6: Dimension Scaling
# ---------------------------------------------------------------------------


def benchmark_dimension_scaling():
    """Benchmark how dimensionality affects HNSW build and search."""
    print()
    _divider()
    print("  Benchmark 6: Dimension Scaling (HNSW)")
    _divider()
    print()

    rng = random.Random(42)
    dims = [32, 64, 128]
    n = 2000
    num_queries = 100

    header = (
        f"{'Dim':>6} | {'Build':>10} | {'Search (avg)':>14} | "
        f"{'Recall@10':>10} | {'Inserts/sec':>12}"
    )
    print(header)
    print("-" * len(header))

    for dim in dims:
        vecs = [_random_vector(dim, rng) for _ in range(n)]

        cfg = HNSWConfig(M=16, ef_construction=100, ef_search=50, distance="l2")
        idx = HNSWIndex(cfg)

        t0 = time.perf_counter()
        for i, v in enumerate(vecs):
            idx.insert(f"v_{i}", v)
        build_time = time.perf_counter() - t0
        ips = n / build_time if build_time > 0 else 0

        # Search
        search_times = []
        recalls = []
        for _ in range(num_queries):
            q = _random_vector(dim, rng)

            # HNSW
            t0 = time.perf_counter()
            approx = idx.search(q, k=10)
            search_times.append(time.perf_counter() - t0)
            approx_ids = [id_ for id_, _ in approx]

            # Exact
            exact = sorted(
                [(f"v_{i}", l2_distance(q, vecs[i])) for i in range(n)],
                key=lambda x: x[1],
            )[:10]
            exact_ids = [id_ for id_, _ in exact]
            recalls.append(_recall_at_k(exact_ids, approx_ids))

        avg_search = statistics.mean(search_times)
        avg_recall = statistics.mean(recalls)

        print(
            f"{dim:>6} | "
            f"{_format_time(build_time):>10} | "
            f"{_format_time(avg_search):>14} | "
            f"{avg_recall:>9.2%} | "
            f"{ips:>10.0f}/s"
        )

    print()


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _print_summary():
    print()
    _divider("#")
    print("  SUMMARY")
    _divider("#")
    print()
    print("  Binary quantization: ultra-fast Hamming distance (O(1) per comparison)")
    print("  HNSW: O(log n) approximate nearest neighbour with high recall")
    print("  Hybrid: binary pre-filter + exact rerank for speed + accuracy")
    print("  All components: zero external dependencies, pure Python")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    """Run the full vector search benchmark suite."""
    print()
    print("#" * 80)
    print("  RBSP Vector Search Performance Benchmarks")
    print(f"  Python {sys.version.split()[0]} | {sys.platform}")
    print("#" * 80)

    t_start = time.perf_counter()

    benchmark_binary_quantization()
    benchmark_hnsw_build()
    benchmark_hnsw_search()
    benchmark_recall()
    benchmark_hybrid()
    benchmark_dimension_scaling()
    _print_summary()

    total = time.perf_counter() - t_start
    print(f"  Total benchmark time: {_format_time(total)}")
    print()
    _divider()
    print("  All vector benchmarks complete.")
    _divider()
    print()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
RBSP Indexing Performance Benchmarks.

Measures:
    - File indexing throughput (files/second) at various file sizes
    - Signature generation speed
    - Bloom filter check speed (1M checks)
    - Registry lookup speed (insert 100K, lookup 10K random)

Usage:
    python benchmarks/benchmark_index.py
"""

import os
import random
import shutil
import statistics
import string
import sys
import tempfile
import time

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))

from rbsp.core.bloom import BloomFilter, CountingBloomFilter
from rbsp.core.encoding import NaturalSignature
from rbsp.core.lsh import LSHIndex, MinHasher, ngram_shingles
from rbsp.core.registry import SignatureRegistry
from rbsp.core.signature import SignatureGenerator, rbsp_hash


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_text(rng: random.Random, size_bytes: int) -> str:
    """Generate random text of approximately the given byte size."""
    words = []
    current_size = 0
    vocab = (
        "authentication database query handler middleware token session "
        "controller service endpoint request response schema migration "
        "connection pool cursor transaction index table column foreign "
        "primary key select insert update delete join parse format "
        "convert validate sanitize encode decode compress hash cache"
    ).split()
    while current_size < size_bytes:
        word = rng.choice(vocab)
        words.append(word)
        current_size += len(word) + 1  # +1 for space
    return " ".join(words)


def _format_ns(ns: float) -> str:
    """Format nanoseconds into a human-readable string."""
    if ns >= 1_000_000_000:
        return f"{ns / 1_000_000_000:.2f} s"
    if ns >= 1_000_000:
        return f"{ns / 1_000_000:.2f} ms"
    if ns >= 1_000:
        return f"{ns / 1_000:.1f} us"
    return f"{ns:.0f} ns"


def _format_rate(value: float, unit: str) -> str:
    """Format a rate value with commas."""
    if value >= 1_000_000:
        return f"{value:,.0f} {unit}"
    if value >= 1_000:
        return f"{value:,.1f} {unit}"
    return f"{value:.2f} {unit}"


# ---------------------------------------------------------------------------
# Benchmark: Signature generation speed
# ---------------------------------------------------------------------------

def benchmark_signature_generation() -> None:
    """Benchmark signature generation at various content sizes."""
    print("=" * 70)
    print("  Benchmark: Signature Generation Speed")
    print("=" * 70)

    rng = random.Random(42)
    gen = SignatureGenerator()
    sizes = [
        ("1 KB", 1024),
        ("4 KB", 4096),
        ("10 KB", 10240),
        ("50 KB", 51200),
    ]

    header = f"{'Content Size':>14} | {'Iterations':>10} | {'Avg Time':>12} | {'Throughput':>18}"
    print(header)
    print("-" * len(header))

    for label, size in sizes:
        content = _random_text(rng, size)
        iterations = max(100, 10000 // (size // 1024))

        # Warm-up
        for _ in range(5):
            gen.generate(content)

        timings = []
        for _ in range(iterations):
            start = time.perf_counter_ns()
            gen.generate(content)
            elapsed = time.perf_counter_ns() - start
            timings.append(elapsed)

        avg_ns = statistics.mean(timings)
        throughput_mb = (size / 1_048_576) / (avg_ns / 1_000_000_000) if avg_ns > 0 else 0

        print(
            f"{label:>14} | "
            f"{iterations:>10,} | "
            f"{_format_ns(avg_ns):>12} | "
            f"{_format_rate(throughput_mb, 'MB/s'):>18}"
        )

    print()


# ---------------------------------------------------------------------------
# Benchmark: RBSP hash speed
# ---------------------------------------------------------------------------

def benchmark_hash_speed() -> None:
    """Benchmark raw RBSP hash function speed."""
    print("=" * 70)
    print("  Benchmark: RBSP Hash Speed")
    print("=" * 70)

    rng = random.Random(42)
    sizes = [64, 256, 1024, 4096]
    iterations = 1000

    header = f"{'Data Size':>12} | {'Iterations':>10} | {'Avg Time':>12} | {'Throughput':>18}"
    print(header)
    print("-" * len(header))

    for size in sizes:
        data = bytes(rng.getrandbits(8) for _ in range(size))

        # Warm-up
        for _ in range(100):
            rbsp_hash(data)

        timings = []
        for _ in range(iterations):
            start = time.perf_counter_ns()
            rbsp_hash(data)
            elapsed = time.perf_counter_ns() - start
            timings.append(elapsed)

        avg_ns = statistics.mean(timings)
        throughput_mb = (size / 1_048_576) / (avg_ns / 1_000_000_000) if avg_ns > 0 else 0

        print(
            f"{size:>10,} B | "
            f"{iterations:>10,} | "
            f"{_format_ns(avg_ns):>12} | "
            f"{_format_rate(throughput_mb, 'MB/s'):>18}"
        )

    print()


# ---------------------------------------------------------------------------
# Benchmark: Bloom filter speed
# ---------------------------------------------------------------------------

def benchmark_bloom_filter() -> None:
    """Benchmark bloom filter insertion and membership check speed."""
    print("=" * 70)
    print("  Benchmark: Bloom Filter (100K operations)")
    print("=" * 70)

    total_ops = 100_000

    # Standard bloom filter
    bf = BloomFilter(expected_items=total_ops, fp_rate=0.01)

    # Insert
    start = time.perf_counter_ns()
    for i in range(total_ops):
        bf.add(i)
    insert_total_ns = time.perf_counter_ns() - start
    insert_avg_ns = insert_total_ns / total_ops

    # Positive lookups (items that exist)
    start = time.perf_counter_ns()
    for i in range(total_ops):
        _ = i in bf
    pos_total_ns = time.perf_counter_ns() - start
    pos_avg_ns = pos_total_ns / total_ops

    # Negative lookups (items that do NOT exist)
    start = time.perf_counter_ns()
    for i in range(total_ops, total_ops * 2):
        _ = i in bf
    neg_total_ns = time.perf_counter_ns() - start
    neg_avg_ns = neg_total_ns / total_ops

    header = f"{'Operation':>22} | {'Total Time':>12} | {'Avg/Op':>12} | {'Ops/s':>14}"
    print(header)
    print("-" * len(header))

    for label, total_ns, avg_ns in [
        ("Insert (1M)", insert_total_ns, insert_avg_ns),
        ("Positive check (1M)", pos_total_ns, pos_avg_ns),
        ("Negative check (1M)", neg_total_ns, neg_avg_ns),
    ]:
        ops_per_sec = 1_000_000_000 / avg_ns if avg_ns > 0 else 0
        print(
            f"{label:>22} | "
            f"{_format_ns(total_ns):>12} | "
            f"{_format_ns(avg_ns):>12} | "
            f"{ops_per_sec:>12,.0f}/s"
        )

    print(f"\n  Filter size: {bf.num_bits:,} bits ({bf.num_bits // 8:,} bytes)")
    print(f"  Hash functions: {bf.num_hashes}")
    print(f"  Est. FP rate: {bf.estimated_fp_rate:.6f}")
    print()


# ---------------------------------------------------------------------------
# Benchmark: Registry lookup speed
# ---------------------------------------------------------------------------

def benchmark_registry_lookup() -> None:
    """Benchmark registry insertion and lookup with 10K entries."""
    print("=" * 70)
    print("  Benchmark: Signature Registry (10K entries)")
    print("=" * 70)

    rng = random.Random(42)
    gen = SignatureGenerator()
    registry = SignatureRegistry()

    insert_count = 10_000
    lookup_count = 1_000

    # Generate signatures
    print(f"  Generating {insert_count:,} signatures...", end=" ", flush=True)
    entries = []
    for i in range(insert_count):
        content = f"content-{i}-{rng.randint(0, 999999)}"
        sig = gen.generate(content)
        sig_id = f"sig-{i:06d}"
        entries.append((sig_id, sig))
    print("done")

    # Benchmark: bulk insert
    start = time.perf_counter_ns()
    registry.bulk_add(entries)
    insert_total_ns = time.perf_counter_ns() - start
    insert_avg_ns = insert_total_ns / insert_count

    # Benchmark: random lookups
    lookup_ids = [f"sig-{rng.randint(0, insert_count - 1):06d}" for _ in range(lookup_count)]

    # Warm-up
    for sid in lookup_ids[:100]:
        registry.get(sid)

    timings = []
    for sid in lookup_ids:
        start = time.perf_counter_ns()
        result = registry.get(sid)
        elapsed = time.perf_counter_ns() - start
        timings.append(elapsed)
        assert result is not None, f"Lookup failed for {sid}"

    avg_ns = statistics.mean(timings)
    median_ns = statistics.median(timings)
    sorted_times = sorted(timings)
    p99_ns = sorted_times[int(len(sorted_times) * 0.99)]

    # Benchmark: path-based lookup
    for i, (sid, sig) in enumerate(entries[:1000]):
        registry.add(sid, sig, source_path=f"/fake/path/file_{i}.py")

    path_timings = []
    for i in range(1000):
        path = f"/fake/path/file_{rng.randint(0, 999)}.py"
        start = time.perf_counter_ns()
        registry.get_by_path(path)
        elapsed = time.perf_counter_ns() - start
        path_timings.append(elapsed)

    path_avg_ns = statistics.mean(path_timings)

    header = f"{'Operation':>22} | {'Count':>8} | {'Avg Time':>12} | {'Median':>12} | {'p99':>12}"
    print(header)
    print("-" * len(header))

    print(
        f"{'Bulk insert':>22} | "
        f"{insert_count:>8,} | "
        f"{_format_ns(insert_avg_ns):>12} | "
        f"{'n/a':>12} | "
        f"{'n/a':>12}"
    )
    print(
        f"{'ID lookup':>22} | "
        f"{lookup_count:>8,} | "
        f"{_format_ns(avg_ns):>12} | "
        f"{_format_ns(median_ns):>12} | "
        f"{_format_ns(p99_ns):>12}"
    )
    print(
        f"{'Path lookup':>22} | "
        f"{1000:>8,} | "
        f"{_format_ns(path_avg_ns):>12} | "
        f"{'n/a':>12} | "
        f"{'n/a':>12}"
    )
    print()


# ---------------------------------------------------------------------------
# Benchmark: LSH index speed
# ---------------------------------------------------------------------------

def benchmark_lsh_index() -> None:
    """Benchmark LSH index insert and query performance."""
    print("=" * 70)
    print("  Benchmark: LSH Index Performance")
    print("=" * 70)

    rng = random.Random(42)
    lsh = LSHIndex(num_hashes=128, bands=16, rows=8)

    insert_count = 1_000
    query_count = 100

    # Generate and insert items
    print(f"  Inserting {insert_count:,} items...", end=" ", flush=True)
    texts = []
    for i in range(insert_count):
        text = _random_text(rng, rng.randint(50, 500))
        texts.append(text)

    start = time.perf_counter_ns()
    for i, text in enumerate(texts):
        shingles = ngram_shingles(text, n=3)
        lsh.insert(f"item-{i}", shingles)
    insert_total_ns = time.perf_counter_ns() - start
    insert_avg_ns = insert_total_ns / insert_count
    print("done")

    # Query benchmark
    query_texts = [_random_text(rng, rng.randint(20, 100)) for _ in range(query_count)]

    timings = []
    for text in query_texts:
        shingles = ngram_shingles(text, n=3)
        start = time.perf_counter_ns()
        lsh.query(shingles, top_k=10)
        elapsed = time.perf_counter_ns() - start
        timings.append(elapsed)

    avg_ns = statistics.mean(timings)
    median_ns = statistics.median(timings)
    sorted_times = sorted(timings)
    p99_ns = sorted_times[int(len(sorted_times) * 0.99)]

    header = f"{'Operation':>22} | {'Count':>8} | {'Avg Time':>12} | {'Median':>12} | {'p99':>12}"
    print(header)
    print("-" * len(header))

    print(
        f"{'Insert':>22} | "
        f"{insert_count:>8,} | "
        f"{_format_ns(insert_avg_ns):>12} | "
        f"{'n/a':>12} | "
        f"{'n/a':>12}"
    )
    print(
        f"{'Query (top-10)':>22} | "
        f"{query_count:>8,} | "
        f"{_format_ns(avg_ns):>12} | "
        f"{_format_ns(median_ns):>12} | "
        f"{_format_ns(p99_ns):>12}"
    )
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all indexing benchmarks."""
    print()
    print("#" * 70)
    print("  RBSP Indexing Performance Benchmarks")
    print("#" * 70)
    print()

    benchmark_hash_speed()
    benchmark_signature_generation()
    benchmark_bloom_filter()
    benchmark_registry_lookup()
    benchmark_lsh_index()

    print("All indexing benchmarks complete.")
    print()


if __name__ == "__main__":
    main()

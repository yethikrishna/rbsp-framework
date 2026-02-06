"""RBSP Core Protocol Benchmarks.

Measures performance of core operations and verifies O(1) scaling properties:
    - Signature generation speed (small / medium / large)
    - Registry lookup time vs number of entries (O(1) proof)
    - Bloom filter check time vs filter size (O(1) proof)
    - LSH query time vs index size (near-O(1) proof)

Run:  python benchmarks/benchmark_core.py
"""

import os
import sys
import time
import statistics

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rbsp.core.signature import SignatureGenerator, rbsp_hash
from rbsp.core.bloom import BloomFilter, CountingBloomFilter
from rbsp.core.lsh import LSHIndex, MinHasher, ngram_shingles
from rbsp.core.registry import SignatureRegistry

FIXED_TS = 1700000000.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def bench(func, iterations=1000, warmup=100, label=""):
    """Run *func* for *iterations* and report timing statistics."""
    # Warmup
    for _ in range(warmup):
        func()

    times_ns = []
    for _ in range(iterations):
        t0 = time.perf_counter_ns()
        func()
        t1 = time.perf_counter_ns()
        times_ns.append(t1 - t0)

    mean_ns = statistics.mean(times_ns)
    median_ns = statistics.median(times_ns)
    p99_ns = sorted(times_ns)[int(iterations * 0.99)]
    min_ns = min(times_ns)

    mean_us = mean_ns / 1000
    median_us = median_ns / 1000
    p99_us = p99_ns / 1000
    min_us = min_ns / 1000

    print(f"  {label:<45s}  "
          f"mean={mean_us:>8.1f}us  "
          f"median={median_us:>8.1f}us  "
          f"p99={p99_us:>8.1f}us  "
          f"min={min_us:>8.1f}us")
    return mean_ns


def scaling_bench(setup_func, op_func, sizes, iterations=500, label=""):
    """Run *op_func* at different *sizes* and print a scaling table."""
    print(f"\n  {'Size':<12s}  {'Mean (us)':>12s}  {'Median (us)':>12s}  {'P99 (us)':>12s}")
    print(f"  {'-'*12}  {'-'*12}  {'-'*12}  {'-'*12}")

    results = []
    for size in sizes:
        ctx = setup_func(size)

        # Warmup
        for _ in range(50):
            op_func(ctx)

        times_ns = []
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            op_func(ctx)
            t1 = time.perf_counter_ns()
            times_ns.append(t1 - t0)

        mean_us = statistics.mean(times_ns) / 1000
        median_us = statistics.median(times_ns) / 1000
        p99_us = sorted(times_ns)[int(iterations * 0.99)] / 1000
        results.append((size, mean_us))

        print(f"  {size:<12,d}  {mean_us:>12.2f}  {median_us:>12.2f}  {p99_us:>12.2f}")

    # Check O(1): mean time at largest size should be within 5x of smallest
    if len(results) >= 2:
        ratio = results[-1][1] / max(results[0][1], 0.001)
        verdict = "PASS (O(1))" if ratio < 5.0 else f"WARN (ratio={ratio:.1f}x)"
        print(f"  >> Scaling verdict: {verdict}  "
              f"(largest/smallest mean = {ratio:.2f}x)")


# ---------------------------------------------------------------------------
# Benchmark suites
# ---------------------------------------------------------------------------

def bench_rbsp_hash():
    """Benchmark the raw RBSP hash function on different input sizes."""
    print("\n" + "=" * 80)
    print("RBSP Hash Function")
    print("=" * 80)

    for size, label in [(32, "32 B"), (256, "256 B"), (1024, "1 KiB"),
                         (4096, "4 KiB"), (65536, "64 KiB")]:
        data = os.urandom(size)
        bench(lambda d=data: rbsp_hash(d), iterations=2000, label=f"rbsp_hash({label})")


def bench_signature_generation():
    """Benchmark SignatureGenerator.generate on different content sizes."""
    print("\n" + "=" * 80)
    print("Signature Generation")
    print("=" * 80)

    gen = SignatureGenerator()

    small = "Hello world. " * 5  # ~65 bytes
    medium = "The quick brown fox jumps over the lazy dog. " * 50  # ~2.2 KiB
    large = "x" * 100 + " " + "y" * 100 + " " + ("Lorem ipsum dolor sit amet. " * 500)  # ~14 KiB

    bench(lambda: gen.generate(small, timestamp=FIXED_TS),
          iterations=1000, label=f"generate(small, {len(small)} B)")
    bench(lambda: gen.generate(medium, timestamp=FIXED_TS),
          iterations=500, label=f"generate(medium, {len(medium)} B)")
    bench(lambda: gen.generate(large, timestamp=FIXED_TS),
          iterations=200, label=f"generate(large, {len(large)} B)")

    # Binary encoding
    sig = gen.generate(medium, timestamp=FIXED_TS)
    bench(lambda: sig.to_bytes(), iterations=5000, label="to_bytes() (encode)")
    raw = sig.to_bytes()
    from rbsp.core.encoding import NaturalSignature
    bench(lambda: NaturalSignature.from_bytes(raw), iterations=5000, label="from_bytes() (decode)")


def bench_registry_lookup():
    """Benchmark registry O(1) lookup at different sizes."""
    print("\n" + "=" * 80)
    print("Registry Lookup Scaling (prove O(1))")
    print("=" * 80)

    gen = SignatureGenerator()
    sizes = [100, 1_000, 10_000, 50_000, 100_000]

    def setup(n):
        reg = SignatureRegistry()
        for i in range(n):
            sig = NaturalSignature(
                content_hash=i * 7 + 3,
                timestamp=FIXED_TS,
                size_class=10,
            )
            reg.add(f"key_{i}", sig)
        # Pick a key in the middle
        target = f"key_{n // 2}"
        return (reg, target)

    from rbsp.core.encoding import NaturalSignature

    def op(ctx):
        reg, target = ctx
        reg.get(target)

    scaling_bench(setup, op, sizes, iterations=2000, label="registry.get()")


def bench_bloom_filter():
    """Benchmark bloom filter O(1) membership check at different sizes."""
    print("\n" + "=" * 80)
    print("Bloom Filter Membership Scaling (prove O(1))")
    print("=" * 80)

    sizes = [1_000, 10_000, 100_000, 500_000]

    def setup(n):
        bf = BloomFilter(expected_items=n, fp_rate=0.01)
        for i in range(n):
            bf.add(f"item_{i}")
        target = f"item_{n // 2}"
        absent = "definitely_not_in_filter"
        return (bf, target, absent)

    def op_present(ctx):
        bf, target, _ = ctx
        target in bf

    def op_absent(ctx):
        bf, _, absent = ctx
        absent in bf

    print("\n  [Present item lookup]")
    scaling_bench(setup, op_present, sizes, iterations=2000)

    print("\n  [Absent item lookup (negative)]")
    scaling_bench(setup, op_absent, sizes, iterations=2000)


def bench_lsh_query():
    """Benchmark LSH query time at different index sizes."""
    print("\n" + "=" * 80)
    print("LSH Query Scaling (prove near-O(1))")
    print("=" * 80)

    sizes = [100, 500, 1_000, 5_000]

    def setup(n):
        lsh = LSHIndex(num_hashes=128, bands=16, rows=8)
        for i in range(n):
            text = f"document number {i} about topic {i % 50} with unique content {i * 3}"
            lsh.insert(i, ngram_shingles(text))
        query_shingles = ngram_shingles("document number 42 about topic 42")
        return (lsh, query_shingles)

    def op(ctx):
        lsh, qs = ctx
        lsh.query(qs, top_k=5)

    scaling_bench(setup, op, sizes, iterations=200)


def bench_counting_bloom():
    """Benchmark counting bloom filter add/remove cycle."""
    print("\n" + "=" * 80)
    print("Counting Bloom Filter (add + remove cycle)")
    print("=" * 80)

    cbf = CountingBloomFilter(expected_items=10_000, fp_rate=0.01)
    counter = [0]

    def add_remove():
        key = f"cbf_bench_{counter[0]}"
        cbf.add(key)
        cbf.remove(key)
        counter[0] += 1

    bench(add_remove, iterations=5000, label="add + remove cycle")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("RBSP Core Protocol Benchmarks")
    print(f"Python {sys.version}")
    print(f"Platform: {sys.platform}")
    print()

    bench_rbsp_hash()
    bench_signature_generation()
    bench_registry_lookup()
    bench_bloom_filter()
    bench_lsh_query()
    bench_counting_bloom()

    print("\n" + "=" * 80)
    print("All benchmarks complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()

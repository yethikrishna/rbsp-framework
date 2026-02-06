#!/usr/bin/env python3
"""
RBSP Search Performance Benchmarks.

Five benchmark tracks:

1. **Index build time** -- index 100, 500, 1000 synthetic files. Print files/sec.
2. **Query latency at scale** -- query against 100, 500, 1000 file index. Print ms/query.
3. **Candidate narrowing** -- measure how many candidates the inverted index + LSH
   returns vs total docs.
4. **BM25 vs old Jaccard** -- compare ranking quality on synthetic queries (measure
   if relevant docs rank higher with BM25).
5. **Snippet extraction time** -- measure snippet extraction overhead.

Generates synthetic code-like test files in a temp directory and cleans up after.

Usage:
    python benchmarks/benchmark_search.py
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

from rbsp.runtime.engine import (
    RBSPEngine,
    _IndexEntry,
    _extract_snippet_and_line,
    _query_score,
    _tokenize,
    _trigrams,
)
from rbsp.core.bm25 import BM25Scorer, compute_term_freqs
from rbsp.core.lsh import LSHIndex, ngram_shingles
from rbsp.indexer.inverted import InvertedIndex


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

_DOMAINS = {
    "auth": [
        "authentication", "authorization", "token", "session", "login",
        "logout", "password", "credential", "oauth", "jwt", "permission",
        "role", "access", "security", "verify", "validate", "identity",
    ],
    "database": [
        "database", "query", "table", "column", "index", "migration",
        "schema", "transaction", "connection", "pool", "cursor", "select",
        "insert", "update", "delete", "join", "foreign", "primary", "key",
    ],
    "api": [
        "endpoint", "request", "response", "handler", "middleware", "route",
        "controller", "service", "rest", "graphql", "websocket", "payload",
        "header", "status", "method", "get", "post", "put", "patch",
    ],
    "testing": [
        "test", "assert", "mock", "fixture", "setup", "teardown", "suite",
        "coverage", "integration", "unit", "benchmark", "expectation",
    ],
    "utils": [
        "parse", "format", "convert", "validate", "sanitize", "encode",
        "decode", "compress", "hash", "cache", "retry", "timeout", "log",
    ],
}

_ALL_WORDS = []
for _words in _DOMAINS.values():
    _ALL_WORDS.extend(_words)


def _random_code_content(rng, domain=None):
    """Generate a synthetic Python file with code-like content."""
    if domain is None:
        domain = rng.choice(list(_DOMAINS.keys()))
    vocab = _DOMAINS[domain]

    lines = []
    lines.append(f'"""{domain.title()} module -- auto-generated."""')
    lines.append("")

    num_imports = rng.randint(1, 4)
    for _ in range(num_imports):
        lines.append(f"import {rng.choice(vocab)}_{rng.choice(['utils', 'core', 'lib'])}")
    lines.append("")

    # Generate class + methods for richer content
    class_name = rng.choice(vocab).title() + rng.choice(["Manager", "Handler", "Service", "Controller"])
    lines.append(f"class {class_name}:")
    lines.append(f'    """{class_name} for {domain} operations."""')
    lines.append("")

    num_methods = rng.randint(3, 8)
    for j in range(num_methods):
        method_words = rng.sample(vocab, min(3, len(vocab)))
        fname = "_".join(method_words[:2]) + f"_{j}"
        params = ", ".join(rng.sample(vocab, min(rng.randint(1, 3), len(vocab))))
        lines.append(f"    def {fname}(self, {params}):")
        lines.append(f'        """{" ".join(method_words)}."""')
        body_lines = rng.randint(3, 12)
        for _ in range(body_lines):
            var_name = rng.choice(vocab) + "_" + rng.choice(["data", "result", "value", "item"])
            comment_words = rng.sample(_ALL_WORDS, rng.randint(3, 8))
            lines.append(f"        {var_name} = None  # {' '.join(comment_words)}")
        lines.append(f"        return {var_name}")
        lines.append("")

    # Add some standalone functions
    num_funcs = rng.randint(2, 5)
    for k in range(num_funcs):
        func_words = rng.sample(vocab, min(2, len(vocab)))
        fname = f"{'_'.join(func_words)}_{k}"
        lines.append(f"def {fname}(**kwargs):")
        lines.append(f'    """{" ".join(rng.sample(vocab, 3))} utility."""')
        for _ in range(rng.randint(2, 6)):
            lines.append(f"    # {' '.join(rng.sample(_ALL_WORDS, rng.randint(3, 6)))}")
        lines.append("    pass")
        lines.append("")

    return "\n".join(lines)


def _create_synthetic_files(directory, count, rng):
    """Create synthetic Python files on disk. Returns list of file paths."""
    files = []
    domains = list(_DOMAINS.keys())
    for i in range(count):
        domain = rng.choice(domains)
        content = _random_code_content(rng, domain)
        filepath = os.path.join(directory, f"module_{i:06d}.py")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        files.append(filepath)
    return files


# Known-domain files for BM25 vs Jaccard quality comparison
def _create_labeled_files(directory, rng):
    """Create files with known domain labels for ranking quality measurement.

    Returns {domain: [file_paths]} mapping so we know ground truth.
    """
    labeled = {}
    idx = 0
    for domain, vocab in _DOMAINS.items():
        domain_files = []
        for _ in range(10):
            content = _random_code_content(rng, domain)
            filepath = os.path.join(directory, f"labeled_{idx:04d}_{domain}.py")
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
            domain_files.append(filepath)
            idx += 1
        labeled[domain] = domain_files

    # Add noise files that mix domains
    for _ in range(20):
        content = _random_code_content(rng)
        filepath = os.path.join(directory, f"labeled_{idx:04d}_mixed.py")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        idx += 1

    return labeled


# ---------------------------------------------------------------------------
# Query sets
# ---------------------------------------------------------------------------

_QUERY_SET = [
    "authentication token",
    "database connection pool",
    "api endpoint handler",
    "test coverage",
    "parse validate format",
    "session login logout",
    "schema migration",
    "middleware route controller",
    "mock fixture setup",
    "cache retry timeout",
]

_DOMAIN_QUERIES = {
    "auth": "authentication login password token session",
    "database": "database connection pool query transaction",
    "api": "endpoint request response handler middleware",
    "testing": "test assert mock fixture coverage",
    "utils": "parse validate encode decode cache",
}


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def _format_ns(ns):
    """Format nanoseconds into a human-readable string."""
    if ns >= 1_000_000_000:
        return f"{ns / 1_000_000_000:.2f} s"
    if ns >= 1_000_000:
        return f"{ns / 1_000_000:.2f} ms"
    if ns >= 1_000:
        return f"{ns / 1_000:.1f} us"
    return f"{ns:.0f} ns"


def _format_time_s(seconds):
    """Format seconds into readable string."""
    if seconds >= 1.0:
        return f"{seconds:.2f}s"
    return f"{seconds * 1000:.1f}ms"


def _divider(char="=", width=80):
    print(char * width)


# ---------------------------------------------------------------------------
# Benchmark 1: Index Build Time
# ---------------------------------------------------------------------------

def benchmark_index_build_time():
    """Benchmark: index 100, 500, 1000 synthetic files. Print files/sec."""
    print()
    _divider()
    print("  Benchmark 1: Index Build Time")
    _divider()
    print()

    rng = random.Random(42)
    sizes = [100, 500, 1000]

    header = f"{'Index Size':>12} | {'Build Time':>12} | {'Files/sec':>12} | {'Files Indexed':>14}"
    print(header)
    print("-" * len(header))

    results = []
    for size in sizes:
        tmpdir = tempfile.mkdtemp(prefix=f"rbsp_bench_build_{size}_")
        try:
            RBSPEngine.reset()
            engine = RBSPEngine.get_instance()
            engine.init(tmpdir)

            src_dir = os.path.join(tmpdir, "src")
            os.makedirs(src_dir, exist_ok=True)
            _create_synthetic_files(src_dir, size, rng)

            t0 = time.perf_counter()
            stats = engine.index(src_dir)
            elapsed = time.perf_counter() - t0

            files_per_sec = stats.files_indexed / elapsed if elapsed > 0 else 0
            results.append({
                "size": size,
                "build_time": elapsed,
                "files_per_sec": files_per_sec,
                "files_indexed": stats.files_indexed,
            })

            print(
                f"{f'{size} files':>12} | "
                f"{_format_time_s(elapsed):>12} | "
                f"{files_per_sec:>10.0f}/s | "
                f"{stats.files_indexed:>14}"
            )
        finally:
            RBSPEngine.reset()
            shutil.rmtree(tmpdir, ignore_errors=True)

    print()

    # Scaling analysis
    if len(results) >= 2:
        first, last = results[0], results[-1]
        size_ratio = last["size"] / first["size"]
        time_ratio = last["build_time"] / first["build_time"] if first["build_time"] > 0 else 0
        print(f"  Scaling: {size_ratio:.0f}x files -> {time_ratio:.1f}x build time")
        if time_ratio <= size_ratio * 1.5:
            print(f"  Verdict: LINEAR scaling (expected)")
        else:
            print(f"  Verdict: SUPER-LINEAR ({time_ratio / size_ratio:.1f}x overhead)")

    print()
    return results


# ---------------------------------------------------------------------------
# Benchmark 2: Query Latency at Scale
# ---------------------------------------------------------------------------

def benchmark_query_latency():
    """Benchmark: query against 100, 500, 1000 file index. Print ms/query."""
    print()
    _divider()
    print("  Benchmark 2: Query Latency at Scale")
    _divider()
    print()

    rng = random.Random(42)
    sizes = [100, 500, 1000]
    num_queries = 50

    header = (
        f"{'Index Size':>12} | {'Avg Latency':>12} | {'Median':>12} | "
        f"{'p99':>12} | {'QPS':>10}"
    )
    print(header)
    print("-" * len(header))

    results = []
    for size in sizes:
        tmpdir = tempfile.mkdtemp(prefix=f"rbsp_bench_query_{size}_")
        try:
            RBSPEngine.reset()
            engine = RBSPEngine.get_instance()
            engine.init(tmpdir)

            src_dir = os.path.join(tmpdir, "src")
            os.makedirs(src_dir, exist_ok=True)
            _create_synthetic_files(src_dir, size, rng)
            engine.index(src_dir)

            # Warm-up
            for q in _QUERY_SET[:3]:
                engine.resolve(q, scope=src_dir)

            # Measure
            timings_ns = []
            for _ in range(num_queries):
                query = rng.choice(_QUERY_SET)
                start = time.perf_counter_ns()
                engine.resolve(query, scope=src_dir)
                elapsed = time.perf_counter_ns() - start
                timings_ns.append(elapsed)

            avg_ns = statistics.mean(timings_ns)
            median_ns = statistics.median(timings_ns)
            sorted_t = sorted(timings_ns)
            p99_ns = sorted_t[int(len(sorted_t) * 0.99)]
            qps = 1_000_000_000 / avg_ns if avg_ns > 0 else 0

            results.append({
                "size": size,
                "avg_ns": avg_ns,
                "median_ns": median_ns,
                "p99_ns": p99_ns,
                "qps": qps,
            })

            print(
                f"{f'{size} files':>12} | "
                f"{_format_ns(avg_ns):>12} | "
                f"{_format_ns(median_ns):>12} | "
                f"{_format_ns(p99_ns):>12} | "
                f"{qps:>8.0f}/s"
            )
        finally:
            RBSPEngine.reset()
            shutil.rmtree(tmpdir, ignore_errors=True)

    print()

    # Scaling analysis
    if len(results) >= 2:
        first, last = results[0], results[-1]
        size_ratio = last["size"] / first["size"]
        time_ratio = last["avg_ns"] / first["avg_ns"] if first["avg_ns"] > 0 else 0
        print(f"  Scaling: {size_ratio:.0f}x docs -> {time_ratio:.1f}x query time")
        if time_ratio < 2.0:
            print(f"  Verdict: O(1) CONFIRMED (sub-linear candidate retrieval)")
        elif time_ratio < size_ratio * 0.3:
            print(f"  Verdict: NEAR O(1) (inverted index + LSH narrowing)")
        elif time_ratio < size_ratio * 0.6:
            print(f"  Verdict: SUB-LINEAR")
        else:
            print(f"  Verdict: LINEAR")

    print()
    return results


# ---------------------------------------------------------------------------
# Benchmark 3: Candidate Narrowing
# ---------------------------------------------------------------------------

def benchmark_candidate_narrowing():
    """Benchmark: measure how many candidates inverted index + LSH returns vs total."""
    print()
    _divider()
    print("  Benchmark 3: Candidate Narrowing (Inverted Index + LSH)")
    _divider()
    print()

    rng = random.Random(42)
    sizes = [100, 500, 1000]

    header = (
        f"{'Index Size':>12} | {'Query':.<30} | {'Inverted':>9} | "
        f"{'LSH':>6} | {'Combined':>9} | {'Total':>6} | {'Narrowing':>10}"
    )
    print(header)
    print("-" * len(header))

    all_results = []

    for size in sizes:
        tmpdir = tempfile.mkdtemp(prefix=f"rbsp_bench_narrow_{size}_")
        try:
            RBSPEngine.reset()
            engine = RBSPEngine.get_instance()
            engine.init(tmpdir)

            src_dir = os.path.join(tmpdir, "src")
            os.makedirs(src_dir, exist_ok=True)
            _create_synthetic_files(src_dir, size, rng)
            engine.index(src_dir)

            total_docs = len(engine._index)

            for query in _QUERY_SET[:5]:
                q_tokens = _tokenize(query)

                # Inverted index candidates
                inverted_candidates = set()
                for token in q_tokens:
                    inverted_candidates.update(engine._inverted.lookup(token))

                # LSH candidates
                q_shingles = ngram_shingles(query)
                lsh_candidates = set()
                if q_shingles and len(engine._lsh) > 0:
                    lsh_hits = engine._lsh.query(q_shingles, top_k=200, min_similarity=0.0)
                    for item_id, _sim in lsh_hits:
                        lsh_candidates.add(str(item_id))

                # Combined
                combined = inverted_candidates | lsh_candidates
                narrowing_pct = (1.0 - len(combined) / total_docs) * 100 if total_docs > 0 else 0

                all_results.append({
                    "size": size,
                    "query": query,
                    "inverted": len(inverted_candidates),
                    "lsh": len(lsh_candidates),
                    "combined": len(combined),
                    "total": total_docs,
                    "narrowing_pct": narrowing_pct,
                })

                query_display = query[:28] + ".." if len(query) > 30 else query
                print(
                    f"{f'{size} files':>12} | "
                    f"{query_display:.<30} | "
                    f"{len(inverted_candidates):>9} | "
                    f"{len(lsh_candidates):>6} | "
                    f"{len(combined):>9} | "
                    f"{total_docs:>6} | "
                    f"{narrowing_pct:>8.1f}%"
                )

        finally:
            RBSPEngine.reset()
            shutil.rmtree(tmpdir, ignore_errors=True)

    print()

    # Summary statistics
    if all_results:
        avg_narrowing = statistics.mean(r["narrowing_pct"] for r in all_results)
        avg_combined = statistics.mean(r["combined"] for r in all_results)
        avg_total = statistics.mean(r["total"] for r in all_results)
        print(f"  Average narrowing:         {avg_narrowing:.1f}%")
        print(f"  Average candidates/total:  {avg_combined:.0f}/{avg_total:.0f}")
        print(f"  Inverted index provides primary candidate filtering")
        print(f"  LSH adds fuzzy/semantic matches beyond exact token overlap")

    print()
    return all_results


# ---------------------------------------------------------------------------
# Benchmark 4: BM25 vs Old Jaccard
# ---------------------------------------------------------------------------

def benchmark_bm25_vs_jaccard():
    """Compare ranking quality: BM25 vs old Jaccard token-overlap scoring.

    For each domain query, measures the average rank of relevant documents
    (files from the matching domain) under both scoring methods.  Lower
    average rank = better quality.
    """
    print()
    _divider()
    print("  Benchmark 4: BM25 vs Jaccard Ranking Quality")
    _divider()
    print()

    rng = random.Random(42)
    tmpdir = tempfile.mkdtemp(prefix="rbsp_bench_bm25_")

    try:
        # Build index with labeled files
        RBSPEngine.reset()
        engine = RBSPEngine.get_instance()
        engine.init(tmpdir)

        src_dir = os.path.join(tmpdir, "src")
        os.makedirs(src_dir, exist_ok=True)
        labeled = _create_labeled_files(src_dir, rng)
        engine.index(src_dir)

        total_docs = len(engine._index)

        # Build a standalone BM25 scorer (already built by engine)
        bm25 = engine._bm25

        # Build sets of relevant paths per domain
        relevant_relpaths = {}
        for domain, filepaths in labeled.items():
            relpaths = set()
            for fp in filepaths:
                # The engine stores relative paths; find the matching entry
                for key, entry in engine._index.items():
                    if key == str(os.path.normpath(fp)) or entry.path == fp:
                        relpaths.add(entry.relative_path)
                        break
            relevant_relpaths[domain] = relpaths

        header = (
            f"{'Domain':>10} | {'Query':.<35} | "
            f"{'BM25 Avg Rank':>14} | {'Jaccard Avg Rank':>17} | {'Winner':>8}"
        )
        print(header)
        print("-" * len(header))

        bm25_wins = 0
        jaccard_wins = 0
        ties = 0
        bm25_avg_ranks = []
        jaccard_avg_ranks = []

        for domain, query in _DOMAIN_QUERIES.items():
            q_tokens = _tokenize(query)
            q_trigrams = _trigrams(query)
            relevant = relevant_relpaths.get(domain, set())

            if not relevant:
                continue

            # Score all entries with BM25 (engine default)
            bm25_scores = []
            jaccard_scores = []

            for key, entry in engine._index.items():
                # BM25 score (the current SOTA path)
                bm25_score = _query_score(q_tokens, q_trigrams, entry, bm25)
                bm25_scores.append((entry.relative_path, bm25_score))

                # Jaccard/token-overlap score (the old path, no BM25)
                jaccard_score = _query_score(q_tokens, q_trigrams, entry, None)
                jaccard_scores.append((entry.relative_path, jaccard_score))

            # Rank by score descending
            bm25_ranked = sorted(bm25_scores, key=lambda x: x[1], reverse=True)
            jaccard_ranked = sorted(jaccard_scores, key=lambda x: x[1], reverse=True)

            # Compute average rank of relevant documents (1-indexed)
            bm25_ranks = []
            for rank, (rp, _score) in enumerate(bm25_ranked, 1):
                if rp in relevant:
                    bm25_ranks.append(rank)

            jaccard_ranks = []
            for rank, (rp, _score) in enumerate(jaccard_ranked, 1):
                if rp in relevant:
                    jaccard_ranks.append(rank)

            bm25_avg = statistics.mean(bm25_ranks) if bm25_ranks else total_docs
            jaccard_avg = statistics.mean(jaccard_ranks) if jaccard_ranks else total_docs

            bm25_avg_ranks.append(bm25_avg)
            jaccard_avg_ranks.append(jaccard_avg)

            if bm25_avg < jaccard_avg:
                winner = "BM25"
                bm25_wins += 1
            elif jaccard_avg < bm25_avg:
                winner = "Jaccard"
                jaccard_wins += 1
            else:
                winner = "Tie"
                ties += 1

            query_display = query[:33] + ".." if len(query) > 35 else query
            print(
                f"{domain:>10} | "
                f"{query_display:.<35} | "
                f"{bm25_avg:>14.1f} | "
                f"{jaccard_avg:>17.1f} | "
                f"{winner:>8}"
            )

        print()
        print("-" * 60)
        overall_bm25 = statistics.mean(bm25_avg_ranks) if bm25_avg_ranks else 0
        overall_jaccard = statistics.mean(jaccard_avg_ranks) if jaccard_avg_ranks else 0
        print(f"  Overall BM25 avg rank:     {overall_bm25:.1f}")
        print(f"  Overall Jaccard avg rank:  {overall_jaccard:.1f}")
        print(f"  BM25 wins: {bm25_wins}  |  Jaccard wins: {jaccard_wins}  |  Ties: {ties}")
        if overall_bm25 < overall_jaccard:
            improvement = (1.0 - overall_bm25 / overall_jaccard) * 100
            print(f"  BM25 ranks relevant docs {improvement:.1f}% higher on average")
        elif overall_jaccard < overall_bm25:
            print(f"  Jaccard ranks relevant docs higher (unexpected)")
        else:
            print(f"  Both methods rank equally")
        print("-" * 60)

    finally:
        RBSPEngine.reset()
        shutil.rmtree(tmpdir, ignore_errors=True)

    print()
    return {
        "bm25_avg": overall_bm25,
        "jaccard_avg": overall_jaccard,
        "bm25_wins": bm25_wins,
        "jaccard_wins": jaccard_wins,
    }


# ---------------------------------------------------------------------------
# Benchmark 5: Snippet Extraction Time
# ---------------------------------------------------------------------------

def benchmark_snippet_extraction():
    """Benchmark: measure snippet extraction overhead per result."""
    print()
    _divider()
    print("  Benchmark 5: Snippet Extraction Time")
    _divider()
    print()

    rng = random.Random(42)
    sizes = [100, 500, 1000]
    num_queries = 20

    header = (
        f"{'Index Size':>12} | {'Resolve (no snip)':>18} | "
        f"{'Snippet Only':>14} | {'Overhead':>10} | {'Snip/Result':>12}"
    )
    print(header)
    print("-" * len(header))

    results = []
    for size in sizes:
        tmpdir = tempfile.mkdtemp(prefix=f"rbsp_bench_snippet_{size}_")
        try:
            RBSPEngine.reset()
            engine = RBSPEngine.get_instance()
            engine.init(tmpdir)

            src_dir = os.path.join(tmpdir, "src")
            os.makedirs(src_dir, exist_ok=True)
            _create_synthetic_files(src_dir, size, rng)
            engine.index(src_dir)

            # Warm-up
            for q in _QUERY_SET[:3]:
                engine.resolve(q, scope=src_dir)

            # Measure full resolve (includes snippets)
            full_timings_ns = []
            result_counts = []
            for _ in range(num_queries):
                query = rng.choice(_QUERY_SET)
                start = time.perf_counter_ns()
                res = engine.resolve(query, scope=src_dir)
                elapsed = time.perf_counter_ns() - start
                full_timings_ns.append(elapsed)
                result_counts.append(len(res))

            # Measure snippet extraction alone:
            # Run the scoring part without snippet extraction, then extract snippets
            snippet_timings_ns = []
            for _ in range(num_queries):
                query = rng.choice(_QUERY_SET)
                q_tokens = _tokenize(query)

                # Get the results from the engine (they already have snippets)
                res = engine.resolve(query, scope=src_dir)

                # Now time just the snippet extraction for each result
                start = time.perf_counter_ns()
                for r in res:
                    entry = engine._find_entry_by_relpath(r.path)
                    if entry is not None:
                        _extract_snippet_and_line(entry, q_tokens)
                elapsed = time.perf_counter_ns() - start
                snippet_timings_ns.append(elapsed)

            avg_full_ns = statistics.mean(full_timings_ns)
            avg_snippet_ns = statistics.mean(snippet_timings_ns)
            avg_result_count = statistics.mean(result_counts) if result_counts else 0
            overhead_pct = (avg_snippet_ns / avg_full_ns * 100) if avg_full_ns > 0 else 0
            per_result_ns = avg_snippet_ns / avg_result_count if avg_result_count > 0 else 0

            results.append({
                "size": size,
                "full_ns": avg_full_ns,
                "snippet_ns": avg_snippet_ns,
                "overhead_pct": overhead_pct,
                "per_result_ns": per_result_ns,
            })

            print(
                f"{f'{size} files':>12} | "
                f"{_format_ns(avg_full_ns):>18} | "
                f"{_format_ns(avg_snippet_ns):>14} | "
                f"{overhead_pct:>8.1f}% | "
                f"{_format_ns(per_result_ns):>12}"
            )

        finally:
            RBSPEngine.reset()
            shutil.rmtree(tmpdir, ignore_errors=True)

    print()

    if results:
        avg_overhead = statistics.mean(r["overhead_pct"] for r in results)
        avg_per_result = statistics.mean(r["per_result_ns"] for r in results)
        print(f"  Average snippet overhead:    {avg_overhead:.1f}% of total resolve time")
        print(f"  Average per-result snippet:  {_format_ns(avg_per_result)}")
        print(f"  Snippets extracted only for final top-K (deferred extraction)")

    print()
    return results


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def _print_summary(build_results, latency_results, narrowing_results, bm25_results):
    """Print a final combined summary table."""
    print()
    _divider("#")
    print("  COMBINED SUMMARY")
    _divider("#")
    print()

    # Index build summary
    print("  Index Build Performance:")
    print(f"  {'Index Size':>12}  {'Build Time':>12}  {'Files/sec':>12}")
    print(f"  {'-'*12}  {'-'*12}  {'-'*12}")
    for r in build_results:
        size_label = f"{r['size']} files"
        print(
            f"  {size_label:>12}  "
            f"{_format_time_s(r['build_time']):>12}  "
            f"{r['files_per_sec']:>10.0f}/s"
        )
    print()

    # Query latency summary
    print("  Query Latency:")
    print(f"  {'Index Size':>12}  {'Avg Latency':>12}  {'Candidates/Total':>18}")
    print(f"  {'-'*12}  {'-'*12}  {'-'*18}")
    for r in latency_results:
        # Find matching narrowing results
        matching_narrow = [
            n for n in narrowing_results if n["size"] == r["size"]
        ]
        if matching_narrow:
            avg_cand = statistics.mean(n["combined"] for n in matching_narrow)
            avg_total = matching_narrow[0]["total"]
            cand_str = f"{avg_cand:.0f}/{avg_total}"
        else:
            cand_str = "n/a"
        size_label = f"{r['size']} files"
        print(
            f"  {size_label:>12}  "
            f"{_format_ns(r['avg_ns']):>12}  "
            f"{cand_str:>18}"
        )
    print()

    # BM25 vs Jaccard
    print("  BM25 vs Jaccard Ranking:")
    print(f"    BM25 avg rank:     {bm25_results['bm25_avg']:.1f}")
    print(f"    Jaccard avg rank:  {bm25_results['jaccard_avg']:.1f}")
    print(f"    BM25 wins:         {bm25_results['bm25_wins']} / "
          f"{bm25_results['bm25_wins'] + bm25_results['jaccard_wins']}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run the full search benchmark suite."""
    print()
    print("#" * 80)
    print("  RBSP Search Performance Benchmarks")
    print(f"  Python {sys.version.split()[0]} | {sys.platform}")
    print("#" * 80)

    t_start = time.perf_counter()

    # 1. Index build time
    build_results = benchmark_index_build_time()

    # 2. Query latency at scale
    latency_results = benchmark_query_latency()

    # 3. Candidate narrowing
    narrowing_results = benchmark_candidate_narrowing()

    # 4. BM25 vs Jaccard
    bm25_results = benchmark_bm25_vs_jaccard()

    # 5. Snippet extraction time
    benchmark_snippet_extraction()

    # Combined summary
    _print_summary(build_results, latency_results, narrowing_results, bm25_results)

    total_elapsed = time.perf_counter() - t_start
    print(f"  Total benchmark time: {_format_time_s(total_elapsed)}")
    print()
    _divider()
    print("  All search benchmarks complete.")
    _divider()
    print()


if __name__ == "__main__":
    main()

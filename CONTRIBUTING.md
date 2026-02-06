# Contributing to RBSP

Thank you for your interest in contributing to RBSP. This document covers
everything you need to get started.

## Prerequisites

- **Python 3.9+** (tested on 3.9, 3.10, 3.11, 3.12, 3.13)
- Git

No external Python packages are required. RBSP is built entirely on the
Python standard library.

## Development Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/yethikrishna/rbsp-framework.git
   cd rbsp-framework
   ```

2. Install in editable mode with dev dependencies:

   ```bash
   pip install -e ".[dev]"
   ```

3. Verify the installation:

   ```bash
   rbsp --version
   python -m pytest tests/ -v --tb=short
   ```

## Running Tests

The full test suite (3,233 tests) runs without any external services or API keys:

```bash
# Run all tests
python -m pytest tests/ -v

# Run a specific test file
python -m pytest tests/test_engine.py -v

# Run tests matching a pattern
python -m pytest tests/ -k "bm25" -v

# Run with coverage (if pytest-cov is installed)
python -m pytest tests/ --cov=rbsp --cov-report=term-missing
```

## Running Benchmarks

```bash
python benchmarks/benchmark_core.py
python benchmarks/benchmark_index.py
python benchmarks/benchmark_search.py
python benchmarks/benchmark_vector.py
python benchmarks/benchmark_e2e.py
```

## Code Style

RBSP follows these conventions. Please match the existing style:

- **Type hints** on all public functions and methods.
- **`__slots__`** on performance-critical dataclasses and classes.
- **`heapq.nlargest` / `heapq.nsmallest`** instead of `sorted()[:]` for top-K.
- **Docstrings** on public classes and functions (Google/NumPy style).
- **No external dependencies.** Everything must use the Python standard library.
  If your change imports a third-party package, it must be optional and guarded
  behind a lazy import with a clear error message.

### Module layout

```
src/rbsp/
  core/       Core data structures, hashing, BM25, HNSW, quantization
  indexer/    Inverted index, vector store, WAL, segments, postings
  query/      Query parsing, ranking, fusion, reranking, facets
  runtime/    Engine, CLI, HTTP server, config, plugins, platform
```

## Making Changes

1. Create a feature branch from `main`:

   ```bash
   git checkout -b feature/my-change
   ```

2. Make your changes. Write tests for any new functionality.

3. Run the test suite and confirm all tests pass:

   ```bash
   python -m pytest tests/ -v
   ```

4. Commit with a clear message describing the change.

## Pull Request Process

1. Ensure all tests pass locally before opening a PR.
2. Include a clear description of **what** the change does and **why**.
3. If adding a new module, include tests in a corresponding `tests/test_<module>.py` file.
4. Keep PRs focused -- one logical change per PR.
5. The CI pipeline will run the full test suite on Python 3.9 through 3.13.

## Zero Dependency Rule

RBSP has **zero required external dependencies**. The `dependencies = []` list
in `pyproject.toml` must remain empty.

Optional integrations (OpenAI embeddings, Cohere reranking, etc.) are supported
via lazy imports that only fail when the user actually calls the relevant code
without having the optional package installed. These optional packages must
never appear in the core `dependencies` list.

## Reporting Issues

Please open an issue at
[github.com/yethikrishna/rbsp-framework/issues](https://github.com/yethikrishna/rbsp-framework/issues)
with:

- A clear description of the problem or feature request
- Steps to reproduce (for bugs)
- Python version and OS

## License

By contributing to RBSP, you agree that your contributions will be licensed
under the [MIT License](LICENSE).

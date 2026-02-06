[![CI](https://github.com/yethikrishna/rbsp-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/yethikrishna/rbsp-framework/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/rbsp)](https://pypi.org/project/rbsp/)
[![Python versions](https://img.shields.io/pypi/pyversions/rbsp)](https://pypi.org/project/rbsp/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-3%2C233-brightgreen)]()

# RBSP - Resonance-Based Semantic Protocol

Ultra-fast search and indexing framework. Pure Python, zero external dependencies.

## Installation

```bash
pip install rbsp
```

## Quick Start

```python
from rbsp.runtime.engine import Engine

engine = Engine()
engine.ingest("doc1", "Hello world example document")
results = engine.query("hello world", top_k=5)
```

## Features

- BM25 ranking with Okapi weighting
- Porter stemmer for token normalization
- HNSW approximate nearest neighbor search
- Binary and product quantization for compressed vectors
- Hybrid retrieval with resonance-based fusion
- Write-ahead log (WAL) for crash recovery
- Distributed sharding with jump consistent hashing
- HTTP API server with API key authentication
- Zero external dependencies

## Development

```bash
# Install in development mode
pip install -e .

# Run tests
python -m pytest tests/ -q
```

## Python Support

Python 3.9, 3.10, 3.11, 3.12, and 3.13.

## License

MIT

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-02-06

### Added

#### Core
- BM25 ranking (Okapi BM25, k1=1.2, b=0.75) with normalized scoring
- BM25F field-weighted scoring for multi-field documents
- Porter stemmer applied at both index and query time
- Inverted index with document frequency tracking and positional postings
- LSH index with MinHash for near-duplicate detection
- Bloom filter and counting bloom filter for set membership
- Roaring bitmap compressed integer sets
- Skip list ordered data structure
- Finite state transducer for prefix and fuzzy lookups
- Levenshtein automata for edit distance computation
- Varint encoding for compact integer storage
- Block compression (LZ4/Snappy-style) for stored fields
- BLAKE2b-based content hashing (`rbsp_hash`)
- Signature generation for content-derived identifiers

#### Vector Search
- HNSW index for O(log n) approximate nearest neighbor search
- Binary quantization -- Hamming distance via XOR + popcount on Python ints
- Product quantization -- subspace codebook compression
- Unified VectorStore with four modes: exact, hnsw, binary, hybrid
- FilterExpression DSL for metadata-filtered vector search (`&`, `|`, `~`)
- Filtered HNSW with 3-tier adaptive fallback
- Cosine and L2 distance functions

#### Query
- Phrase queries with configurable slop
- Boolean query composition (AND / OR / NOT)
- Wildcard queries (prefix, suffix, infix)
- Proximity search within positional windows
- Synonym expansion
- Spell checking via edit distance
- Query suggestions / autocomplete
- Query expansion for broader recall
- Query rewriting and normalization
- Cost-based query planning
- Faceted search and aggregations
- Freshness scoring with time-decay boost
- MMR-style diversity ranking
- Learning to rank with feature extraction
- Statistical language model retrieval
- Score explanation for debugging
- WAND-style early termination for top-K efficiency

#### Hybrid Retrieval
- Resonance-based fusion of BM25 and vector scores
- 3 interference modes: constructive, adaptive, linear
- Coherence scoring based on rank agreement between signals
- Adaptive resonance with self-tuning alpha via click feedback (EMA)
- Multi-signal resonance for N rankers
- Ensemble fusion: Linear, RRF, CombScore, CombMax, Borda, Min
- NDCG evaluation and method comparison utility

#### Reranking
- Cross-encoder reranking pipeline (two-stage retrieve-then-rerank)
- Pluggable backends: Cohere Rerank, HuggingFace Transformers
- Built-in DummyCrossEncoder for zero-dependency testing
- Score fusion with linear interpolation (alpha blending)

#### Embeddings
- Provider-agnostic embedding abstraction
- Backends: OpenAI, Cohere, Ollama, DummyProvider
- Document chunking: fixed, sentence, paragraph strategies with overlap
- EmbeddingPipeline: chunk + embed in a single call

#### Indexing
- Incremental indexing (only re-indexes changed files)
- Concurrent indexing via thread pool
- File watching for live re-indexing
- MMap store for memory-mapped index storage
- Positional postings for phrase and proximity queries
- Doc values for columnar sort and aggregation
- Soft deletion with periodic compaction
- Index warmup for pre-loading hot data
- Segment-based architecture with background merging

#### Durability
- Write-ahead log (WAL) with binary format and CRC32 integrity
- 7 WAL operation types: INSERT, DELETE, UPDATE, CHECKPOINT, SEGMENT_CREATE/MERGE/DELETE
- Configurable sync modes: FSYNC, FDATASYNC, NONE
- Automatic rotation, checkpoint, recovery, and truncation
- Point-in-time snapshots

#### Distribution
- Jump consistent hash sharding (Lamping & Veach 2014)
- Shard partitions each wrapping VectorStore + InvertedIndex
- Scatter-gather query coordination with timeout and partial results
- Replica manager with health tracking
- Consistency levels: ONE, QUORUM, ALL
- Online rebalancing to a new shard count

#### Runtime
- Singleton engine with lazy initialization
- One-line Python API: `resolve()`, `search()`, `index()`, `init()`
- CLI: `rbsp init`, `rbsp index`, `rbsp search`, `rbsp status`, `rbsp watch`, `rbsp config`
- HTTP API server with ThreadPoolExecutor concurrency and HTTP/1.1 keep-alive
- API key authentication (`X-API-Key` header) and CORS support
- Rate limiting with token bucket and backpressure (429 / 503 with `Retry-After`)
- Slow query logging with configurable latency threshold
- Metrics: counters, histograms, gauges
- Graceful server shutdown with in-flight request draining
- Plugin system for custom resolvers, indexers, and rankers
- Schema system with typed field definitions
- Index migration system across versions
- Cross-platform support (Linux, macOS, Windows)

#### Integrations
- File system integration with gitignore-style filtering
- Git integration (respects `.gitignore`, tracks blame metadata)

#### Testing
- 3,233 tests across 85 test files
- All tests run without external services or API keys
- Benchmark suite for core, indexing, search, vector, and end-to-end performance

[0.1.0]: https://github.com/yethikrishna/rbsp-framework/releases/tag/v0.1.0

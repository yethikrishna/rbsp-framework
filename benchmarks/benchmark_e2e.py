#!/usr/bin/env python3
"""
RBSP End-to-End Pipeline Benchmark.

Creates a realistic codebase (100 Python files with varied content about
auth, database, API, etc.), then times the full pipeline:
    init -> index all -> search 10 different queries

Reports per-query resolution time in nanoseconds and total pipeline time.

Usage:
    python benchmarks/benchmark_e2e.py
"""

import os
import random
import shutil
import statistics
import sys
import tempfile
import time

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))

from rbsp.runtime.engine import RBSPEngine


# ---------------------------------------------------------------------------
# Realistic codebase generation
# ---------------------------------------------------------------------------

_FILE_TEMPLATES = {
    "auth/login.py": '''"""User authentication module."""

def authenticate_user(username: str, password: str) -> bool:
    """Verify user credentials against the database."""
    # Hash the password with bcrypt
    hashed = hash_password(password)
    user = lookup_user(username)
    if user is None:
        return False
    return verify_hash(user.password_hash, hashed)

def hash_password(password: str) -> str:
    """Generate a secure password hash."""
    import hashlib
    salt = generate_salt()
    return hashlib.sha256((salt + password).encode()).hexdigest()

def generate_salt() -> str:
    """Generate a random salt for password hashing."""
    import secrets
    return secrets.token_hex(16)

def verify_hash(stored: str, provided: str) -> bool:
    """Constant-time hash comparison to prevent timing attacks."""
    if len(stored) != len(provided):
        return False
    result = 0
    for a, b in zip(stored, provided):
        result |= ord(a) ^ ord(b)
    return result == 0
''',
    "auth/session.py": '''"""Session management for authenticated users."""

class SessionManager:
    """Manages user sessions with expiry and refresh tokens."""

    def __init__(self, ttl_seconds: int = 3600):
        self.sessions = {}
        self.ttl = ttl_seconds

    def create_session(self, user_id: str) -> str:
        """Create a new session token for the given user."""
        import secrets
        token = secrets.token_urlsafe(32)
        self.sessions[token] = {
            "user_id": user_id,
            "created_at": time.time(),
            "expires_at": time.time() + self.ttl,
        }
        return token

    def validate_session(self, token: str) -> bool:
        """Check if a session token is valid and not expired."""
        session = self.sessions.get(token)
        if session is None:
            return False
        return session["expires_at"] > time.time()

    def revoke_session(self, token: str) -> None:
        """Invalidate a session token."""
        self.sessions.pop(token, None)
''',
    "auth/oauth.py": '''"""OAuth2 integration for third-party authentication."""

class OAuthProvider:
    """Base class for OAuth2 providers."""

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri

    def get_authorization_url(self) -> str:
        """Generate the OAuth2 authorization URL."""
        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
            "scope": "openid profile email",
        }
        return self.auth_endpoint + "?" + "&".join(f"{k}={v}" for k, v in params.items())

    def exchange_code(self, code: str) -> dict:
        """Exchange authorization code for access token."""
        pass

    def get_user_info(self, access_token: str) -> dict:
        """Fetch user profile information using access token."""
        pass
''',
    "db/connection.py": '''"""Database connection pooling."""

class ConnectionPool:
    """Thread-safe connection pool for database access."""

    def __init__(self, dsn: str, min_size: int = 5, max_size: int = 20):
        self.dsn = dsn
        self.min_size = min_size
        self.max_size = max_size
        self._pool = []
        self._in_use = set()

    def acquire(self):
        """Get a connection from the pool."""
        if self._pool:
            conn = self._pool.pop()
        elif len(self._in_use) < self.max_size:
            conn = self._create_connection()
        else:
            raise RuntimeError("Connection pool exhausted")
        self._in_use.add(id(conn))
        return conn

    def release(self, conn):
        """Return a connection to the pool."""
        self._in_use.discard(id(conn))
        if len(self._pool) < self.min_size:
            self._pool.append(conn)

    def _create_connection(self):
        """Create a new database connection."""
        pass
''',
    "db/migrations.py": '''"""Database schema migration system."""

class MigrationRunner:
    """Applies database migrations in order."""

    def __init__(self, connection):
        self.conn = connection
        self.applied = set()

    def apply(self, migration_id: str, sql_up: str, sql_down: str) -> None:
        """Apply a single migration if not already applied."""
        if migration_id in self.applied:
            return
        self.conn.execute(sql_up)
        self.applied.add(migration_id)

    def rollback(self, migration_id: str, sql_down: str) -> None:
        """Rollback a previously applied migration."""
        if migration_id not in self.applied:
            return
        self.conn.execute(sql_down)
        self.applied.discard(migration_id)

    def get_pending(self, all_migrations: list) -> list:
        """Return migrations that have not been applied yet."""
        return [m for m in all_migrations if m.id not in self.applied]
''',
    "db/queries.py": '''"""Common database query builders."""

class QueryBuilder:
    """Fluent SQL query builder."""

    def __init__(self, table: str):
        self.table = table
        self._select = ["*"]
        self._where = []
        self._order = []
        self._limit = None

    def select(self, *columns):
        self._select = list(columns)
        return self

    def where(self, condition: str, *params):
        self._where.append((condition, params))
        return self

    def order_by(self, column: str, desc: bool = False):
        self._order.append((column, desc))
        return self

    def limit(self, n: int):
        self._limit = n
        return self

    def build(self) -> str:
        """Build the SQL query string."""
        cols = ", ".join(self._select)
        sql = f"SELECT {cols} FROM {self.table}"
        if self._where:
            clauses = " AND ".join(c for c, _ in self._where)
            sql += f" WHERE {clauses}"
        if self._order:
            parts = [f"{c} {'DESC' if d else 'ASC'}" for c, d in self._order]
            sql += f" ORDER BY {', '.join(parts)}"
        if self._limit:
            sql += f" LIMIT {self._limit}"
        return sql
''',
    "api/routes.py": '''"""API route definitions."""

class Router:
    """HTTP request router with middleware support."""

    def __init__(self):
        self.routes = {}
        self.middleware = []

    def get(self, path: str):
        """Decorator to register a GET handler."""
        def decorator(func):
            self.routes[("GET", path)] = func
            return func
        return decorator

    def post(self, path: str):
        """Decorator to register a POST handler."""
        def decorator(func):
            self.routes[("POST", path)] = func
            return func
        return decorator

    def use(self, middleware_func):
        """Add middleware to the pipeline."""
        self.middleware.append(middleware_func)

    def dispatch(self, method: str, path: str, request: dict) -> dict:
        """Route a request to the appropriate handler."""
        handler = self.routes.get((method, path))
        if handler is None:
            return {"status": 404, "body": "Not Found"}
        for mw in self.middleware:
            request = mw(request)
        return handler(request)
''',
    "api/middleware.py": '''"""API middleware components."""

def cors_middleware(request: dict) -> dict:
    """Add CORS headers to the request context."""
    request.setdefault("headers", {})
    request["headers"]["Access-Control-Allow-Origin"] = "*"
    request["headers"]["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE"
    return request

def rate_limiter(max_requests: int = 100, window_seconds: int = 60):
    """Rate limiting middleware factory."""
    counters = {}

    def middleware(request: dict) -> dict:
        client_ip = request.get("remote_addr", "unknown")
        current = counters.get(client_ip, {"count": 0, "reset_at": 0})
        import time
        now = time.time()
        if now > current["reset_at"]:
            current = {"count": 0, "reset_at": now + window_seconds}
        current["count"] += 1
        counters[client_ip] = current
        if current["count"] > max_requests:
            raise RuntimeError("Rate limit exceeded")
        return request

    return middleware

def auth_middleware(request: dict) -> dict:
    """Validate authentication token in request headers."""
    token = request.get("headers", {}).get("Authorization", "")
    if not token.startswith("Bearer "):
        raise RuntimeError("Unauthorized: missing bearer token")
    request["auth_token"] = token[7:]
    return request
''',
    "api/serializers.py": '''"""Request/response serialization."""

class Serializer:
    """Base serializer for API objects."""

    fields = ()

    def serialize(self, obj: dict) -> dict:
        """Convert an object to its API representation."""
        return {k: obj.get(k) for k in self.fields if k in obj}

    def deserialize(self, data: dict) -> dict:
        """Parse incoming data into internal format."""
        result = {}
        for field in self.fields:
            if field in data:
                result[field] = data[field]
        return result

class UserSerializer(Serializer):
    fields = ("id", "username", "email", "created_at")

class PostSerializer(Serializer):
    fields = ("id", "title", "body", "author_id", "created_at", "updated_at")
''',
    "utils/cache.py": '''"""In-memory caching utilities."""

import time

class LRUCache:
    """Least Recently Used cache with TTL support."""

    def __init__(self, max_size: int = 1000, ttl: float = 300.0):
        self.max_size = max_size
        self.ttl = ttl
        self._store = {}
        self._order = []

    def get(self, key: str):
        """Get a value from cache, or None if expired/missing."""
        entry = self._store.get(key)
        if entry is None:
            return None
        if time.time() > entry["expires_at"]:
            self.delete(key)
            return None
        # Move to end (most recently used)
        self._order.remove(key)
        self._order.append(key)
        return entry["value"]

    def set(self, key: str, value, ttl: float = None):
        """Store a value in cache."""
        if key in self._store:
            self._order.remove(key)
        elif len(self._store) >= self.max_size:
            oldest = self._order.pop(0)
            del self._store[oldest]
        self._store[key] = {
            "value": value,
            "expires_at": time.time() + (ttl or self.ttl),
        }
        self._order.append(key)

    def delete(self, key: str):
        """Remove an entry from cache."""
        self._store.pop(key, None)
        if key in self._order:
            self._order.remove(key)
''',
    "utils/validators.py": '''"""Input validation utilities."""

import re

def validate_email(email: str) -> bool:
    """Validate an email address format."""
    pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email))

def validate_password(password: str) -> list:
    """Check password strength and return list of issues."""
    issues = []
    if len(password) < 8:
        issues.append("Password must be at least 8 characters")
    if not re.search(r"[A-Z]", password):
        issues.append("Password must contain uppercase letter")
    if not re.search(r"[a-z]", password):
        issues.append("Password must contain lowercase letter")
    if not re.search(r"[0-9]", password):
        issues.append("Password must contain a digit")
    return issues

def sanitize_html(text: str) -> str:
    """Remove HTML tags from text to prevent XSS."""
    return re.sub(r"<[^>]+>", "", text)

def validate_url(url: str) -> bool:
    """Validate a URL format."""
    pattern = r"^https?://[a-zA-Z0-9.-]+(?:/[a-zA-Z0-9._~:/?#@!$&()*+,;=-]*)?$"
    return bool(re.match(pattern, url))
''',
    "utils/logging.py": '''"""Structured logging utilities."""

import json
import time

class StructuredLogger:
    """Logger that outputs structured JSON log entries."""

    def __init__(self, name: str, level: str = "INFO"):
        self.name = name
        self.level = level
        self._levels = {"DEBUG": 0, "INFO": 1, "WARN": 2, "ERROR": 3}

    def _should_log(self, level: str) -> bool:
        return self._levels.get(level, 0) >= self._levels.get(self.level, 0)

    def _emit(self, level: str, message: str, **context):
        if not self._should_log(level):
            return
        entry = {
            "timestamp": time.time(),
            "level": level,
            "logger": self.name,
            "message": message,
            **context,
        }
        print(json.dumps(entry))

    def info(self, message: str, **ctx):
        self._emit("INFO", message, **ctx)

    def error(self, message: str, **ctx):
        self._emit("ERROR", message, **ctx)

    def debug(self, message: str, **ctx):
        self._emit("DEBUG", message, **ctx)

    def warn(self, message: str, **ctx):
        self._emit("WARN", message, **ctx)
''',
}


def _create_realistic_codebase(root: str) -> list:
    """Create a realistic Python codebase with 100 files."""
    rng = random.Random(42)
    files_created = []

    # Create template files
    for relpath, content in _FILE_TEMPLATES.items():
        fullpath = os.path.join(root, relpath)
        os.makedirs(os.path.dirname(fullpath), exist_ok=True)
        with open(fullpath, "w", encoding="utf-8") as f:
            f.write(content)
        files_created.append(fullpath)

    # Generate additional files to reach 100
    domains = list(_FILE_TEMPLATES.keys())
    domain_dirs = ["auth", "db", "api", "utils", "models", "services", "tests", "config"]
    extra_count = 100 - len(files_created)

    suffixes = [
        "handler", "manager", "service", "controller", "helper",
        "processor", "adapter", "factory", "builder", "wrapper",
    ]
    topics = [
        "user", "payment", "notification", "search", "analytics",
        "report", "export", "import", "sync", "scheduler",
        "queue", "worker", "monitor", "health", "config",
    ]

    for i in range(extra_count):
        domain_dir = rng.choice(domain_dirs)
        topic = rng.choice(topics)
        suffix = rng.choice(suffixes)
        filename = f"{topic}_{suffix}.py"
        fullpath = os.path.join(root, domain_dir, filename)
        os.makedirs(os.path.dirname(fullpath), exist_ok=True)

        # Generate content
        content = f'"""{topic.title()} {suffix} module."""\n\n'
        content += f"import time\n\n"
        num_funcs = rng.randint(3, 8)
        for j in range(num_funcs):
            func_name = f"{rng.choice(['get', 'create', 'update', 'delete', 'process', 'validate', 'handle'])}_{topic}"
            if j > 0:
                func_name += f"_{j}"
            content += f"def {func_name}(**kwargs):\n"
            content += f'    """{topic} {suffix} operation {j}."""\n'
            for _ in range(rng.randint(3, 12)):
                content += f"    # {' '.join(rng.choices(topics + suffixes, k=rng.randint(3, 7)))}\n"
            content += f"    pass\n\n"

        with open(fullpath, "w", encoding="utf-8") as f:
            f.write(content)
        files_created.append(fullpath)

    return files_created


# ---------------------------------------------------------------------------
# Benchmark queries
# ---------------------------------------------------------------------------

_E2E_QUERIES = [
    "authentication login password",
    "database connection pool",
    "API route handler middleware",
    "session token validation",
    "schema migration rollback",
    "SQL query builder select",
    "rate limiter middleware",
    "cache LRU expiry",
    "validate email password",
    "structured logging JSON",
]


def _format_ns(ns: float) -> str:
    if ns >= 1_000_000_000:
        return f"{ns / 1_000_000_000:.2f} s"
    if ns >= 1_000_000:
        return f"{ns / 1_000_000:.2f} ms"
    if ns >= 1_000:
        return f"{ns / 1_000:.1f} us"
    return f"{ns:.0f} ns"


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the end-to-end pipeline benchmark."""
    print()
    print("=" * 75)
    print("  RBSP End-to-End Pipeline Benchmark")
    print("  Realistic codebase: 100 Python files across auth/db/api/utils")
    print("=" * 75)
    print()

    tmpdir = tempfile.mkdtemp(prefix="rbsp_e2e_bench_")
    try:
        # Phase 1: Create codebase
        src_dir = os.path.join(tmpdir, "src")
        print("Phase 1: Creating realistic codebase...", end=" ", flush=True)
        t0 = time.perf_counter_ns()
        files = _create_realistic_codebase(src_dir)
        create_ns = time.perf_counter_ns() - t0
        print(f"done ({len(files)} files, {_format_ns(create_ns)})")

        # Phase 2: Initialize engine
        RBSPEngine.reset()
        engine = RBSPEngine.get_instance()

        print("Phase 2: Initializing RBSP engine...", end=" ", flush=True)
        t1 = time.perf_counter_ns()
        engine.init(tmpdir)
        init_ns = time.perf_counter_ns() - t1
        print(f"done ({_format_ns(init_ns)})")

        # Phase 3: Index all files
        print("Phase 3: Indexing all files...", end=" ", flush=True)
        t2 = time.perf_counter_ns()
        stats = engine.index(src_dir)
        index_ns = time.perf_counter_ns() - t2
        print(
            f"done ({stats.files_indexed} files, "
            f"{_format_ns(index_ns)}, "
            f"{stats.files_indexed / (index_ns / 1_000_000_000):.0f} files/s)"
        )

        # Phase 4: Search queries
        print("Phase 4: Running search queries...")
        print()

        header = f"  {'#':>3} | {'Query':.<45} | {'Time':>12} | {'Results':>8}"
        print(header)
        print("  " + "-" * (len(header) - 2))

        query_timings = []
        for i, query in enumerate(_E2E_QUERIES, 1):
            # Run each query multiple times and take the median
            run_timings = []
            for _ in range(100):
                start = time.perf_counter_ns()
                results = engine.resolve(query, scope=src_dir)
                elapsed = time.perf_counter_ns() - start
                run_timings.append(elapsed)

            median_ns = statistics.median(run_timings)
            query_timings.append(median_ns)

            print(
                f"  {i:>3} | {query:.<45} | "
                f"{_format_ns(median_ns):>12} | "
                f"{len(results):>8}"
            )

        print()
        print("-" * 60)
        print()

        # Summary
        total_pipeline_ns = create_ns + init_ns + index_ns + sum(query_timings)
        avg_query_ns = statistics.mean(query_timings)
        median_query_ns = statistics.median(query_timings)
        max_query_ns = max(query_timings)
        min_query_ns = min(query_timings)

        print("  Pipeline Summary:")
        print(f"    Codebase creation:    {_format_ns(create_ns)}")
        print(f"    Engine init:          {_format_ns(init_ns)}")
        print(f"    Full index:           {_format_ns(index_ns)} ({stats.files_indexed} files)")
        print(f"    Query avg (median):   {_format_ns(avg_query_ns)} ({_format_ns(median_query_ns)} median)")
        print(f"    Query range:          {_format_ns(min_query_ns)} - {_format_ns(max_query_ns)}")
        print(f"    Total pipeline:       {_format_ns(total_pipeline_ns)}")
        print()
        print(f"    Index throughput:     {stats.files_indexed / (index_ns / 1_000_000_000):,.0f} files/s")
        print(f"    Query throughput:     {1_000_000_000 / avg_query_ns:,.0f} queries/s")
        print()

    finally:
        RBSPEngine.reset()
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()

"""
RBSP - Resonance-Based Semantic Protocol.

A revolutionary search/indexing protocol targeting near-instant O(1) resolution
through deterministic, content-derived natural signatures.

Quick start::

    from rbsp import resolve
    results = resolve("authentication logic")

    from rbsp import index
    stats = index("/my/project")
"""

from rbsp.runtime.api import resolve, search, index, init
from rbsp.runtime.engine import RBSPEngine

__version__ = "0.1.0"

__all__ = [
    "resolve",
    "search",
    "index",
    "init",
    "RBSPEngine",
    "__version__",
]

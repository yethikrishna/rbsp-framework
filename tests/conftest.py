"""Shared test fixtures for RBSP test suite.

Provides reusable temp directories, sample content, pre-built signatures,
and pre-configured core objects used across all test modules.
"""

import os
import sys
import tempfile
import shutil
import unittest

# Ensure src/ is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rbsp.core.encoding import NaturalSignature, compute_size_class
from rbsp.core.signature import SignatureGenerator, rbsp_hash
from rbsp.core.bloom import BloomFilter, CountingBloomFilter
from rbsp.core.lsh import LSHIndex, MinHasher, ngram_shingles, word_shingles
from rbsp.core.registry import SignatureRegistry, PerfectHashTable

# ---------------------------------------------------------------------------
# Sample content corpus
# ---------------------------------------------------------------------------

SAMPLE_TEXTS = [
    "The quick brown fox jumps over the lazy dog",
    "The quick brown fox leaps over the lazy dog",
    "A completely unrelated sentence about programming",
    "Python is a powerful programming language for data science",
    "Java is also a popular programming language",
    "def hello():\n    print('hello world')\n",
    "function hello() {\n    console.log('hello world');\n}\n",
    "class Foo:\n    def bar(self):\n        return 42\n",
    "",  # empty string
    "x",  # minimal string
]

SAMPLE_CODE = """\
import os
import sys

class SignatureEngine:
    def __init__(self, config):
        self.config = config
        self._cache = {}

    def process(self, data):
        if data in self._cache:
            return self._cache[data]
        result = self._compute(data)
        self._cache[data] = result
        return result

    def _compute(self, data):
        for item in data:
            if item.is_valid():
                yield item.transform()
"""

SAMPLE_PROSE = (
    "In the beginning was the Word, and the Word was with God, "
    "and the Word was God. The same was in the beginning with God. "
    "All things were made by him; and without him was not any thing "
    "made that was made. In him was life; and the life was the light of men."
)

# Fixed timestamp for deterministic tests
FIXED_TIMESTAMP = 1700000000.0


# ---------------------------------------------------------------------------
# Mixin providing common fixtures via setUp / tearDown
# ---------------------------------------------------------------------------

class RBSPTestCase(unittest.TestCase):
    """Base test case with shared RBSP fixtures.

    Subclasses get:
        self.tmp_dir        -- a fresh temporary directory (cleaned up after)
        self.generator      -- a SignatureGenerator instance
        self.sample_sigs    -- list of NaturalSignature for SAMPLE_TEXTS
        self.sample_texts   -- reference to SAMPLE_TEXTS
    """

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="rbsp_test_")
        self.generator = SignatureGenerator(ngram_size=3, num_hashes=128)
        self.sample_texts = SAMPLE_TEXTS
        self.sample_sigs = [
            self.generator.generate(t, timestamp=FIXED_TIMESTAMP)
            for t in SAMPLE_TEXTS
        ]

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def tmp_path(self, name: str) -> str:
        """Return a path inside the temp directory."""
        return os.path.join(self.tmp_dir, name)

    def make_sample_file(self, name: str, content: str) -> str:
        """Write *content* to a temp file and return its path."""
        path = self.tmp_path(name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

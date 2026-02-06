"""
RBSP Integration Layer.

Provides high-level integrations that connect the RBSP protocol to
real-world systems:

    - ``RBSPFileSystem``:   File system wrapper with automatic indexing.
    - ``GitIntegration``:   Git repository indexing and search.
"""

from rbsp.integration.filesystem import RBSPFileSystem
from rbsp.integration.git import GitIntegration

__all__ = [
    "RBSPFileSystem",
    "GitIntegration",
]

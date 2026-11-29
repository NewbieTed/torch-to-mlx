"""Function-defined patterns, incremental graph builds, and cached graph matching.

Call build_patterns at conversion startup and pass its snapshot to the rewrite
passes. Matching consumes that snapshot without tracing additional patterns.
"""

from .build import build_patterns

__all__ = ["build_patterns"]

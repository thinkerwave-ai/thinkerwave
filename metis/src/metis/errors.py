"""Errors that mean "fix your project or your command line" (exit code 2), as opposed to bugs."""

from __future__ import annotations


class UsageError(ValueError):
    """A configuration or usage problem the person can fix. Still a ValueError for older callers."""

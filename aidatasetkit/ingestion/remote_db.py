"""Explicit refusal of remote database ingestion (G1-15).

Local SQLite remains the only database reader (G1-14). PostgreSQL / SQLAlchemy
connections are refused deterministically without introducing network or DB
dependencies.
"""

from __future__ import annotations

from aidatasetkit.core.exceptions import UnsupportedFormatError

__all__ = ["refuse_postgresql", "refuse_sqlalchemy"]


def refuse_postgresql(*_args, **_kwargs) -> None:
    """Refuse PostgreSQL ingestion with a structured, machine-readable error."""
    raise UnsupportedFormatError(
        "PostgreSQL ingestion is not supported in-library. "
        "Remote database connections are refused by design (G1-15). "
        "Load a local table file or a pandas DataFrame instead. "
        "code=remote_db_unsupported format=postgresql"
    )


def refuse_sqlalchemy(*_args, **_kwargs) -> None:
    """Refuse SQLAlchemy-backed ingestion without adding that dependency."""
    raise UnsupportedFormatError(
        "SQLAlchemy / query-result ingestion is not supported in-library. "
        "Remote database connections are refused by design (G1-15). "
        "Load a local SQLite file, a table file, or a pandas DataFrame instead. "
        "code=remote_db_unsupported format=sqlalchemy"
    )

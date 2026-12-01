"""Database engine, session factory and connectivity helpers."""

import logging
import time
from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_engine() -> Engine:
    settings = get_settings()
    return create_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout_seconds,
        pool_pre_ping=True,
        echo=settings.db_echo,
        connect_args={"connect_timeout": settings.db_connect_timeout_seconds},
    )


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a session that is always closed."""
    session = get_session_factory()()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_database() -> float:
    """Run a trivial query and return round-trip latency in milliseconds.

    Raises the underlying SQLAlchemy error if the database is unreachable.
    """
    start = time.perf_counter()
    with get_engine().connect() as connection:
        connection.execute(text("SELECT 1"))
    return (time.perf_counter() - start) * 1000


def dispose_engine() -> None:
    if get_engine.cache_info().currsize:
        get_engine().dispose()
        logger.info("Database engine disposed")

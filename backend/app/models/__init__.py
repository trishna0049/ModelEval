"""ORM models.

Import every model module here so that ``Base.metadata`` is fully populated for
Alembic autogenerate. No domain models exist yet (Phase 1).
"""

from app.db.base import Base

__all__ = ["Base"]

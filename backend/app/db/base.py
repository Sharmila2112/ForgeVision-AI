"""Declarative base shared by all ORM models.

Phase 1 defines no tables. Models (inspections, model versions, experiments)
arrive in Phase 2–6 together with Alembic migrations.
"""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass

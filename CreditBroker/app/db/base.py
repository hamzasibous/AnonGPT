from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models.

    Import model modules in ``app.models`` so they register on this metadata
    before running migrations or metadata-based table creation.
    """

    pass

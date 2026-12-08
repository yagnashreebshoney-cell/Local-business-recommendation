"""
Database connection, session management, and utility functions for LocalLens.
"""

import os
import shutil
from datetime import datetime
from contextlib import contextmanager
from typing import Generator, Optional
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

# Import database configuration
from config import DATABASE_URL, DATA_DIR, BASE_DIR
from database.models import Base

# Ensure the database directory exists
os.makedirs(str(DATA_DIR), exist_ok=True)

# Session factory is created once and rebound when the engine changes,
# so modules that imported SessionLocal keep a working session.
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    future=True,
)

# Cached engines. Tests force a rebuild by setting _engine back to None.
_engine = None
_default_engine = None


def _make_engine(url: str):
    connect_args = {}
    if str(url).startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(
        url,
        connect_args=connect_args,
        echo=False,
        future=True,
    )


def get_engine(db_url: Optional[str] = None):
    """
    Return the active SQLAlchemy engine.

    Pass db_url to build an engine for that database (used by tests).
    That path does not rebind SessionLocal, so the running app keeps
    its own connection. With no argument, return the cached engine for
    DATABASE_URL, creating it on first use.
    """
    global _engine, _default_engine
    if db_url is not None:
        _engine = _make_engine(db_url)
        return _engine
    if _default_engine is None:
        _default_engine = _make_engine(DATABASE_URL)
    _engine = _default_engine
    SessionLocal.configure(bind=_default_engine)
    return _default_engine


# Bind the default engine at import so SessionLocal is usable immediately.
get_engine()


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """
    Context manager that yields a SQLAlchemy database session,
    handling commit on success, rollback on error, and closing the session.

    Usage:
        with get_db() as db:
            users = db.query(User).all()
    """
    db: Session = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """
    Initialize the database by creating all tables defined in models.
    """
    # Ensure data directory exists
    os.makedirs(str(DATA_DIR), exist_ok=True)
    Base.metadata.create_all(bind=get_engine())


def backup_database(backup_path: Optional[str] = None) -> str:
    """
    Create a backup copy of the SQLite database file.

    :param backup_path: Optional path for the destination backup file.
                        If not provided, a timestamped file in data/backups is generated.
    :return: Absolute path string of the created backup file.
    """
    if not DATABASE_URL.startswith("sqlite"):
        raise NotImplementedError("backup_database currently only supports SQLite databases.")

    # Extract SQLite database file path from URL
    db_file_str = DATABASE_URL.replace("sqlite:///", "")
    db_file = Path(db_file_str)
    if not db_file.is_absolute():
        db_file = BASE_DIR / db_file

    if not db_file.exists():
        raise FileNotFoundError(f"Source database file not found at: {db_file}")

    if backup_path:
        dest_path = Path(backup_path)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = DATA_DIR / "backups"
        os.makedirs(str(backup_dir), exist_ok=True)
        dest_path = backup_dir / f"local_business_backup_{timestamp}.db"

    os.makedirs(str(dest_path.parent), exist_ok=True)
    shutil.copy2(str(db_file), str(dest_path))

    return str(dest_path.resolve())

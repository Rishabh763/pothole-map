from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
REPO = Path(__file__).resolve().parents[1]
TEST_DB_URL = os.environ.get(
    "POTHOLE_TEST_DATABASE_URL", "postgresql+psycopg://pothole:pothole@localhost:5432/pothole_test"
)


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture
def settings(tmp_path: Path):
    from pothole.config import load_settings

    env = {
        "POTHOLE__DATABASE__URL": TEST_DB_URL,
        "POTHOLE__STORAGE__BACKEND": "local",
        "POTHOLE__STORAGE__LOCAL_ROOT": str(tmp_path / "storage"),
        "POTHOLE__PRIVACY__FACE_DETECTOR": "mock",
        "POTHOLE__PRIVACY__PLATE_DETECTOR": "mock",
        "POTHOLE__DETECT__BACKEND": "mock",
        "POTHOLE__GEO__SNAP__ENABLED": "false",
        "POTHOLE__LOGGING__JSON": "false",
    }
    return load_settings(environ=env)


def _ensure_database(url: str) -> bool:
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url

    u = make_url(url)
    admin = u.set(database="postgres")
    try:
        eng = create_engine(admin, isolation_level="AUTOCOMMIT")
        with eng.connect() as c:
            if not c.execute(text("SELECT 1 FROM pg_database WHERE datname=:d"), {"d": u.database}).scalar():
                c.execute(text(f'CREATE DATABASE "{u.database}"'))
        eng.dispose()
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def db_url() -> str:
    if not _ensure_database(TEST_DB_URL):
        pytest.skip(f"PostGIS not reachable at {TEST_DB_URL}")
    return TEST_DB_URL


@pytest.fixture
def db(db_url: str):
    """Fresh schema per test via Alembic (drop everything, upgrade head)."""
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    eng = create_engine(db_url)
    with eng.begin() as c:
        c.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
    cfg = Config(str(REPO / "worker" / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO / "worker" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")
    factory = sessionmaker(bind=eng, expire_on_commit=False)
    yield factory
    eng.dispose()


requires_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

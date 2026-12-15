import pytest

from pycfp.config import get_settings
from pycfp.db.models import Base
from pycfp.db.session import make_engine, set_engine


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Each test gets its own SQLite DB and raw cache directory."""
    monkeypatch.setenv("PYCFP_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("PYCFP_DB_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    get_settings.cache_clear()
    engine = make_engine(get_settings().database_url)
    Base.metadata.create_all(engine)
    set_engine(engine)
    yield
    engine.dispose()
    get_settings.cache_clear()

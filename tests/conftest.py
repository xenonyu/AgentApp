import pytest
import db.database as db_module
from db.database import init_db


@pytest.fixture(autouse=True)
def temp_db(monkeypatch, tmp_path):
    """每个测试使用独立的临时 SQLite 数据库，测试结束后自动清理。"""
    db_path = str(tmp_path / "test.db")
    monkeypatch.setattr(db_module, "DB_PATH", db_path)
    init_db()
    yield

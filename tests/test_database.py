import sys
import tempfile
import unittest
from pathlib import Path

from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.database import get_engine


class DatabaseTests(unittest.TestCase):
    def test_sqlite_engine_creates_missing_database_parent_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "missing" / "nested" / "database.sqlite"
            engine = get_engine(f"sqlite:///{database_path.as_posix()}")
            try:
                with engine.connect() as connection:
                    self.assertEqual(connection.execute(text("SELECT 1")).scalar(), 1)
                self.assertTrue(database_path.is_file())
            finally:
                engine.dispose()


if __name__ == "__main__":
    unittest.main()

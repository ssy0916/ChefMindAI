import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from dotenv import load_dotenv

load_dotenv(project_root / ".env")

from common.logger import setup_logging

setup_logging()

from services.document_ingestion import run_worker


if __name__ == "__main__":
    run_worker()

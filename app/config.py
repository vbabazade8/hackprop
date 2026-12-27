"""Settings from environment and an optional .env file (no extra dependency)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if value and key not in os.environ:
            os.environ[key] = value


_load_dotenv(ROOT / ".env")

HP_URL = os.getenv("HP_URL", "http://127.0.0.1:8765").rstrip("/")  # account service used by POST /chat
# Practice-mode simulator used by our chat UI (and the /practice proxy for remote testing)
PRACTICE_URL = os.getenv("PRACTICE_URL", "http://127.0.0.1:8765").rstrip("/")
PRACTICE_PROXY = os.getenv("PRACTICE_PROXY", "1") == "1"
RAG_K = int(os.getenv("RAG_K", "5"))  # sections retrieved per question (app/rag.py)
VAR_DIR = Path(os.getenv("VAR_DIR", str(ROOT / "var")))
VAR_DIR.mkdir(parents=True, exist_ok=True)

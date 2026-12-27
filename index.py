"""Vercel entry point: the chat and the account simulator in one process, sessions carried by the browser.

Locally use `python run.py`; this file runs the same app the way a serverless host does.
"""
import os
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "sim")]

from service import Server, Store  # noqa: E402  (the organizers' simulator)

tmp = Path(os.environ.setdefault("VAR_DIR", str(Path(tempfile.gettempdir()) / "hackprop")))  # the only writable place
tmp.mkdir(parents=True, exist_ok=True)
sim_store = Store(tmp / "practice.sqlite3")
sim = Server(sim_store, 0, practice=True)  # loopback only, any free port
threading.Thread(target=sim.serve_forever, daemon=True).start()
os.environ["HP_URL"] = os.environ["PRACTICE_URL"] = f"http://127.0.0.1:{sim.server_port}"
os.environ.setdefault("PRACTICE_PROXY", "0")

from app import snapshot  # noqa: E402
from app.main import app  # noqa: E402,F401  (after the settings above)

KEY_FILE = ROOT / "data" / "snapshot.key"  # made by scripts/vercel_build.py, the same in every instance of a deployment
key = os.getenv("SNAPSHOT_KEY", "").encode() or (KEY_FILE.read_bytes() if KEY_FILE.is_file() else b"")
if key:
    snapshot.enable(sim_store, key)

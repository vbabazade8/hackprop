"""Per-session state and per-request reply cache in SQLite (survives restarts)."""
import json
import sqlite3
import threading
import time
from collections import defaultdict

from .config import VAR_DIR

_DB = VAR_DIR / "state.sqlite3"
_conn = sqlite3.connect(str(_DB), check_same_thread=False, isolation_level=None)
_conn.execute("PRAGMA journal_mode=WAL")
_conn.executescript("""
CREATE TABLE IF NOT EXISTS sessions(sid TEXT PRIMARY KEY, state TEXT NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS replies(sid TEXT NOT NULL, rid TEXT NOT NULL, body TEXT NOT NULL, created REAL NOT NULL,
  PRIMARY KEY(sid, rid));
""")
_db_lock = threading.Lock()
_session_locks = defaultdict(threading.Lock)
_locks_guard = threading.Lock()


def session_lock(sid: str) -> threading.Lock:
    with _locks_guard:
        return _session_locks[sid]


def new_state() -> dict:
    return {
        "history": [],          # [{"role": "user"|"assistant", "text": str}]
        "pending": None,        # {"rid", "version", "pack_id", "mobile", "wallet"}
        "voided": False,        # a quote was cancelled and not replaced yet
        "wallet_allowed": None, # None unknown, True allowed, False refused
        "budget_q": 0,
        "wallet_cap_q": 0,      # most the subscriber lets us take from the wallet, qəpik; 0 = no limit
        "unverified": None,     # quote whose activation outcome is unknown
        "topic": None,          # {"ids", "told", "overview"}: what the chat is about (app/topic.py)
        "last_rid": None,       # request_id of the session's last finished turn
    }


def load(sid: str) -> dict:
    with _db_lock:
        row = _conn.execute("SELECT state FROM sessions WHERE sid=?", (sid,)).fetchone()
    state = new_state()
    if row:
        state.update(json.loads(row[0]))
    return state


def save(sid: str, state: dict) -> None:
    body = json.dumps(state, ensure_ascii=False)
    with _db_lock:
        _conn.execute("INSERT INTO sessions VALUES(?,?,?) ON CONFLICT(sid) DO UPDATE SET state=excluded.state, updated=excluded.updated",
                      (sid, body, time.time()))


def cached_reply(sid: str, rid: str):
    with _db_lock:
        row = _conn.execute("SELECT body FROM replies WHERE sid=? AND rid=?", (sid, rid)).fetchone()
    return json.loads(row[0]) if row else None


def store_reply(sid: str, rid: str, body: dict) -> None:
    with _db_lock:
        _conn.execute("INSERT OR IGNORE INTO replies VALUES(?,?,?,?)", (sid, rid, json.dumps(body, ensure_ascii=False), time.time()))

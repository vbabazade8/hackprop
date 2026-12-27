"""Keep a chat alive on a host without a disk (Vercel): the browser carries a signed copy of its own session.

A serverless instance keeps files only while it lives, and the next message may reach another instance. So every UI
answer returns the session (the practice account and the chat state), compressed and signed; the page sends it back
with the next message, and an instance that does not know the session, or knows an older one, restores it first.
Signed, because it holds the test balance. It never holds an account_token, only the hash the simulator stores.
Off unless enable() is called (index.py); a normal server keeps everything in its own SQLite files.
"""
import base64
import binascii
import hashlib
import hmac
import json
import sqlite3
import zlib

from . import store

MAX_CHARS = 300_000
TABLES = {  # parents first; events.seq is left out, every database numbers its own
    "sessions": "sid,team,state,fault,current_rid,created", "turns": "rid,sid,token_hash,ver,created",
    "orders": "sid,quote_rid,rid,body,receipt", "voided": "sid,quote_rid", "events": "sid,rid,kind,detail,created"}
_sim = None  # the simulator's Store
_key = b""


def enable(sim_store, key: bytes) -> None:
    global _sim, _key
    if len(key) < 16:
        raise ValueError("snapshot key too short")
    _sim, _key = sim_store, key


def _sign(body: bytes) -> str:
    return hmac.new(_key, body, hashlib.sha256).hexdigest()


def dump(sid: str):
    """The signed session, or None when snapshots are off or the session is unknown or too big."""
    if _sim is None:
        return None
    with _sim.tx(False) as db:
        order = {"events": " ORDER BY seq"}
        rows = {t: [list(r) for r in db.execute(f"SELECT {cols} FROM {t} WHERE sid=?{order.get(t, '')}", (sid,))]
                for t, cols in TABLES.items()}
    if not rows["sessions"]:
        return None
    raw = json.dumps({"sid": sid, "rows": rows, "chat": store.load(sid)}, ensure_ascii=False).encode()
    body = base64.urlsafe_b64encode(zlib.compress(raw, 6))
    text = _sign(body) + "." + body.decode()
    return text if len(text) <= MAX_CHARS else None


def restore(sid, text) -> bool:
    """Load a snapshot of session `sid` if it is ours and newer than what this instance has. True if loaded."""
    if _sim is None or not isinstance(sid, str) or not isinstance(text, str) or len(text) > MAX_CHARS:
        return False
    sig, _, body = text.partition(".")
    if not hmac.compare_digest(sig.encode(), _sign(body.encode()).encode()):
        return False
    try:
        data = json.loads(zlib.decompress(base64.urlsafe_b64decode(body)))
    except (ValueError, binascii.Error, zlib.error):
        return False
    if data["sid"] != sid:
        return False
    with store.session_lock(sid):
        try:
            with _sim.tx() as db:
                have = db.execute("SELECT count(*) FROM events WHERE sid=?", (sid,)).fetchone()[0]
                if have >= len(data["rows"]["events"]):
                    return False
                for t in reversed(TABLES):
                    db.execute(f"DELETE FROM {t} WHERE sid=?", (sid,))
                for t, cols in TABLES.items():
                    marks = ",".join("?" * len(cols.split(",")))
                    db.executemany(f"INSERT INTO {t}({cols}) VALUES({marks})", data["rows"][t])
        except sqlite3.Error:
            return False
        store.save(sid, data["chat"])
    return True

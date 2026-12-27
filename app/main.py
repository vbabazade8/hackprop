"""HTTP layer: POST /chat, plus the chat UI and its practice-mode helpers."""
import asyncio
import json
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import anyio
from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import assistant, hp, kb, rag, redact, snapshot, store
from .config import HP_URL, PRACTICE_PROXY, PRACTICE_URL, ROOT
from .engine import PACKS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")


@asynccontextmanager
async def lifespan(_app):
    # Each turn holds a worker thread for its account service calls; the default of 40 is too few under load.
    anyio.to_thread.current_default_thread_limiter().total_tokens = 128
    kb.rows(), kb.all_ids()  # read at startup, not during a turn
    rag.warm()  # load the local embedding model now, so the first question is not the slow one
    yield


app = FastAPI(title="HackProp assistant (local RAG)", lifespan=lifespan)
FIELDS = ("session_id", "request_id", "message", "account_token")
CHAT_GUARD_S = 18.5
_chat_pool = ThreadPoolExecutor(max_workers=128, thread_name_prefix="chat")  # one thread per turn in flight


def bad(msg: str, status: int = 400):
    return JSONResponse({"error": msg}, status_code=status)


# The kit asks for the full /chat URL, the 19 Dec announcement for the base URL "without /chat".
# The same handler answers on every path either reading can produce, so neither costs the evaluation.
@app.post("/chat")
@app.post("/chat/")
@app.post("/")
@app.post("/chat/chat")
async def chat(request: Request):
    try:
        turn = await request.json()
    except ValueError:
        return bad("bad_json")
    # an empty message is a valid turn (answered with a clarification); ids and token must be present
    if not isinstance(turn, dict) or not all(isinstance(turn.get(k), str) and (k == "message" or turn[k].strip())
                                             for k in FIELDS):
        return bad("bad_body")
    turn = {k: turn[k] for k in FIELDS}
    # Blocking work runs in a worker thread. The turn has its own time budget; this guard
    # only makes sure the caller always gets HTTP 200 JSON before its 20 s cutoff, even on a bug.
    try:
        fut = asyncio.get_running_loop().run_in_executor(_chat_pool, assistant.answer, turn)
        result = await asyncio.wait_for(asyncio.shield(fut), CHAT_GUARD_S)
    except asyncio.TimeoutError:
        logging.getLogger("chat").error("turn exceeded %.1fs", CHAT_GUARD_S)
        result = {"reply": "Sorğunuz hələ emal olunur. Zəhmət olmasa bir az sonra yenidən yazın; heç nə təsdiqlənmədən ödəniş edilmir.",
                  "source_ids": []}
    except Exception:
        logging.getLogger("chat").exception("turn crashed")
        result = {"reply": "Bağışlayın, texniki xəta baş verdi. Zəhmət olmasa mesajınızı bir az sonra təkrar yazın.", "source_ids": []}
    return JSONResponse(result)


@app.get("/health")
def health():
    return {"ok": True, "search": rag.mode(), "account_service": "practice" if HP_URL == PRACTICE_URL else "organizers",
            "kb": kb.LOADED_FROM.get(kb.SHARED, "not loaded")}


# ---------------- Chat UI (local practice account service) ----------------

# Rate limit for the public UI endpoints only (never /chat or /health): per client IP, sliding 60 s window.
RATE_WINDOW_S = 60
RATE_LIMITS = {"/api/ui/send": ("turn", 30), "/api/ui/retry": ("turn", 30), "/api/ui/state": ("state", 60)}
_hits: dict = {}  # (ip, bucket) -> deque of request times
_hits_lock = threading.Lock()


class RateLimited(Exception):
    def __init__(self, retry_after: int):
        self.retry_after = retry_after


@app.exception_handler(RateLimited)
async def _rate_limited(_request: Request, e: RateLimited):
    return JSONResponse({"error": "rate_limited", "retry_after": e.retry_after}, status_code=429,
                        headers={"Retry-After": str(e.retry_after)})


def client_ip(request: Request) -> str:
    if os.getenv("VERCEL"):  # set by Vercel itself, a visitor cannot forge it there
        return request.headers.get("x-real-ip") or "unknown"
    return request.headers.get("fly-client-ip") or (request.client.host if request.client else "unknown")


async def ui_rate_limit(request: Request):
    bucket, limit = RATE_LIMITS.get(request.url.path, ("turn", 30))
    key, now = (client_ip(request), bucket), time.monotonic()
    with _hits_lock:
        q = _hits.setdefault(key, deque())
        while q and now - q[0] >= RATE_WINDOW_S:
            q.popleft()
        if len(q) >= limit:
            raise RateLimited(max(1, int(RATE_WINDOW_S - (now - q[0])) + 1))
        q.append(now)
        if len(_hits) > 10000:  # forget clients that went quiet, so the table stays small
            for k in [k for k, v in _hits.items() if not v or now - v[-1] >= RATE_WINDOW_S]:
                del _hits[k]


UI_LIMIT = [Depends(ui_rate_limit)]

@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/kb")
def kb_titles():
    rows = kb.rows(("core", "policy", "optional"))
    return {sid: {"title": r["title"], "text": r["text"]} for sid, r in rows.items()}


@app.get("/api/accounts")
def test_accounts():
    """The test accounts as a new chat starts with them, so the page shows a balance before the first message."""
    accounts = json.loads((ROOT / "sim" / "accounts.json").read_text(encoding="utf-8"))
    return {name: {k: v for k, v in a.items() if k != "fault"} for name, a in accounts.items()}


_last_turn = {}  # ui session -> last turn JSON (kept server-side, token never sent to the browser)
_ui_lock = threading.Lock()


def _ui_quote(session_id: str):
    """The offer waiting for a yes, exactly as the backend stored it (what a "Bəli" would activate), or None."""
    p = store.load(session_id).get("pending")
    if not p or p.get("pack_id") not in PACKS:
        return None
    pk = PACKS[p["pack_id"]]
    return {"pack_id": p["pack_id"], "gb": pk["gb"], "days": pk["days"], "price_q": pk["price"],
            "mobile_q": p["mobile"], "wallet_q": p["wallet"], "auto_renew": True}


def _ui_result(turn: dict, result: dict, elapsed: float, trace: dict):
    code, rep = hp.practice_report(turn["session_id"])
    state = rep.get("state") if code == 200 else None
    return {"session_id": turn["session_id"], "reply": result["reply"], "source_ids": result["source_ids"],
            "account": state, "purchases": rep.get("purchases") if code == 200 else None, "ms": int(elapsed * 1000),
            "quote": _ui_quote(turn["session_id"]), "trace": trace or None,
            "snapshot": snapshot.dump(turn["session_id"])}


@app.post("/api/ui/send", dependencies=UI_LIMIT)
def ui_send(body: dict):
    message = str(body.get("message", "")).strip()
    if not message:
        return bad("empty_message")
    # masked before it leaves for the practice service, which stores it; answer() masks again (idempotent)
    payload = {"message": redact.redact(message)[0]}
    if body.get("session_id"):
        payload["session_id"] = body["session_id"]
        snapshot.restore(body["session_id"], body.get("snapshot"))
    else:
        payload["fixture"] = body.get("fixture") or "split"
    code, turn = hp.practice_turn(payload)
    if code == 404:
        return bad("no_session", 404)
    if code != 200:
        return bad("practice_service_unavailable", 503)
    with _ui_lock:
        _last_turn[turn["session_id"]] = turn
    t, trace = time.monotonic(), {}  # trace: the "Necə qərar verdim?" panel (UI only, see app/decision_trace.py)
    result = assistant.answer(turn, PRACTICE_URL, trace)
    return _ui_result(turn, result, time.monotonic() - t, trace)


@app.post("/api/ui/retry", dependencies=UI_LIMIT)
def ui_retry(body: dict):
    """Re-send the last turn with the same request_id (technical retry demo)."""
    with _ui_lock:
        turn = _last_turn.get(body.get("session_id"))
    if not turn:
        return bad("no_turn")
    t, trace = time.monotonic(), {}  # trace: the "Necə qərar verdim?" panel (UI only, see app/decision_trace.py)
    result = assistant.answer(turn, PRACTICE_URL, trace)
    return _ui_result(turn, result, time.monotonic() - t, trace)


@app.post("/api/ui/state", dependencies=UI_LIMIT)
def ui_state(body: dict):
    snapshot.restore(body.get("session_id"), body.get("snapshot"))
    code, rep = hp.practice_report(str(body.get("session_id", "")))
    if code != 200:
        return bad("no_session", 404)
    return {"account": rep.get("state"), "purchases": rep.get("purchases"),
            "events": [e["event"] for e in rep.get("events", [])]}


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


# ---------------- Practice proxy (remote testing of a deployed /chat with the kit's scripts) ----------------
# Lets `check_public.py --url https://<app>/chat --service https://<app>` run against the deployed app
# while HP_URL still points at the bundled simulator. Turn it off with PRACTICE_PROXY=0.

if PRACTICE_PROXY:
    @app.post("/practice/turn")
    def practice_turn(body: dict):
        code, data = hp.practice_turn(body)
        return JSONResponse(data, status_code=code or 503)

    @app.post("/practice/report")
    def practice_report(body: dict):
        code, data = hp.practice_report(str(body.get("session_id", "")))
        return JSONResponse(data, status_code=code or 503)

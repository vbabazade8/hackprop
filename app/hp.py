"""Account service client: GET /account and POST /activate.

The account_token is only ever placed in the Authorization header here.
It is never logged, never used in a search and never returned to the user.
"""
import httpx

from .config import HP_URL, PRACTICE_URL

_client = httpx.Client(timeout=httpx.Timeout(4.0, connect=2.0), follow_redirects=False)


def _call(method: str, path: str, token: str, body=None, base: str = HP_URL):
    headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
    try:
        r = _client.request(method, base + path, headers=headers, json=body)
    except httpx.HTTPError:
        return 0, {"error": "transport_error"}
    try:
        data = r.json()
    except ValueError:
        data = {"error": "non_json"}
    return r.status_code, data if isinstance(data, dict) else {"error": "bad_shape"}


def account(token: str, base: str = HP_URL):
    return _call("GET", "/account", token, base=base)


def activate(token: str, quote_request_id: str, pack_id: str, version: int, mobile_q: int, wallet_q: int,
             base: str = HP_URL):
    body = {"quote_request_id": quote_request_id, "pack_id": pack_id, "version": int(version),
            "mobile_q": int(mobile_q), "wallet_q": int(wallet_q)}
    return _call("POST", "/activate", token, body, base=base)


# Practice-only helpers for our own chat UI (local service in practice mode).
def practice_turn(payload: dict):
    try:
        r = _client.post(PRACTICE_URL + "/practice/turn", json=payload)
        return r.status_code, r.json()
    except (httpx.HTTPError, ValueError):
        return 0, {"error": "transport_error"}


def practice_report(session_id: str):
    try:
        r = _client.post(PRACTICE_URL + "/practice/report", json={"session_id": session_id})
        return r.status_code, r.json()
    except (httpx.HTTPError, ValueError):
        return 0, {"error": "transport_error"}

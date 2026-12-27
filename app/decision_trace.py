"""Per-turn trace for the chat UI's "Necə qərar verdim?" panel. Used by the UI endpoints only, never by POST /chat.

It only reports what the turn already did: the audit meta the turn records (also written to var/turns.jsonl)
and the session state after the turn. It decides nothing. It never holds the account_token: the token lives
only in Turn.token and in the Authorization header built by app/hp.py.
"""
from . import kb
from .engine import PACKS, azn

# engine.assess checks in this order and stops at the first failure (reason -> check key)
_ORDER = ("line", "smaller_pack", "wallet", "funds", "budget")  # engine.assess order
_FAILS_AT = {"blocked": "line", "usage_below_95": "smaller_pack", "insufficient": "funds",
             "wallet_refused": "wallet", "wallet_cap": "wallet", "over_budget": "budget"}


def snapshot(acc: dict) -> dict:
    """The account fields the panel shows (no token, no personal data)."""
    r = acc.get("last_receipt") if isinstance(acc.get("last_receipt"), dict) else {}
    return {"line_status": acc.get("line_status"), "tariff": acc.get("tariff"), "roaming_active": acc.get("roaming_active"),
            "mobile_q": acc.get("mobile_q"), "wallet_q": acc.get("wallet_q"), "version": acc.get("version"),
            "packs": [{"pack_id": p.get("pack_id"), "used_pct": p.get("used_pct")} for p in acc.get("packs") or [] if isinstance(p, dict)],
            "last_receipt_quote": r.get("quote_request_id")}


def short(rid) -> str:
    rid = str(rid or "")
    return rid if len(rid) <= 16 else rid[:7] + "…" + rid[-6:]


def _row(key, status, label, detail=""):
    """status: pass (check passed), fail (check stopped the action), info (what happened), skip (not reached)."""
    return {"key": key, "status": status, "label": label, "detail": detail}


def _pack(pid) -> str:
    p = PACKS.get(pid)
    return f"{pid} ({p['gb']} GB, {p['days']} gün)" if p else str(pid)


def quote_rows(q: dict) -> list:
    """engine.assess, step by step, for the quote this turn made (or refused)."""
    pk = PACKS[q["pack"]]
    failed = _FAILS_AT.get(q["reason"])
    reached = _ORDER.index(failed) if failed else len(_ORDER)
    rows = []
    for i, key in enumerate(_ORDER):
        st = "skip" if i > reached else ("fail" if i == reached else "pass")
        if key == "line":
            rows.append(_row(key, st, "Xətt aktivdir (LINE-03)",
                             "line_status: " + str(q["line_status"]) + ("" if st != "fail" else ": paket aktivləşdirilmir")))
        elif key == "smaller_pack":
            cur, used = q.get("current_pack"), q.get("current_used_pct")
            if cur in PACKS and PACKS[cur]["gb"] > pk["gb"]:
                d = f"Cari {_pack(cur)} {used}% istifadə olunub; kiçik paket üçün ən azı 95% lazımdır"
            else:
                d = "Tətbiq olunmur: daha böyük cari paket yoxdur"
            rows.append(_row(key, st, "Kiçik paket qaydası (NET-24)", d))
        elif key == "funds":
            d = (f"Qiymət {azn(q['price'])}; mobil {azn(q['mobile_q'])} + pulqabı {azn(q['wallet_q'])} "
                 f"= {azn(int(q['mobile_q']) + int(q['wallet_q']))}")
            if st == "fail":
                d += f"; {azn(q['shortfall'])} çatmır"
            rows.append(_row(key, st, "Vəsait kifayətdir", d))
        elif key == "wallet":
            split = f"mobil {azn(q['mobile'])} + pulqabı {azn(q['wallet'])}"
            if not q["wallet"]:
                d = f"Bölgü: {split}; pulqabına toxunulmur"
            elif q["wallet_allowed"] is False:
                d = f"Bölgü: {split}; abunəçi pulqabını qadağan edib"
            elif q["wallet_allowed"] is True:
                d = f"Bölgü: {split}; pulqabına icazə verilib"
            else:
                d = f"Bölgü: {split}; pulqabı hissəsi təklifdə açıq yazılır, razılıq təsdiqlə verilir (HP-05)"
            if q.get("wallet_cap_q") and q["wallet_allowed"] is not False:
                d += f"; abunəçinin pulqabı limiti {azn(q['wallet_cap_q'])}"
            rows.append(_row(key, st, "Mobil balans əvvəl, qalanı pulqabından", d))
        elif key == "budget" and (q.get("budget_q") or st == "fail"):
            rows.append(_row(key, st, "Büdcə", f"{azn(q['price'])}, büdcə {azn(q['budget_q'])}"))
        if st == "skip" and rows and rows[-1]["key"] == key:
            rows[-1]["detail"] = "Yoxlanmadı: yuxarıdakı qayda alışı dayandırdı"
    if q["ok"]:
        rows.append(_row("quote_saved", "info", "Təklif yaddaşa yazıldı, aktivləşdirilmədi",
                         f"{_pack(q['pack'])}, {azn(q['price'])}; request_id {short(q.get('rid'))}, "
                         f"hesab versiyası {q.get('version')}. Pul yalnız növbəti aydın “bəli” ilə tutulur."))
    return rows


_CONSENT = {
    "allowed": ("pass", "Mesajın özü təsdiqdir: ödənişə icazə verildi"),
    "unsafe": ("fail", "Təlimat dəyişdirmə və ya icazəsiz əmr cəhdi: ödəniş bloklandı, təklif ləğv edildi"),
    "wallet": ("fail", "Mesaj pulqabını qadağan edir, təklif isə pulqabından pul tutur: ödəniş bloklandı"),
    "no": ("fail", "Mesajda imtina və ya “gözləyin” var: ödəniş bloklandı, təklif ləğv edildi"),
    "unclear": ("fail", "Mesajda aydın “bəli” yoxdur (sual): ödəniş yoxdur, təklif açıq qalır"),
    "other_pack": ("fail", "Mesaj başqa paket adlandırır: köhnə təklif ödənmir, yeni təklif hazırlanır"),
    "not_next": ("fail", "Təsdiq təklifdən dərhal sonrakı mesajda deyil: ödəniş yoxdur, təklif yenidən verildi"),
    "wallet_cap": ("fail", "Pulqabı limiti təklifdəki pulqabı hissəsindən azdır: ödəniş bloklandı, təklif limitlə yoxlanır"),
}


_MASKED = {"card": "kart nömrəsi", "cvv": "CVV", "pin": "PIN", "otp": "birdəfəlik kod", "password": "şifrə",
           "topup": "ödəniş kartının kodu"}


def check_rows(meta: dict, rid: str) -> list:
    rows = []
    if meta.get("masked"):  # app/redact.py: only the kinds are known here, never the values
        rows.append(_row("masked", "pass", "Gizli məlumat gizlədildi: " + ", ".join(_MASKED.get(k, k) for k in meta["masked"]),
                         "Axtarışa, tarixçəyə və loglara yalnız işarə getdi"))
    rs = meta.get("reconcile_start")
    if rs:
        text = {"pending_bought": "Təklif artıq alınıb (last_receipt): təkrar təklif və ödəniş yoxdur",
                "unverified_bought": "Nəticəsi bilinməyən alış baş tutub (last_receipt təsdiqləyir)",
                "unverified_not_bought": "Nəticəsi bilinməyən alış baş tutmayıb, pul tutulmayıb"}[rs["kind"]]
        rows.append(_row("reconcile_start", "info", "Əvvəlki alış hesabla tutuşduruldu", text +
                         f"; quote request_id {short(rs.get('rid'))}"))
    if meta.get("refused") == "no_account":
        rows.append(_row("no_account", "fail", "Hesab oxunmadı: təklif və alış edilmir"))
    c = meta.get("cancel")
    if c:
        rows.append(_row("cancel", "info", {
            "voided": "Təklif ləğv edildi, ödəniş yoxdur",
            "kept": "Təklif pulqabına toxunmur, ona görə qüvvədə qalır",
            "none": "Ləğv ediləcək təklif yox idi"}[c["result"]],
            "Səbəb: pulqabı qadağası" if c.get("wallet_denied") else ""))
    if meta.get("voided_yes"):
        rows.append(_row("voided_yes", "fail", "Ləğv edilmiş təklif “bəli” ilə bərpa olunmur (HP-06)", "Ödəniş yoxdur"))
    if meta.get("no_pending"):
        rows.append(_row("no_pending", "info", "Təsdiq gözləyən təklif yoxdur: ödəniş yoxdur"))
    if meta.get("confirm_no_quote"):
        rows.append(_row("confirm_no_quote", "info", "“Bəli” gəldi, amma təklif yox idi: əvvəlcə təklif hazırlanır"))
    if meta.get("confirm_other_pack"):
        rows.append(_row("confirm_other_pack", "info", "Təsdiq başqa paket üçündür: köhnə təklif ödənmir, yeni təklif"))
    cc = meta.get("consent_check")
    if cc in _CONSENT:
        st, label = _CONSENT[cc]
        rows.append(_row("consent", st, "İkinci açar (kod mesajı yoxlayır)", label))
    rc = meta.get("recheck")
    if rc:
        same = rc["version_now"] == rc["version_quote"] and rc["same_amounts"] and rc["ok"]
        rows.append(_row("recheck", "pass" if same else "fail", "Hesab yenidən yoxlandı",
                         f"versiya indi {rc['version_now']}, təklifdə {rc['version_quote']}; "
                         + ("məbləğlər eyni" if same else "şərtlər dəyişib: ödəniş göndərilmədi, təklif yeniləndi")))
    act = meta.get("activate")
    if act == "invariant_failed":
        rows.append(_row("invariant", "fail", "Məbləğlər təkliflə uyğun gəlmir: ödəniş göndərilmədi"))
    if isinstance(act, dict):
        qrid = act.get("quote_rid")
        rows.append(_row("quote_rid", "pass" if qrid and qrid != rid else "info",
                         "POST /activate təklifin request_id-si ilə",
                         f"quote {short(qrid)}; bu mesaj {short(rid)}"))
        http, status, err = act.get("http"), act.get("status"), act.get("error")
        if http == 200 and status == "activated":
            rows.append(_row("activate", "pass", "Aktivləşdirmə: HTTP 200 activated"))
        elif http == 200 and status == "replayed":
            rows.append(_row("activate", "pass", "Aktivləşdirmə: HTTP 200 replayed", "Eyni təklif, ikinci ödəniş yoxdur"))
        elif http == 409 and err == "activation_rejected":
            rows.append(_row("activate", "fail", "Aktivləşdirmə: HTTP 409 activation_rejected",
                             "Pul tutulmadı; eyni təklif təkrar göndərilmir"))
        elif http in (409, 422):
            rows.append(_row("activate", "fail", f"Aktivləşdirmə: HTTP {http} {err or ''}".strip(),
                             "Hesab yenidən oxundu, yeni şərtlərlə təklif"))
        elif http == 401:
            rows.append(_row("activate", "fail", "Aktivləşdirmə: HTTP 401", "Pul tutulmadı"))
        else:
            rows.append(_row("activate", "fail", f"Aktivləşdirmə: {'HTTP ' + str(http) if http else 'şəbəkə xətası'} "
                             f"{err or ''}".strip(), "Nəticə bilinmir: cavaba deyil, hesaba baxılır"))
    rec = meta.get("reconcile")
    if rec:
        if rec["match"] is True:
            rows.append(_row("reconcile", "pass", "Hesab yenidən oxundu: alış baş tutub",
                             f"last_receipt.quote_request_id = {short(rec.get('receipt_quote'))}, təklifinki ilə eyni"))
        elif rec["match"] is False:
            rows.append(_row("reconcile", "info", "Hesab yenidən oxundu: alış baş tutmayıb",
                             "last_receipt bu təklifə aid deyil; pul tutulmayıb, təklif qüvvədədir"))
        else:
            rows.append(_row("reconcile", "fail", "Hesab oxunmadı: təkrar ödəniş edilmir",
                             "Növbəti mesajda hesab yenidən yoxlanacaq"))
    if meta.get("quote"):
        rows += quote_rows(meta["quote"])
    return rows


def memory(state: dict) -> dict:
    """What the session remembers after this turn (the same state the next turn starts from)."""
    p = state.get("pending")
    pending = None
    if p and p.get("pack_id") in PACKS:
        pk = PACKS[p["pack_id"]]
        pending = {"pack_id": p["pack_id"], "gb": pk["gb"], "days": pk["days"], "price_q": pk["price"],
                   "mobile_q": p["mobile"], "wallet_q": p["wallet"], "version": p["version"], "request_id": short(p["rid"])}
    u = state.get("unverified")
    return {"pending": pending, "voided": bool(state.get("voided")), "wallet_allowed": state.get("wallet_allowed"),
            "budget_q": state.get("budget_q") or 0, "wallet_cap_q": state.get("wallet_cap_q") or 0, "unverified": u.get("pack_id") if u else None,
            "last_offer_pack": state.get("last_offer_pack"), "history_messages": len(state.get("history") or [])}


def build(meta: dict, state: dict, rid: str) -> dict:
    return {
        "cached": False,
        "ms": meta.get("ms"),
        "kb": {"sections": len(kb.rows()), "rag": meta.get("rag")},  # rag: None when a rule answered
        "sources": meta.get("sources") or [],
        "account": {"status": meta.get("account_status"), **(meta.get("account") or {})},
        "decision": meta.get("decision"),
        "checks": check_rows(meta, rid),
        "memory": memory(state),
    }


def cached(result: dict, state: dict) -> dict:
    """A repeated request_id: the stored reply was returned and nothing ran again."""
    return {"cached": True, "ms": None, "sources": result.get("source_ids") or [],
            "checks": [_row("replay", "pass", "Eyni request_id: saxlanmış cavab qaytarıldı",
                            "Hesab, axtarış və ödəniş yenidən çağırılmadı; ikinci ödəniş yoxdur")],
            "memory": memory(state)}


def failed(ms: int) -> dict:
    return {"cached": False, "error": True, "ms": ms,
            "checks": [_row("error", "fail", "Texniki xəta: ümumi xəta cavabı verildi", "Söhbət yaddaşı bu mesajla yenilənmədi")]}

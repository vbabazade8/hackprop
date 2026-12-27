"""Turn orchestration: idempotency, account read, one decision (app/decide.py), deterministic actions."""
import json
import logging
import re
import time

from . import decide, decision_trace, engine, hp, intents, kb, rag, redact, store, topic
from .config import HP_URL, VAR_DIR
from .consent import bare_yes, consent_check, named_pack, tariff_size
from .engine import PACKS, azn

log = logging.getLogger("assistant")
MAX_MSG_CHARS = 2000  # longer messages are cut in the stored history


def clip(text: str) -> str:
    """Keep the start and the end of an overlong message: the actual question is usually last."""
    if len(text) <= MAX_MSG_CHARS:
        return text
    return text[:500] + " [...] " + text[-(MAX_MSG_CHARS - 500):]


# Every rule in a turn reads at most this much of a message. Some of the regexes below are quadratic on long
# text, and a regex holds the GIL: one 100 KB message stalled every other turn in the process for seconds.
MAX_SCAN_CHARS = 4000


def cap(text: str) -> str:
    """Head and tail of an overlong message, used for the whole turn. clip(cap(x)) == clip(x)."""
    if len(text) <= MAX_SCAN_CHARS:
        return text
    return text[:1000] + " [...] " + text[-(MAX_SCAN_CHARS - 1000):]
EMPTY_REPLY = "Mesajınız boş gəldi. İnternet paketləri, tariflər, balans və ya xətlə bağlı nə ilə kömək edim?"
TURN_LOG = VAR_DIR / "turns.jsonl"
HISTORY_KEEP = 16


def reply(text: str, ids=()) -> dict:
    return {"reply": text.strip(), "source_ids": kb.clean_ids(ids)}


def merge_ids(*groups) -> list:
    out = []
    for g in groups:
        for i in g or []:
            if i not in out:
                out.append(i)
    return out


# ---------------- entry point ----------------

def answer(turn: dict, base: str = HP_URL, trace: dict = None) -> dict:
    """One turn. trace: the chat UI passes a dict to get the "Necə qərar verdim?" panel data
    (app/decision_trace.py); POST /chat never does."""
    # Card numbers, PINs and codes are masked here, once: the search, the history, the turn log, the reply cache
    # and the UI trace below never see them (app/redact.py).
    message, masked = redact.redact(cap(turn["message"]))
    turn = {**turn, "message": message}
    sid, rid = turn["session_id"], turn["request_id"]
    with store.session_lock(sid):
        cached = store.cached_reply(sid, rid)
        if cached is not None:
            if trace is not None:
                trace.update(decision_trace.cached(cached, store.load(sid)))
            return cached  # technical retry: same answer, no second payment
        t0 = time.monotonic()
        state = store.load(sid)
        meta = {"masked": masked} if masked else {}  # kinds only, never the values
        try:
            result = Turn(turn, state, meta, base).run()
        except Exception:
            log.exception("turn failed")
            if trace is not None:
                trace.update(decision_trace.failed(int((time.monotonic() - t0) * 1000)))
            return reply("Bağışlayın, texniki xəta baş verdi. Zəhmət olmasa mesajınızı bir az sonra təkrar yazın.")
        state["history"] = (state["history"] + [{"role": "user", "text": clip(turn["message"])},
                                                {"role": "assistant", "text": result["reply"]}])[-HISTORY_KEEP:]
        state["last_rid"] = rid  # consent counts only in the turn right after the offer (see Turn.offered_last_turn)
        store.save(sid, state)
        store.store_reply(sid, rid, result)
        meta.update(sid=sid, rid=rid, ms=int((time.monotonic() - t0) * 1000), sources=result["source_ids"])
        with open(TURN_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), **meta, "message": turn["message"], "reply": result["reply"]},
                               ensure_ascii=False) + "\n")
        if trace is not None:
            try:
                trace.update(decision_trace.build(meta, state, rid))
            except Exception:  # the panel is optional: a bug in it must never break the turn
                log.exception("trace failed")
        return result


class Turn:
    def __init__(self, turn: dict, state: dict, meta: dict, base: str = HP_URL):
        self.base = base  # account service for this turn
        self.token = turn["account_token"]  # used only for hp.* calls
        self.rid = turn["request_id"]
        self.msg = turn["message"]
        self.state = state
        self.meta = meta
        self.account = None
        self.t0 = time.monotonic()

    # ---------- main flow ----------
    def run(self) -> dict:
        code, acc = hp.account(self.token, self.base)
        self.meta["account_status"] = code
        self.account = acc if code == 200 else None
        if self.account:
            self.meta["account"] = decision_trace.snapshot(acc)
        pre = self.check_unverified()

        if not self.msg.strip():
            d = {"action": "answer", "reply": EMPTY_REPLY, "source_ids": []}  # nothing to decide
        else:
            d = decide.decide(self)
        self.meta["decision"] = {k: d.get(k) for k in ("action", "pack_id", "wallet", "budget_azn", "wallet_max_azn")}

        res = self.apply(d)
        used = (self.meta.get("rag") or {}).get("used")
        topic.remember(self.state, res, d, clear=used != [])
        if pre:
            res = reply(pre + " " + res["reply"], res["source_ids"])
        return res

    def apply(self, d: dict) -> dict:
        s = self.state
        action = d.get("action", "answer")
        pack = d.get("pack_id") if d.get("pack_id") in PACKS else None
        wallet = d.get("wallet", "unspecified")
        if wallet == "deny":
            s["wallet_allowed"] = False
        elif wallet == "allow":
            s["wallet_allowed"] = True
        try:
            s["budget_q"] = max(0, int(round(float(d.get("budget_azn") or 0) * 100)))
        except (TypeError, ValueError):
            pass
        if self.wallet_cap(d, wallet) == 0:
            wallet = "deny"  # "pulqabından 0 manat": the same as "do not use the wallet"
        text = (d.get("reply") or "").strip()
        ids = kb.clean_ids(d.get("source_ids"))
        pending = s["pending"]
        suggested = s.get("suggested")  # packs our last refusal said the balance can buy; they live one turn
        s["suggested"] = None
        if action == "quote" and not pending and self.account and bare_yes(self.msg) and (suggested or self.fresh_purchase()):
            action = "confirm"  # a bare "Bəli" with no open offer is never a new request for a pack

        if action in ("quote", "confirm") and self.account is None:
            self.meta["refused"] = "no_account"
            return reply("Hesab məlumatlarınızı hazırda oxuya bilmirəm, ona görə heç bir alış etmirəm. "
                         "Bir azdan yenidən yazın; problem qalarsa, onlayn dəstəkdə “Operator” yazın.", ["HP-08", "SUP-01"])

        if (pending and self.account and s.get("wallet_cap_q") and pending["wallet"] > s["wallet_cap_q"]
                and s["wallet_allowed"] is not False and not (action in ("quote", "confirm") and pack and pack != pending["pack_id"])):
            # a wallet limit below the open offer's wallet part (also inside a yes): never pay it, re-assess under the limit
            self.meta["wallet_cap_voids"] = {"action": action, "cap_q": s["wallet_cap_q"], "offer_wallet_q": pending["wallet"]}
            if action == "confirm":
                self.meta["consent_check"] = "wallet_cap"
            return self.quote(pending["pack_id"], "")
        # "do not use the wallet" voids only an offer that takes money from the wallet; a yes to a
        # mobile-only offer that repeats the earlier wallet condition is still a yes
        if action == "cancel" or (action != "quote" and wallet == "deny" and pending and pending["wallet"] > 0):
            return self.cancel(wallet == "deny", text, ids)
        if action == "confirm":
            if pending and pack and pack != pending["pack_id"]:
                # "yes, but the 6 GB one": consent is not to the quoted pack, so quote the new one instead
                self.meta["confirm_other_pack"] = True
                return self.quote(pack, "")
            if pending and pending["rid"] != self.rid:
                named = named_pack(self.msg)
                if named and named != pending["pack_id"]:
                    # the message names another size than the offer ("3 GB al" while 2 GB is offered): no payment
                    self.meta["consent_check"] = "other_pack"
                    if named == "other":
                        return reply("Ödəniş edilmədi. Hansı paketi istəyirsiniz: həftəlik 2 GB, "
                                     "28 günlük 3 GB və ya 28 günlük 6 GB?", ["NET-09", "NET-01", "NET-02"])
                    return self.quote(named, "")
                why = consent_check(self.msg, pending["wallet"])
                cap, rest = intents.wallet_cap_split(kb.normalize(self.msg))
                if why in ("wallet", "no") and cap is not None:
                    # "Bəli, pulqabından 3 manatdan çox tutma" to a 3,00 AZN wallet part: the limit (checked above), not a refusal
                    why = consent_check(rest, pending["wallet"])
                if why:
                    return self.not_a_yes(why, pending)
                if not self.offered_last_turn(pending):
                    # another turn came between the offer and this yes ("Bu paket avtomatik yenilənir?" -> "Bəli"):
                    # consent must be the next message after the offer (API.md step 3), so ask again, never pay
                    self.meta["consent_check"] = "not_next"
                    return self.quote(pending["pack_id"], "Ödəniş edilmədi.")
                self.meta["consent_check"] = "allowed"
                return self.activate(pending)
            if suggested and bare_yes(self.msg):
                # "Bəli" to our own refusal that listed what the balance can buy: offer it, never pay
                s["voided"] = False
                self.meta["suggested_yes"] = suggested
                if len(suggested) == 1:
                    return self.quote(suggested[0], "")
                s["suggested"] = suggested
                return reply("Ödəniş edilmədi. Hansı paketi istəyirsiniz: " + " və ya ".join(
                    f"{PACKS[x]['gb']} GB ({PACKS[x]['days']} gün, {azn(PACKS[x]['price'])})" for x in suggested) + "?", suggested)
            if s["voided"]:
                self.meta["voided_yes"] = True
                s["voided"] = False
                return reply("Əvvəlki təklif qüvvədən düşüb. Ödəniş edilmədi. Yeni təklif istəyirsiniz?", ["HP-06"])
            lp = self.fresh_purchase()
            if lp and bare_yes(self.msg):
                self.meta["already_active"] = lp["pack_id"]
                return self.already_active(lp)
            pack = pack or s.get("last_offer_pack")
            if not pack:
                self.meta["no_pending"] = True
                return reply("Hazırda təsdiq gözləyən təklif yoxdur. Hansı paketi istəyirsiniz: həftəlik 2 GB, 28 günlük 3 GB və ya 6 GB?")
            self.meta["confirm_no_quote"] = True
            return self.quote(pack, "")
        if action == "quote" and pack and tariff_size(self.msg) == PACKS[pack]["gb"]:
            # "DigiMax 3 GB tarifinə keçmək istəyirəm" is a tariff change (HP-01), not the 3 GB pack
            self.meta["tariff_not_pack"] = pack
            return self.cannot_sell()
        if action == "quote" and pack:
            return self.quote(pack, text, ids)
        if action == "quote":
            # a request for something this service cannot activate (a tariff, another pack from the KB)
            self.meta["quote_without_pack"] = True
            if not text:
                return self.cannot_sell()
        if pack and not pending:
            s["last_offer_pack"] = pack  # an info answer that recommends a pack: a later "yes" gets a real quote first
        if not text:
            return self.kb_answer()
        return reply(text if d.get("topic") else text + self.funds_note(text), ids)

    def wallet_cap(self, d: dict, wallet: str):
        """The most the subscriber lets us take from the wallet, remembered for the conversation (latest statement wins).
        From the decision and from the message itself: the lower one. 0 = do not use it."""
        s = self.state
        try:
            decided_q = max(0, int(round(float(d.get("wallet_max_azn") or 0) * 100)))
        except (TypeError, ValueError):
            decided_q = 0
        stated = [q for q in (decided_q or None, intents.wallet_cap(self.msg)) if q is not None]
        if not stated:
            if wallet == "allow" and intents.mentions_wallet(self.msg):
                s["wallet_cap_q"] = 0  # "pulqabından nə qədər lazımdırsa götür": a new permission without a limit
            return None
        if min(stated) == 0:
            s["wallet_allowed"] = False
        else:
            s["wallet_cap_q"] = min(stated)
        return min(stated)

    # ---------- replies from the knowledge base ----------
    def cannot_sell(self) -> dict:
        """A request to activate what this service cannot (a tariff change, a pack other than the three):
        say so, describe it from the KB with how to do it oneself, claim nothing done."""
        n, rows = kb.normalize(self.msg), kb.rows()
        if tariff_size(self.msg) or re.search(r"\b(digimax|premium)", n):
            tariff = [h.code for h in rag.retrieve(self.msg, 8) if h.code[:3] in ("DM-", "PP-")][:1]
            ids = merge_ids(tariff, ["PP-03" if "premium" in n else "DM-07", "TAR-02"])
            return reply("Tarif dəyişikliyini bu söhbətdə edə bilmirəm və heç nə dəyişmədim; bunu özünüz edə bilərsiniz. "
                         + " ".join(rows[i]["text"] for i in ids if i in rows), ["HP-01"] + ids)
        hits = [kb.rows()[h.code] for h in rag.retrieve(self.msg, 2) if h.code.startswith("NET") and rag.confident(h)][:1]
        text = ("Bu söhbətdə yalnız həftəlik 2 GB, 28 günlük 3 GB və 6 GB əlavə internet paketlərini almaq olar. "
                "Ödəniş edilmədi. ")
        if hits:
            return reply(text + " ".join(h["text"] for h in hits), ["HP-02"] + [h["source_id"] for h in hits])
        return reply(text + "Digər təkliflər üçün onlayn dəstəkdə “Operator” yazın.", ["HP-02", "SUP-01"])

    def kb_answer(self) -> dict:
        """A question no rule answers: retrieve the section that does (app/rag.py), or say it is not in the KB."""
        r = topic.question(self.msg, self.state)
        self.meta["rag"] = r["rag"]
        return reply(r["reply"], r["source_ids"])

    # ---------- actions ----------
    def done(self, receipt: dict = None):
        """A purchase finished: no offer is left to confirm, and wallet consent was for that purchase only (HP-05).
        The receipt is kept so that a later bare "Bəli" is answered with "already active", not a new quote."""
        s = self.state
        s["pending"], s["voided"], s["last_offer_pack"], s["suggested"] = None, False, None, None
        if receipt and receipt.get("pack_id") in PACKS:
            s["last_purchase"] = {"pack_id": receipt["pack_id"], "rid": receipt.get("quote_request_id"),
                                  "mobile": int(receipt.get("paid_mobile_q", 0)), "wallet": int(receipt.get("paid_wallet_q", 0))}
        if s.get("wallet_allowed"):
            s["wallet_allowed"] = None

    def offered_last_turn(self, pending: dict) -> bool:
        """Was this offer put to the subscriber in the previous turn of the session (made there, or re-asked there)?"""
        return self.state.get("last_rid") == pending.get("asked", pending["rid"])

    def reask(self, pending: dict) -> None:
        """This turn puts the open offer to the subscriber again: a yes in the next message confirms it.
        The quote's own request_id stays for /activate (a retry after 503 must stay idempotent)."""
        pending["asked"] = self.rid

    def fresh_purchase(self):
        """The purchase this session made last, if the account's last receipt is still that purchase."""
        lp = self.state.get("last_purchase")
        r = (self.account or {}).get("last_receipt") or {}
        return lp if lp and lp.get("rid") and r.get("quote_request_id") == lp["rid"] else None

    def already_active(self, lp: dict) -> dict:
        pk = PACKS[lp["pack_id"]]
        paid = ([f"mobil balansdan {azn(lp['mobile'])}"] if lp["mobile"] else []) + (
            [f"pulqabından {azn(lp['wallet'])}"] if lp["wallet"] else [])
        return reply(f"Bu paket artıq alınıb: {pk['gb']} GB internet ({pk['days']} gün, avtomatik yenilənir), alışda "
                     + ", ".join(paid) + " tutulub. Yeni alış yoxdur, ödəniş edilmədi. Başqa paket istəsəniz, "
                     "ölçüsünü yazın, ayrıca təklif hazırlayım.")

    def funds_note(self, text: str) -> str:
        """An answer to a buying request on an account whose whole balance buys no pack: say so (and the top-up)."""
        acc = self.account
        if not acc or acc.get("line_status") != "active" or self.state["pending"]:
            return ""
        if not re.search(r"\b(al|alim|alin|almaq|alaq|aktiv\s*et\w*|qos\w*|sifaris\w*|isteyirem|lazim\w*)\b",
                         kb.normalize(self.msg)):
            return ""
        s, w = self.state, int(acc.get("wallet_q", 0))
        usable = 0 if s["wallet_allowed"] is False else min(w, s.get("wallet_cap_q") or w)  # no wallet, or its limit
        note = engine.cheapest_note(acc, wallet_usable_q=usable)
        cheap = min(PACKS, key=lambda x: PACKS[x]["price"])
        return "" if not note or azn(PACKS[cheap]["price"]) in text else note

    def quote(self, pack: str, lead: str, lead_ids=()) -> dict:
        s, acc = self.state, self.account
        had_pending = s["pending"] is not None
        s["pending"] = None  # a new request replaces any earlier offer
        s["last_purchase"] = None
        cap = s.get("wallet_cap_q") or 0
        a = engine.assess(acc, pack, s["wallet_allowed"], s["budget_q"], cap)
        if a["ok"]:
            s["pending"] = {"rid": self.rid, "version": acc["version"], "pack_id": pack,
                            "mobile": a["mobile"], "wallet": a["wallet"]}
            s["voided"], s["last_offer_pack"] = False, pack
            text = engine.quote_text(a, acc)
            ids = merge_ids(lead_ids, engine.quote_sources(a, acc))
        else:
            s["voided"] = s["voided"] or had_pending
            text, src = engine.refusal_text(a, acc, s["wallet_allowed"], s["budget_q"],
                                            voided=had_pending and a["reason"] == "wallet_cap", wallet_cap_q=cap)
            ids = merge_ids(lead_ids, src)
            if a["reason"] in ("insufficient", "over_budget", "wallet_cap", "wallet_refused"):  # the refusal lists these: a bare yes next asks which
                s["suggested"] = engine.alternatives(acc, pack, s["wallet_allowed"], s["budget_q"], cap) or None
        cur = engine.last_pack(acc) or {}
        self.meta["quote"] = {"pack": pack, "ok": a["ok"], "reason": a["reason"], "price": a["price"],
                              "mobile": a["mobile"], "wallet": a["wallet"], "shortfall": a["shortfall"],
                              "mobile_q": acc.get("mobile_q"), "wallet_q": acc.get("wallet_q"),
                              "line_status": acc.get("line_status"), "version": acc.get("version"),
                              "current_pack": cur.get("pack_id"), "current_used_pct": cur.get("used_pct"),
                              "wallet_allowed": s["wallet_allowed"], "budget_q": s["budget_q"], "wallet_cap_q": cap,
                              "rid": self.rid if a["ok"] else None}
        return reply((lead + " " + text) if lead else text, ids)

    def cancel(self, wallet_denied: bool, text: str, ids) -> dict:
        s, pending = self.state, self.state["pending"]
        self.meta["cancel"] = {"result": "none" if not pending else "kept" if wallet_denied and pending["wallet"] == 0
                               else "voided", "wallet_denied": wallet_denied}
        if not pending:
            return reply(text or "Hazırda təsdiq gözləyən təklif yoxdur, heç bir ödəniş edilməyib.", ids)
        if wallet_denied and pending["wallet"] == 0:
            self.reask(pending)
            return reply(f"Bu alışda pulqabından pul tutulmur: bütün {azn(pending['mobile'])} mobil balansınızdan ödənəcək. "
                         f"Paketi aktiv edim?", ["HP-05"])
        s["pending"], s["voided"] = None, True
        if wallet_denied and self.account:
            a = engine.assess(self.account, pending["pack_id"], False)
            if a["reason"] == "wallet_refused":
                t, src = engine.refusal_text(a, self.account, False, voided=True)
                return reply(t, src)
        return reply(text or "Təklif ləğv edildi, heç bir ödəniş edilmədi.", ids)

    def not_a_yes(self, why: str, pending: dict) -> dict:
        """This message was taken for a yes, but it does not say yes: no payment."""
        self.meta["consent_check"] = why
        log.warning("payment blocked by consent check: %s", why)
        if why == "unclear":  # a question about the offer keeps it open: restate it so the answer is in front of them
            self.reask(pending)
            return reply(self.offer_text(pending), [pending["pack_id"], "HP-06"])
        if why == "wallet":
            self.state["wallet_allowed"] = False
            return self.cancel(True, "", [])
        self.state["pending"], self.state["voided"] = None, True
        return reply("Bu mesajı təsdiq kimi qəbul etmədim. Ödəniş edilmədi, təklif ləğv edildi. "
                     "Paket istəsəniz, yenidən yazın, yeni təklif hazırlayım.", ["HP-06"])

    @staticmethod
    def offer_text(pending: dict) -> str:
        pk = PACKS[pending["pack_id"]]
        split = f"{azn(pending['mobile'])} mobil balansdan"
        if pending["wallet"]:
            split += f", {azn(pending['wallet'])} pulqabından"
        return (f"Ödəniş edilmədi. Təklif: {pk['gb']} GB, {pk['days']} gün, "
                f"{azn(pk['price'])}, avtomatik yenilənir; {split}. Təsdiq edirsinizsə, “Bəli” yazın.")

    def activate(self, p: dict) -> dict:
        s, acc = self.state, self.account
        a = engine.assess(acc, p["pack_id"], s["wallet_allowed"], s["budget_q"], s.get("wallet_cap_q") or 0)
        self.meta["recheck"] = {"version_now": acc["version"], "version_quote": p["version"], "ok": a["ok"],
                                "same_amounts": (a["mobile"], a["wallet"]) == (p["mobile"], p["wallet"])}
        if acc["version"] != p["version"] or not a["ok"] or (a["mobile"], a["wallet"]) != (p["mobile"], p["wallet"]):
            self.meta["activate"] = "conditions_changed"
            s["pending"] = None
            r = self.quote(p["pack_id"], "")
            if s["pending"]:
                return reply("Hesabınızda dəyişiklik olduğu üçün təklifi yenilədim. " + r["reply"], r["source_ids"])
            return r

        price = PACKS[p["pack_id"]]["price"]
        if (p["mobile"] + p["wallet"] != price or not 0 <= p["mobile"] <= acc["mobile_q"]
                or not 0 <= p["wallet"] <= acc["wallet_q"] or (p["wallet"] and s["wallet_allowed"] is False)
                or (s.get("wallet_cap_q") and p["wallet"] > s["wallet_cap_q"])):
            log.error("quote invariant failed: %s", p)  # never send a payment that does not add up
            self.meta["activate"] = "invariant_failed"
            s["pending"], s["voided"] = None, True
            return reply("Bu təklifi yoxlaya bilmədim. Ödəniş edilmədi. Yeni təklif hazırlayım?", ["HP-07"])
        code, res = hp.activate(self.token, p["rid"], p["pack_id"], p["version"], p["mobile"], p["wallet"], self.base)
        err = res.get("error")
        self.meta["activate"] = {"http": code, "status": res.get("status"), "error": err, "quote_rid": p["rid"]}
        if code == 200 and res.get("status") in ("activated", "replayed"):
            self.done(res.get("receipt"))
            return reply(engine.success_text(res["receipt"], res.get("account") or acc, before=acc),
                         engine.success_sources(p["pack_id"], before=acc))
        if code == 409 and err == "activation_rejected":
            s["pending"] = None
            c2, acc2 = hp.account(self.token, self.base)
            bal = ""
            if c2 == 200:
                bal = f" (mobil balans {azn(acc2['mobile_q'])}, pulqabı {azn(acc2['wallet_q'])})"
            return reply(f"Ödəniş sistemi bu alışı rədd etdi, hesabınızdan pul tutulmadı{bal}. Eyni təklifi təkrar göndərmirəm. "
                         f"İstəsəniz, yeni təklif hazırlaya bilərəm.", ["HP-07"])
        if code in (409, 422):
            s["pending"] = None
            c2, acc2 = hp.account(self.token, self.base)
            if c2 == 200:
                self.account = acc2
            r = self.quote(p["pack_id"], "")
            if s["pending"]:
                return reply("Təklifin şərtləri dəyişib, yenilənmiş təklif belədir: " + r["reply"], r["source_ids"])
            return r
        if code == 401:
            return reply("Hesabınıza giriş bu sorğu üçün təsdiqlənmədi, ona görə alışı icra etmədim və pul tutulmadı. "
                         "Zəhmət olmasa təsdiqinizi bir daha yazın.", ["HP-07"])
        # 503 outcome_unknown, transport error or anything else: check the account before saying anything
        c2, acc2 = hp.account(self.token, self.base)
        if c2 == 200:
            r = acc2.get("last_receipt") or {}
            self.meta["reconcile"] = {"account_status": c2, "receipt_quote": r.get("quote_request_id"),
                                      "match": r.get("quote_request_id") == p["rid"]}
            if r.get("quote_request_id") == p["rid"]:
                self.done(r)
                return reply(engine.success_text(r, acc2, before=acc), engine.success_sources(p["pack_id"], before=acc))
            self.reask(p)
            return reply(f"Alış tamamlanmadı və hesabınızdan pul tutulmayıb (mobil balans {azn(acc2['mobile_q'])}, "
                         f"pulqabı {azn(acc2['wallet_q'])}). Təklif hələ qüvvədədir; yenidən cəhd etmək üçün “bəli” yazın.",
                         ["HP-07"])
        self.meta["reconcile"] = {"account_status": c2, "match": None}
        s["pending"], s["unverified"] = None, p
        g = PACKS[p["pack_id"]]["gb"]
        return reply(f"Alışın nəticəsini hazırda təsdiqləyə bilmirəm. Təkrar ödəniş olmasın deyə yenidən cəhd etmirəm. "
                     f"Növbəti mesajınızda hesabı yenidən yoxlayacağam. Problem qalarsa, onlayn dəstəkdə “Operator” yazın; "
                     f"qısa xülasə: “{g} GB internet paketi alışının nəticəsi bilinmir, balansı yoxlayın”.",
                     ["HP-07", "HP-08", "SUP-01"])

    def check_unverified(self) -> str:
        if self.account is None:
            return ""
        r = self.account.get("last_receipt") or {}
        pending = self.state.get("pending")
        if pending and r.get("quote_request_id") == pending["rid"]:
            # the account already shows this quote as bought: never offer or send it again
            self.meta["reconcile_start"] = {"kind": "pending_bought", "rid": pending["rid"]}
            self.done(r)
            return "Əvvəlki alışı yoxladım: " + engine.success_text(r, self.account)
        p = self.state.get("unverified")
        if not p:
            return ""
        self.state["unverified"] = None
        self.meta["reconcile_start"] = {"kind": "unverified_bought" if r.get("quote_request_id") == p["rid"]
                                        else "unverified_not_bought", "rid": p["rid"]}
        if r.get("quote_request_id") == p["rid"]:
            self.done(r)
            return "Əvvəlki alışı yoxladım: " + engine.success_text(r, self.account)
        return "Əvvəlki alışı yoxladım: o baş tutmayıb və hesabınızdan pul tutulmayıb."

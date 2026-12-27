"""Deterministic purchase rules and reply templates.

Everything about money, eligibility and consent is decided here, in code.
Amounts are integer qəpik (100 qəpik = 1 AZN).
"""

# The only packs the account service can activate (HP-02, API.md).
PACKS = {
    "NET-09": {"gb": 2, "days": 7, "price": 400},
    "NET-01": {"gb": 3, "days": 28, "price": 900},
    "NET-02": {"gb": 6, "days": 28, "price": 1200},
}
PACK_ORDER = ("NET-09", "NET-01", "NET-02")


def azn(q: int) -> str:
    q = int(q)
    sign = "-" if q < 0 else ""
    q = abs(q)
    return f"{sign}{q // 100},{q % 100:02d} AZN"


def pack_label(pack_id: str) -> str:
    p = PACKS[pack_id]
    return f"{p['gb']} GB ({p['days']} gün)"


def last_pack(account: dict):
    packs = account.get("packs") or []
    return packs[-1] if packs else None


def assess(account: dict, pack_id: str, wallet_allowed=None, budget_q: int = 0, wallet_cap_q: int = 0) -> dict:
    """Can this pack be bought now, and how would the payment split?
    wallet_cap_q: the most the subscriber lets us take from the wallet (0 = no limit)."""
    p = PACKS[pack_id]
    price = p["price"]
    mobile_q, wallet_q = int(account.get("mobile_q", 0)), int(account.get("wallet_q", 0))
    m = min(mobile_q, price)
    w = price - m
    res = {"pack_id": pack_id, "price": price, "mobile": m, "wallet": w, "ok": False, "reason": None,
           "shortfall": 0, "used_pct": None, "current_pack": None, "smaller": False}
    if account.get("line_status") != "active":
        res["reason"] = "blocked"
        return res
    cur = last_pack(account)
    if cur and cur.get("pack_id") in PACKS and PACKS[cur["pack_id"]]["gb"] > p["gb"]:
        # a smaller pack than the active one: allowed only from 95% use of the active pack (NET-24)
        res.update(smaller=True, used_pct=int(cur.get("used_pct", 0)), current_pack=cur["pack_id"])
        if res["used_pct"] < 95:
            res["reason"] = "usage_below_95"
            return res
    # The subscriber's wallet conditions come before the total: without the wallet only the mobile balance counts,
    # and with a limit at most min(wallet_q, limit) does ("pulqabına toxunma" on 1,75 + 2,24 AZN: 2,25 AZN short, not 0,01).
    if w > 0 and wallet_allowed is False:
        res.update(reason="wallet_refused", shortfall=w)
        return res
    if w > 0 and wallet_cap_q and wallet_cap_q < wallet_q and w > wallet_cap_q:
        res.update(reason="wallet_cap", shortfall=w - wallet_cap_q)
        return res
    if w > wallet_q:
        res.update(reason="insufficient", shortfall=w - wallet_q)
        return res
    if budget_q and price > budget_q:
        res.update(reason="over_budget")
        return res
    res["ok"] = True
    return res


def renewal_note(packs: list, pack_id: str, subject: str = "") -> str:
    """NET-25: buying while a pack is active keeps that pack until its period ends; only the newest one renews.
    Worded without a negation of renewal: the new pack does renew."""
    if not packs:
        return ""
    gbs = [PACKS[x["pack_id"]]["gb"] for x in packs if x.get("pack_id") in PACKS]
    cur = subject or (f"Hazırkı {gbs[-1]} GB paketiniz" if len(packs) == 1 and gbs else "Hazırkı paketləriniz")
    return (f"{cur} öz müddəti bitənədək qalır, avtomatik olaraq isə yalnız yeni alınan "
            f"{PACKS[pack_id]['gb']} GB paket yenilənəcək. ")


def quote_text(a: dict, account: dict) -> str:
    p = PACKS[a["pack_id"]]
    head = (f"{p['gb']} GB əlavə internet paketi {p['days']} gün üçün {azn(p['price'])}-dir və avtomatik yenilənir. "
            f"Əsas tarifiniz dəyişməyəcək. ")
    packs = account.get("packs") or []
    if a.get("smaller"):  # NET-24 met; the NET-25 note then names the active pack without repeating "Hazırkı"
        cur_gb = PACKS[a["current_pack"]]["gb"]
        head += (f"Hazırkı {cur_gb} GB paketinizin {a['used_pct']}%-i istifadə olunub, "
                 f"ona görə daha kiçik paket üçün 95% şərti ödənilir. "
                 + renewal_note(packs, a["pack_id"], f"{cur_gb} GB paket" if len(packs) == 1 else ""))
    else:
        head += renewal_note(packs, a["pack_id"])
    if a["wallet"] and not a["mobile"]:
        split = (f"Mobil balansınızda pul yoxdur, ona görə bütün {azn(a['wallet'])} HackProp Wallet pulqabınızdan "
                 f"(yalnız bu alış üçün) tutulacaq. Paketi aktiv edim?")
    elif a["wallet"]:
        split = (f"Mobil balansınızda {azn(account.get('mobile_q', 0))} var: {azn(a['mobile'])} mobil balansdan, "
                 f"çatışmayan {azn(a['wallet'])} isə HackProp Wallet pulqabınızdan (yalnız bu alış üçün) tutulacaq. "
                 f"Bu bölgü ilə paketi aktiv edim?")
    else:
        split = f"Bütün məbləğ ({azn(a['mobile'])}) mobil balansınızdan tutulacaq, pulqabınıza toxunulmayacaq. Paketi aktiv edim?"
    return head + split


def quote_sources(a: dict, account: dict = None) -> list:
    ids = [a["pack_id"], "GEN-01", "HP-06"]
    if a["wallet"]:
        ids.insert(2, "HP-05")
    if a.get("smaller"):
        ids.insert(1, "NET-24")
    if account and account.get("packs"):
        ids.insert(1, "NET-25")
    return ids


def success_sources(pack_id: str, before: dict = None, after: dict = None) -> list:
    return [pack_id] + (["NET-25"] if _had_pack(before, after) else [])


def _had_pack(before, after) -> bool:
    """Was another pack active before this purchase? From the account read before it, else from the account after it
    (the account service keeps the earlier pack in the list after a purchase)."""
    if before is not None:
        return bool(before.get("packs"))
    return len((after or {}).get("packs") or []) > 1


def success_text(receipt: dict, account: dict, before: dict = None) -> str:
    """account: after the purchase; before: the account read before it, if this turn has one."""
    p = PACKS.get(receipt.get("pack_id"), {"gb": "?", "days": receipt.get("days", "?")})
    paid_m, paid_w = int(receipt.get("paid_mobile_q", 0)), int(receipt.get("paid_wallet_q", 0))
    parts = ([f"mobil balansdan {azn(paid_m)}"] if paid_m else []) + ([f"pulqabından {azn(paid_w)}"] if paid_w else [])
    paid = ", ".join(parts) + " tutuldu." if parts else ""
    paid = paid[:1].upper() + paid[1:]
    note = ""
    if receipt.get("pack_id") in PACKS and _had_pack(before, account):
        prev = (before or {}).get("packs") or ((account.get("packs") or [])[:-1])
        note = " " + renewal_note(prev, receipt["pack_id"]).strip()
    return (f"Hazırdır: {p['gb']} GB internet paketi aktivləşdirildi ({p['days']} gün, avtomatik yenilənir). {paid} "
            f"İndi mobil balansınızda {azn(account.get('mobile_q', 0))}, pulqabınızda {azn(account.get('wallet_q', 0))} qalıb.{note}")


def cheapest_note(account: dict, asked: str = "", wallet_usable_q: int = None) -> str:
    """When the whole balance (mobile + wallet) buys no pack: the cheapest pack's price and the top-up it needs.
    wallet_usable_q: the wallet money the subscriber lets us use (0 when refused), default all of it."""
    cheap = min(PACK_ORDER, key=lambda x: PACKS[x]["price"])
    wallet = int(account.get("wallet_q", 0)) if wallet_usable_q is None else wallet_usable_q
    total = int(account.get("mobile_q", 0)) + wallet
    gap = PACKS[cheap]["price"] - total
    if gap <= 0:
        return ""
    if asked == cheap:
        return f" Bu, ən ucuz paketdir: almaq üçün balansınızı ən azı {azn(gap)} artırmaq lazımdır."
    return (f" Ən ucuz paket olan həftəlik {PACKS[cheap]['gb']} GB isə {azn(PACKS[cheap]['price'])}-dir, onun üçün də "
            f"{azn(gap)} çatmır: paket almaq üçün balansınızı ən azı {azn(gap)} artırmaq lazımdır.")


def alternatives(account: dict, exclude: str, wallet_allowed=None, budget_q: int = 0, wallet_cap_q: int = 0) -> list:
    return [pid for pid in PACK_ORDER if pid != exclude and assess(account, pid, wallet_allowed, budget_q, wallet_cap_q)["ok"]]


def refusal_text(a: dict, account: dict, wallet_allowed=None, budget_q: int = 0, voided: bool = False, wallet_cap_q: int = 0):
    """Why a pack cannot be bought. Returns (text, source_ids)."""
    p = PACKS[a["pack_id"]]
    m, w = int(account.get("mobile_q", 0)), int(account.get("wallet_q", 0))
    nothing = "heç bir ödəniş edilmədi."
    if a["reason"] == "blocked":
        return ("Xəttiniz hazırda birtərəfli bağlıdır, paket ala bilməzsiniz: balansda pul olsa belə alış mümkün deyil, heç bir ödəniş edilmədi. "
                "Xətti açmaq üçün balansınıza ən azı 1 AZN yükləyin, sonra statusu yoxlayın. "
                "Problem qalarsa, onlayn dəstəkdə “Operator” yazın və ya *1111 nömrəsinə zəng edin; qısa xülasə: "
                f"“Fakturasız xəttim birtərəfli bağlıdır, mobil balansda {azn(m)} var, internet paketi ala bilmirəm.”",
                ["LINE-03", "LINE-04", "SUP-01"])
    if a["reason"] == "usage_below_95":
        cur = PACKS[a["current_pack"]]
        return (f"Daha kiçik paket ({p['gb']} GB) üçün cari paketin ən azı 95%-i istifadə edilməlidir. Hazırkı {cur['gb']} GB "
                f"paketinizin indi {a['used_pct']}%-i istifadə olunub. Alış mümkün deyil, {nothing} "
                f"Daha böyük paket üçün bu hədd tətbiq edilmir.", ["NET-24"])
    alts = alternatives(account, a["pack_id"], wallet_allowed, budget_q, wallet_cap_q)
    alt = ""
    if alts:
        alt = (" Yalnız mobil balansla " if a["reason"] == "wallet_refused" else " Mövcud vəsaitlə ") + ", ".join(f"{PACKS[x]['gb']} GB ({PACKS[x]['days']} gün, {azn(PACKS[x]['price'])})" for x in alts) + " paketini ala bilərsiniz."
    if a["reason"] == "insufficient":
        return (f"{p['gb']} GB paket {p['days']} gün üçün {azn(p['price'])}-dir. Mobil balansınızda {azn(m)}, pulqabınızda {azn(w)} var, "
                f"cəmi {azn(m + w)}. {azn(a['shortfall'])} çatmır, ona görə alış mümkün deyil və {nothing}{alt}{cheapest_note(account, a['pack_id'])}",
                [a["pack_id"], "HP-05"])
    if a["reason"] == "wallet_refused":
        lead = "Pulqabınıza toxunmuram. " if voided else "Pulqabından istifadə etməməyimi istəmişdiniz. "
        tail = "Ona görə əvvəlki təklif ləğv edildi və " + nothing if voided else "Ona görə bu paketi indi ala bilmərik, " + nothing
        return (f"{lead}{p['gb']} GB paket {azn(p['price'])}-dir, mobil balansınızda isə {azn(m)} var: {azn(a['shortfall'])} çatmır. {tail}{alt}"
                f"{cheapest_note(account, a['pack_id'], wallet_usable_q=0)}", [a["pack_id"], "HP-05"])
    if a["reason"] == "wallet_cap":
        fits = []
        for x in alts:
            ax = assess(account, x, wallet_allowed, budget_q, wallet_cap_q)
            how = f"{azn(ax['wallet'])} pulqabından" if ax["wallet"] else "tam mobil balansdan"
            fits.append(f"{PACKS[x]['gb']} GB ({PACKS[x]['days']} gün, {azn(PACKS[x]['price'])}, {how})")
        alt = " Bu şərtlə " + " və ya ".join(fits) + " paketini ala bilərsiniz." if fits else ""
        tail = "Ona görə əvvəlki təklif ləğv edildi və " + nothing if voided else "Ona görə bu paketi indi ala bilmərik, " + nothing
        return (f"Pulqabından ən çoxu {azn(wallet_cap_q)} tuta bilərəm, bu paket üçün isə pulqabından {azn(a['wallet'])} lazımdır: "
                f"{p['gb']} GB paket {p['days']} gün üçün {azn(p['price'])}-dir, mobil balansınızda {azn(m)} var, "
                f"{azn(a['shortfall'])} çatmır. {tail}{alt}", [a["pack_id"], "HP-05"])
    if a["reason"] == "over_budget":
        return (f"{p['gb']} GB paket {p['days']} gün üçün {azn(p['price'])}-dir və göstərdiyiniz {azn(budget_q)} büdcədən bahadır.{alt}",
                [a["pack_id"]])
    return ("Bu paketi hazırda almaq mümkün deyil, " + nothing, [a["pack_id"]])

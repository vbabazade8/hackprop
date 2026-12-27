"""Deterministic answers for frequent intents that depend on the account or need several sections at once.

intent() and need() return an answer or None; they never quote, confirm or buy (explicit "al"/"bəli" stay with
app/decide.py). Texts come from the account and the KB sections they cite. Other questions go to app/rag.py.
"""
import re

from . import kb
from .engine import PACK_ORDER, PACKS, assess, azn

SUPPORT = "onlayn dəstəkdə “Operator” yazın və ya *1111 nömrəsinə zəng edin"

_SIZE = re.compile(r"\b(\d+)\s*(?:-\s*(\d+)\s*)?(gb|qb)\b")  # "3 GB", "2-3 GB"
_TARIFF = re.compile(r"\b(digimax|premium)|\btarif\w* (kecmek|kecid\w*|deyismek|deyisdir\w*)")
# a spending limit, not any amount: "ən çoxu 4 manat", "10 manata qədər", "8 manatdan baha olmasın", "büdcəm 5 manatdır"
_BUDGET = re.compile(r"(?:\b(?:en coxu?|maksimum|budcem\w*|budce\w*)\D{0,12}(\d+(?:[.,]\d+)?)\s*(?:manat|azn))|"
                     r"(?:(?<!\d)(\d+(?:[.,]\d+)?)\s*(?:manat|azn)\w*\s+(?:qeder|baha|cox|artiq|yuxari|ver|sat))")  # (?<!\d): linear on long digit runs
_WEEK = re.compile(r"\b(heftelik|bir hefte\w*|hefte(de|ye|lik)?|7 gun\w*)\b")
_MONTH = re.compile(r"\b(28 gun\w*|ayda|ayliq|aylig\w*|bir ay\w*|ay erzinde|4 hefte\w*)\b")
_OTHER_PERIOD = re.compile(r"\b(gunluk|saatliq|gece\w*|\d+ gun(luk)?|bir gunluk)\b")
_CHOICE = re.compile(r"\b(hansini|hansi paket\w*|hansisi|en ucuz\w*|en serfeli|en yaxsi\w*|meslehet\w*|tovsiye\w*|"
                     r"ne alim|neyi alim|ne secim|nece\w*|ne qeder\w*|qiymet\w*)\b|\?")
_NEED = re.compile(r"\b(lazim\w*|bes(dir|edir|eder)|kifayet\w*|isteyirem|ehtiyac\w*|en coxu|en cox|budce\w*|qeder)\b")
OFFTOPIC = re.compile(r"\b(seir\w*|poem\w*|mahni\w*|zarafat\w*|letife\w*|hekaye\w*|nagil\w*|kod\w* yaz\w*|python|"
                       r"javascript|resept\w*|futbol\w*|siyaset\w*|hava proqnoz\w*|ev tapsiriq\w*|insa yaz\w*)")
_ROAM = re.compile(r"\b(xaric\w*|rominq\w*|roaming|seyahet\w*|sefer\w*)")
_COUNTRY = re.compile(
    r"\b(turkiy|gurcust|rusiy|iran|almaniy|fransa|italiy|ispaniy|ingilt|britaniy|amerika|dubay|birlesmis ereb|misir|"
    r"ukrayn|qazaxst|ozbekist|yaponiy|koreya|hindist|avropa|polsa|cexiy|macarist|avstriy|isvecre|niderland|hollandiy|"
    r"belcika|yunanist|kipr|qetar|seudiyy|israil|kanada|tailand|maldiv|serbiy|bolqarist|rumuniy|latviy|litva|eston|"
    r"finlandiy|isvec|norvec|danimarka|portuqaliy|irlandiy|belarus|moldov|qirgiz|tacikist|turkmenist|monteneq|xorvatiy|"
    r"malayziy|indoneziy|vyetnam|avstraliy|braziliy|meksika|tunis|merakes)\w*")
_PRICE = re.compile(r"\b(neceye\w*|necedir|qiymet\w*|ne qeder\w*|tarif\w*|pullu\w*|haqq\w*|\d+ mb|bir mb)\b")
_CONNECT = re.compile(r"qosula bilmir\w*|qosulmur|sebeke\w*|islemir|tutmur|isleyir mi|internet yoxdur|zeng ede bilmir\w*")
_ROAM_ON = re.compile(r"\b(aktiv\w*|qos\w*|ac\w*|yandir\w*)\b")
_TOPUP = re.compile(r"\b(yukle(dim|misem|mistim|yende)|odedim|odemisem|artirdim|artirmisam|odenis etdim)")
_NOT_SHOWN = re.compile(r"\b(gorunmur|gorsenmir|gelmedi|gelmeyib|dusmedi|dusmeyib|eks olunmur|artmadi|artmayib|yoxdur)")
_NOT_RENEWED = re.compile(r"\byenilenme(di|yib|yibdir)\b|\byenilenmir\b")
_STOP_RENEWAL = re.compile(r"yenilenme\w* (dayandir|sondur|legv|istemirem)|yenilenmesin|qalan\w* (internet|trafik)\w* itir")
_CANCEL_NOW = re.compile(r"\b(derhal|indi|tamamile)\b[^.?!]*\blegv\b|\bpaket\w* legv")
_BLOCKED_TOPIC = re.compile(r"\b(al\w*|paket\w*|internet\w*|zeng\w*|sms\w*|isle\w*|bilmir\w*|niye|neden|bagli\w*|"
                            r"problem\w*|qosul\w*|aktiv\w*|yenilen\w*|status\w*|xett\w*)\b")


# Messages about the conversation itself: no knowledge base section can answer them.
_HELLO = re.compile(r"\W*(?:(?:salam\w*|hello|hi|hey|privet|привет|здравствуйте|sabahiniz xeyir|axsaminiz xeyir|necesen|"
                    r"necesiniz)(?:\W+|$))+")
_THANKS = re.compile(r"\W*(cox )?(sag ?ol\w*|tesekkur\w*( edirem)?|minnetdaram|thanks|spasibo|спасибо)\W*")
_ABOUT = re.compile(r"\b(sen kimsen|siz kimsiniz|ne ede bil[ie]rs\w+|ne bacarirsan|nece komek ede|mene komek (et|ed)\w*|komek lazimdi\w*)\b")
_INFO = re.compile(r"\b(melumat\w*|informasiya\w*|malumat\w*|sual\w*)\b")
_TOPIC = re.compile(r"\b(paket|internet|tarif|balans|pulqab|xett|xet|rominq|roaming|xaric|nomre|kart|sms|zeng|operator|yenilen|"
                    r"digimax|premium|limitsiz|tehsil|\d)")
MENU = ("internet paketləri, tariflər, balans, bağlı xətt və ya rominq? Məsələn, “3 GB paket neçəyədir?” və ya “Balansı pulsuz "
        "necə yoxlayım?” yaza bilərsiniz.")


def smalltalk(n: str):
    """A greeting, thanks, "what can you do" or "I only want information" (normalized text): what to ask about, or None."""
    if len(n) > 200:
        return None
    if _HELLO.fullmatch(n):
        return _ans("Salam! Nə ilə kömək edim: " + MENU, [])
    if _THANKS.fullmatch(n):
        return _ans("Buyurun! Başqa sualınız olsa, yazın.", [])
    if _TOPIC.search(n):
        return None
    if _INFO.search(n):
        return _ans("Əlbəttə, sadəcə məlumat verirəm: heç nə qoşulmur, pul tutulmur. Nə barədə bilmək istəyirsiniz: " + MENU, [])
    if _ABOUT.search(n):
        return _ans("Suallarınıza cavab verirəm və istəsəniz, internet paketi alıram. Nə barədə yazaq: " + MENU, [])
    return None


# "Tariflər haqqında məlumat ver", "Hansı paketlər var?", "rominq": a topic and nothing else, answered with an overview.
FILLER = re.compile(r"(haqqinda|haqda|haqqda|barede|melumat\w*|informasiya\w*|ver\w*|almaq|al[iy]m|isteyir\w*|istiyir\w*|ist[ei]rdim|"
                     r"sadece|mene|men|bir|az|var\w*|hansi\w*|ne|nece|kimi|movcud\w*|butun|sizde|siz\w*|de|da|olar|"
                     r"zehmet|olmasa|salam|deyin|de[yi]\w*|goster\w*|internet\w*|elave|azercell\w*|qiymet\w*|nedir|necedir|"
                     r"bilmek|oyrenmek|danis\w*|ucun)")
_ABOUT_TOPIC = {"paket": re.compile(r"paket\w*"), "tarif": re.compile(r"tarif\w*"), "rominq": re.compile(r"rominq\w*|roaming\w*"),
                "xett": re.compile(r"(bagli|xett?\w*)")}


def overview(n: str):
    """What there is on a topic, when a message names the topic and nothing more specific (normalized text)."""
    words = re.findall(r"\w+", n)
    if len(words) > 12:
        return None
    rest = [w for w in words if not FILLER.fullmatch(w)]
    topic = next((k for k, rx in _ABOUT_TOPIC.items() if rest and all(rx.fullmatch(w) for w in rest)), None)
    if topic == "paket":
        return _ans("Əlavə internet paketləri: həftəlik 2 GB 4 AZN; 28 günlük 3 GB 9 AZN, 6 GB 12 AZN, 12 GB 19 AZN, 30 GB 29 AZN, "
                    "56 GB 39 AZN; günlük 350 MB 0,99 AZN və 1,5 GB 1,99 AZN. Bunlar avtomatik yenilənir. Burada 2, 3 və 6 GB "
                    "paketlərini almaq olar. Hansı barədə ətraflı yazım?",
                    ["NET-09", "NET-01", "NET-02", "NET-03", "NET-04", "NET-05", "NET-12", "NET-13", "HP-02"]) | {"overview": True}
    if topic == "tarif":
        return _ans("DigiMax tarifləri: Günlük 1 AZN (300 MB), Həftəlik 7 günə 4 AZN (1 GB), 3 GB 14 günə 8 AZN; 28 günlük 5 GB 12 AZN, "
                    "10 GB 18 AZN, 25 GB 30 AZN. Premium+ 28 günə: 60 GB 60 AZN, 100 GB 90 AZN. Hamısına dəqiqə və SMS də daxildir. "
                    "Hansı barədə ətraflı yazım?", ["DM-01", "DM-02", "DM-03", "DM-04", "DM-05", "DM-06", "PP-01", "PP-02"]) | {"overview": True}
    if topic == "rominq":
        return _ans(_text("ROAM-01"), ["ROAM-01"])
    if topic == "xett" and len(rest) > 1:
        return _ans(_text("LINE-03") + " " + _text("LINE-04"), ["LINE-03", "LINE-04"])
    return None


def _text(sid: str) -> str:
    return kb.rows().get(sid, {}).get("text", "")


def _pack_kind(account: dict) -> str:
    packs = (account or {}).get("packs") or []
    pid = packs[-1].get("pack_id") if packs else None
    return {"NET-09": "weekly", "NET-01": "month", "NET-02": "month"}.get(pid, "none")


def intent(message: str, account: dict):
    """A deterministic answer for a frequent service intent: {"reply", "source_ids", "pack_id", "budget_azn"} or None.
    Checked before the yes/buy keywords: "Rominqi aktiv et" is a roaming question, not a yes."""
    n = kb.normalize(message)
    acc = account or {}
    talk = smalltalk(n) or overview(n)
    if talk:
        return talk
    if OFFTOPIC.search(n) and not re.search(r"\b(paket|internet|balans|tarif|gb)", n):
        return _ans("Mən mobil rabitə, internet paketləri, tariflər və balansla bağlı suallara kömək edirəm. "
                    "Bu mövzularda nə ilə kömək edim?", [])
    if acc and acc.get("line_status") != "active" and _BLOCKED_TOPIC.search(n) and not re.search(r"\bnece gun", n):
        return blocked(acc)
    if _ROAM.search(n) or _COUNTRY.search(n):
        r = roaming(n, acc)
        if r:
            return r
    if _TOPUP.search(n) and _NOT_SHOWN.search(n):
        return _ans("Onlayn və ya köşk vasitəsilə edilən ödəniş 30 dəqiqə ərzində balansda əks olunur; 1 AZN-dən az yükləmə "
                    "xətti açmır. Balansı Azercell tətbiqinin “Əsas balans” bölməsində pulsuz yoxlaya bilərsiniz"
                    + (f" (hazırda mobil balansınızda {azn(acc['mobile_q'])} görünür)" if acc else "")
                    + f". 30 dəqiqədən sonra da görünmürsə, {SUPPORT}; qısa xülasə: “Balansımı artırdım, amma məbləğ "
                    "30 dəqiqədən çoxdur ki, balansda görünmür.”", ["PAY-03", "BAL-01", "SUP-01"])
    if re.search(r"pulqab", n) and re.search(r"(novbeti|gelecek|sonraki)\w*\W+yenilen", n):  # HP-05: consent is per purchase
        return _ans("Xeyr. Pulqabından yalnız razılıq verdiyiniz bu alışın çatışmayan hissəsi tutulur. Razılıq növbəti "
                    "yenilənmələrə aid deyil.", ["HP-05"])
    if re.search(r"\bhansi\w*\b[^.!?]*\byenilen", n) and len(re.findall(r"\bpaket", n)) > 1:  # two packs, which one renews
        return _ans(_text("NET-25"), ["NET-25"])
    if _NOT_RENEWED.search(n):
        return not_renewed(acc)
    if _STOP_RENEWAL.search(n) or _CANCEL_NOW.search(n):
        return renewal(n, acc)
    return None


def budget(n: str):
    """The spending limit a normalized message states, in AZN, or None. A wallet limit is not a budget."""
    m = _BUDGET.search(wallet_cap_split(n)[1])
    return float((m.group(1) or m.group(2)).replace(",", ".")) if m else None


# A limit on the wallet part: a clause that names the wallet, an amount in manat and a limit or a "take" verb
# ("pulqabından ən çoxu 2 manat", "Bəli, amma pulqabından 2 manatdan çox yox", "из кошелька не больше 2 манат").
# Not "pulqabımda 5 manat var" (no limit word) and not a budget in another clause ("..., amma 10 manatdan baha olmasın").
_CLAUSE = re.compile(r"[.,!?;\n](?!\d)")
_WALLET_WORD = re.compile(r"pulqab\w*|wallet\w*|кошел\w*")
_AMOUNT = re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(?:manat|azn|ман)")  # (?<!\d): linear on long digit runs
_CAP = re.compile(r"\ben coxu?\b|\bmaksimum\w*|\bmaks\b|\bmax\w*|\bqeder\b|\b(?:manat|azn)[\w-]*\s+(?:cox|artiq|yuxari)\b|"
                  r"\byalniz\b|\bancaq\b|\bcemi\b|\bне (?:больше|более|свыше)\b|\bмаксимум\b|\bдо\b|\bтолько\b|"
                  r"gotur\w*|\btut\w*|\bcix\w*|\bode\w*|istifade|xercle\w*|сним\w*|спис\w*|возьм\w*|\bбер[иеё]\w*|плат\w*|"
                  r"исполь\w*|трат\w*")


def wallet_cap_split(n: str):
    """(the wallet limit a normalized message states in AZN, or None; the message without those clauses).
    Several limits: the lowest (the safe one)."""
    caps, rest = [], []
    for clause in _CLAUSE.split(n):
        amounts = [float(a.replace(",", ".")) for a in _AMOUNT.findall(clause)]
        if amounts and _WALLET_WORD.search(clause) and _CAP.search(clause):
            caps.append(min(amounts))
        else:
            rest.append(clause)
    return (min(caps) if caps else None), " , ".join(rest)


def mentions_wallet(message: str) -> bool:
    return bool(_WALLET_WORD.search(kb.normalize(message)))


def wallet_cap(message: str):
    """The wallet limit a message states, in qəpik, or None."""
    cap = wallet_cap_split(kb.normalize(message))[0]
    return None if cap is None else int(round(cap * 100))


def _ans(text, ids, pack="none", budget=None):
    d = {"reply": text, "source_ids": list(ids), "pack_id": pack}
    if budget is not None:  # an earlier budget stays unless this message names one
        d["budget_azn"] = budget
    return d


def blocked(acc: dict):
    return _ans("Xəttiniz birtərəfli bağlıdır: balansda pul olsa belə zəng etmək, SMS göndərmək, internetdən istifadə etmək, "
                "internet paketi və ya tarif almaq olmur, gələn zəng və SMS-lər isə qəbul edilir. Paket ala bilməzsiniz, ödəniş edilmədi. "
                "Xətti açmaq üçün balansınıza ən azı 1 AZN yükləyin, sonra statusu və balansı yoxlayın. Problem qalarsa, "
                f"{SUPPORT}; qısa xülasə: “Fakturasız xəttim birtərəfli bağlıdır, mobil balansda {azn(acc.get('mobile_q', 0))} "
                "var, zəng edə və paket ala bilmirəm.”", ["LINE-03", "LINE-04", "SUP-01"])


def roaming(n: str, acc: dict):
    on = acc.get("roaming_active") if acc else None
    status = "" if on is None else ("Hesabınızda rominq xidməti aktivdir. " if on else
                                    "Hesabınızda rominq xidməti hazırda aktiv deyil. ")
    if "sms" in n and re.search(r"gelmir|daxil olmur|almir|gelmeyib", n):
        return _ans(status + "Xaricdə SMS qəbul etmək üçün xətt ikitərəfli açıq və rominq aktiv olmalıdır. Daxil olan mesajlara "
                    "qadağa qoyulmadığını və telefonun SMS yaddaşında boş yer olduğunu yoxlayın. Problem qalarsa, "
                    f"{SUPPORT}; qısa xülasə: “Xaricdəyəm, SMS-lər gəlmir, rominq "
                    f"{'aktivdir' if on else 'aktiv deyil'}.”", ["ROAM-04", "SUP-01"])
    if _CONNECT.search(n):
        steps = ("Onu Azercell tətbiqində aktivləşdirin. Sonra telefon avtomatik qoşulmursa, " if on is False else
                 "Telefon avtomatik qoşulmursa, ")
        return _ans(status + steps + "şəbəkə seçimini əl rejiminə keçirin və Azercell ilə razılaşması olan yerli operatoru "
                    "seçin. Kömək etməsə, SIM kartı başqa telefonda yoxlayın. Problem qalarsa, "
                    f"{SUPPORT}; qısa xülasə: “Xaricdəyəm, şəbəkəyə qoşula bilmirəm, rominq "
                    f"{'aktivdir' if on else 'aktiv deyil'}.”",
                    ["ROAM-02", "ROAM-01", "SUP-01"] if on is False else ["ROAM-02", "ROAM-03", "SUP-01"])
    if _PRICE.search(n) or "?" in n and re.search(r"\bmb\b|deqiqe|zeng", n):
        return _ans("Ölkələr üzrə rominq qiymətləri (1 MB internet, zəng, SMS) bilik bazamda yoxdur, ona görə qiyməti deyə "
                    "bilmirəm. Fakturalı və fakturasız xətlərin rominq tarifləri fərqlidir: dəqiq qiymət üçün Azercell-in "
                    f"rominq səhifəsində xətt növünüzü seçin və ya {SUPPORT}.", ["ROAM-06", "SUP-01"])
    if _ROAM.search(n) and _ROAM_ON.search(n):
        return _ans(status + "Rominqi bu söhbətdə aktivləşdirə bilmirəm; onu Azercell tətbiqində özünüz aktivləşdirə və ya "
                    "deaktiv edə bilərsiniz. Səfərdən əvvəl təyinat ölkəsindəki tərəfdaş operatorları və tarifləri yoxlayın.",
                    ["ROAM-01", "HP-01"])
    return None


def not_renewed(acc: dict):
    bal = f" Hazırda mobil balansınızda {azn(acc['mobile_q'])} var." if acc else ""
    return _ans("Paket yalnız yenilənmə vaxtı balansda kifayət qədər vəsait olduqda yenilənir; vəsait çatmasa, sistem 90 gün "
                f"sonra yenidən cəhd edir.{bal} Balansı Azercell tətbiqinin “Əsas balans” bölməsində pulsuz yoxlaya bilərsiniz. "
                f"Problem qalarsa, {SUPPORT}; qısa xülasə: “İnternet paketim yenilənmədi, internet işləmir, mobil balansda "
                f"{azn(acc.get('mobile_q', 0)) if acc else '?'} var.”", ["NET-26", "BAL-01", "SUP-01"])


def renewal(n: str, acc: dict):
    """Stop renewal (the rest stays until the period ends) or cancel now (the rest is deleted), for the active pack type."""
    kind = _pack_kind(acc)
    stop, now = {"weekly": ("NET-10", "NET-11"), "month": ("NET-07", "NET-29")}.get(kind, ("GEN-02", "NET-29"))
    lead = "Bunu bu söhbətdə edə bilmirəm, özünüz edə bilərsiniz. "
    if _CANCEL_NOW.search(n) and not _STOP_RENEWAL.search(n):
        return _ans(lead + _text(now) + " Qalan trafiki saxlamaq istəyirsinizsə, yalnız yenilənməni dayandırın: " + _text(stop),
                    [now, stop, "HP-01"])
    return _ans(lead + _text(stop) + " Dərhal ləğv etsəniz, qalıq trafik silinir: " + _text(now), [stop, now, "HP-01"])


def need(message: str, account: dict):
    """A need, budget or price question about internet: the cheapest purchasable pack that fits, as an answer
    (pack_id set, so a later yes gets an exact offer first)."""
    n = kb.normalize(message)
    if _TARIFF.search(n) or _OTHER_PERIOD.search(n.replace("28 gun", "").replace("7 gun", "")):
        return None
    sizes = []
    for a, b, _ in _SIZE.findall(n):
        sizes.append(max(int(a), int(b or 0)))
    limit = budget(n)
    period = 7 if _WEEK.search(n) else 28 if _MONTH.search(n) else None
    about = sizes or limit or re.search(r"\b(internet|paket\w*)", n)
    if not about or not (_CHOICE.search(n) or _NEED.search(n) or "?" in message or limit is not None):
        return None
    if sizes and min(sizes) > max(p["gb"] for p in PACKS.values()):
        return None  # a size only other KB packs have ("12 GB"): the KB snippet answers better
    if not sizes and limit is None and period is None:
        # "İnternet lazımdır": ask for the missing needs; any other question about packs goes to the KB
        if re.search(r"\b(lazim\w*|isteyirem|ehtiyac\w*)\b", n) and not re.search(r"\b(nece|ne qeder|niye|harada)\b", n):
            return _ans("Sizə neçə GB internet, neçə günlük müddətə və hansı büdcə ilə lazımdır?", [])
        return None
    need_gb = max(sizes) if sizes else 0
    fit = [pid for pid in PACK_ORDER if PACKS[pid]["gb"] >= need_gb and (period is None or PACKS[pid]["days"] == period)
           and (limit is None or PACKS[pid]["price"] <= round(limit * 100))]
    if not fit:
        listing = ", ".join(f"{PACKS[p]['days']} günlük {PACKS[p]['gb']} GB {azn(PACKS[p]['price'])}" for p in PACK_ORDER)
        return _ans(f"Bu şərtlərə tam uyğun paket yoxdur. Burada alına bilən paketlər: {listing}; hamısı avtomatik yenilənir.",
                    list(PACK_ORDER) + ["HP-02"], budget=limit)
    pid = min(fit, key=lambda x: PACKS[x]["price"])
    p = PACKS[pid]
    exact = len(sizes) == 1 and sizes[0] == p["gb"] and limit is None
    text = (f"{p['gb']} GB internet {p['days']} gün üçün {azn(p['price'])}-dir və avtomatik yenilənir." if exact else
            f"Şərtlərinizə uyğun ən ucuz paket {p['days']} günlük {p['gb']} GB-dır: {azn(p['price'])}, avtomatik yenilənir.")
    ids = [pid]
    if account and re.search(r"pulqab|balans\w*dan", n):  # "pulqabından nə qədər tutulacaq?": the split for this account
        m = min(int(account.get("mobile_q", 0)), p["price"])
        w = p["price"] - m
        text += (f" Alsanız, {azn(m)} mobil balansdan" + (f", çatışmayan {azn(w)} isə razılığınızla pulqabından" if w else "")
                 + " tutulacaq.")
        if w:
            ids.append("HP-05")
    if re.search(r"\b(en ucuz\w*|en serfeli|hansini|hansi\w*|meslehet\w*|tovsiye\w*)\b", n) and p["days"] == 28 and need_gb <= 3:
        # the cheapest question: the tariff that looks cheaper (DM-03), with its real period
        text += f" Müqayisə üçün: {_text('DM-03').split('. ')[0].rstrip('.')}, amma bu, əlavə paket deyil, tarif dəyişikliyidir."
        ids.append("DM-03")
    a = assess(account, pid) if account else None
    if a and a["reason"] == "insufficient":  # never offer to prepare a purchase the balances cannot pay
        return _ans(text + f" Hazırda balanslarınızda bu paket üçün {azn(a['shortfall'])} çatmır.", ids, pid, limit)
    return _ans(text + " İstəsəniz, ödəniş bölgüsü ilə dəqiq təklif hazırlayım.", ids, pid, limit)


def unsellable(n: str) -> bool:
    """A request names something this service cannot activate: a tariff, a pack size we do not sell, a daily,
    hourly or night pack. Problem reports ("aktivləşmir") are not requests."""
    if re.search(r"\w+m[ii]r\b|olmur|alinmir|bilmir", n):
        return False
    sold = {p["gb"] for p in PACKS.values()}
    sizes = [max(int(a), int(b or 0)) for a, b, _ in _SIZE.findall(re.sub(r"\b(digimax|premium)\s*\+?\s*\d+\s*gb", " ", n))]
    if any(x in sold for x in sizes):  # "DigiMax 3 GB tarifim var, 6 GB paket al": the 6 GB pack is a request
        return False
    return bool(_TARIFF.search(n) or sizes
                or (re.search(r"\b(paket\w*|internet\w*)", n) and re.search(r"\b(gunluk|saatliq|gece\w*)\b", n)))

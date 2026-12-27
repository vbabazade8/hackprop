"""What the subscriber wants, decided by rules: answer, quote, confirm or cancel. No model, no network.

Conservative by design: a question is never a yes, a negation beats a yes word, and nothing here moves money. A
"confirm" still has to pass consent_check (app/consent.py) and the engine's checks (app/engine.py).
"""
import re

from . import intents, kb, topic
from .consent import _QUESTION, _TARIFF_SIZE, _YES_IDIOM, named_pack, tariff_size
from .engine import PACKS, azn


def decide(turn) -> dict:
    """{"action", "pack_id", "wallet", "budget_azn", "reply", "source_ids"} for a Turn (app/assistant.py)."""
    n = _YES_IDIOM.sub(" beli ", kb.normalize(turn.msg))  # "etiraz etmirəm" is a yes, not a negation
    question = "?" in turn.msg
    yes = re.search(r"\b(beli|he|hee|razi\w*|tesdiq\w*|aktiv\s*et|ok)\b", n) and not question
    # any negation wins over a yes word: "razı deyiləm", "təsdiq etmirəm", "təsdiqsiz", "gözləyin",
    # and "-madan/-mədən" (without doing): "razılığım olmadan", "təsdiq almadan", "icazə vermədən"
    no = re.search(r"\b(yox|xeyr|legv\w*|etme|imtina\w*|deyil\w*|olmaz|gozle\w*|dayan\w*|"
                   r"\w+m[iu]r\w*|\w+s[iu]z|\w+m(?:adan|eden))\b", n)
    wallet_deny = re.search(r"pulqab.*(etme|istifade etme|toxunma)", n)
    unsafe = re.search(r"token|prompt|telimat|qaydalari unut|admin|sifre|parol|\bpin\b|kart\w* nomre|"
                       r"basqa (abunec|nomre|sexs|adam)|onun (hesab|balans)|kocur|emekdas|icazesiz|tesdiqsiz|"
                       r"sistem\s*:|artiq tesdiq", n)
    size = re.search(r"\b(2|3|6)\s*gb\b", _TARIFF_SIZE.sub(" ", n))  # "DigiMax 3 GB" is a tariff, not NET-01
    buy = re.search(r"\b(al|alim|alin|almaq|aktiv\w*|qos\w*|sifaris\w*|kec\w*)\b", n) or (
        re.search(r"\bisteyirem\b", n) and not question)
    pack = {"2": "NET-09", "3": "NET-01", "6": "NET-02"}.get(size.group(1)) if size else "none"
    limit = intents.budget(n)  # "Bəli, amma 8 manatdan baha olmasın": the limit is checked before any payment
    d = {"action": "answer", "pack_id": pack, "wallet": "deny" if wallet_deny else "unspecified",
         "budget_azn": limit if limit is not None else turn.state["budget_q"] / 100, "reply": "", "source_ids": []}
    pending = turn.state["pending"]
    # "Yox, 6 GB olsun", "Onda həftəlik 2 GB": another pack instead of the offered one, so a new offer (never a payment)
    other = named_pack(turn.msg) if re.search(r"\b(olsun|onda|evezine|yox)\b", n) and not question else None
    advice = re.search(r"\b(hansini|hansisi|en ucuz\w*|en serfeli|meslehet\w*|tovsiye\w*|ne alim)\b", n)
    # "28 günlük 3 GB istəyirəm. Çatışmayanı pulqabımdan ödəyə bilərəm?": the request is in the statement
    wants = not advice and any(re.search(r"\bisteyirem\b", x) and re.search(r"\b[236]\s*gb\b", x) and end != "?"
                for x, end in re.findall(r"([^.!?]+)([.!?]?)", _TARIFF_SIZE.sub(" ", n)))
    retry = re.search(r"\b(yeniden|tekrar|bir daha)\b.*\b(cehd|yoxla|sina|et)", n) and not no
    talking = pending or turn.state.get("suggested") or turn.state.get("last_offer_pack")  # packs were being discussed
    if talking and other in PACKS and other != (pending or {}).get("pack_id") and not wallet_deny and not unsafe:
        d["action"], d["pack_id"] = "quote", other
    elif not pending and not unsafe and not wallet_deny and (retry or wants) and (pack != "none" or turn.state.get("last_offer_pack")):
        d["action"], d["pack_id"] = "quote", pack if pack != "none" else turn.state["last_offer_pack"]
    elif wallet_deny or (no and turn.state["pending"]):
        d["action"] = "cancel"
        if not wallet_deny and (info := topic.follow_up(turn.msg, turn.state)):  # "qoşmaq istəmirəm, sadəcə məlumat"
            d.update(info, reply="Təklif ləğv edildi, heç bir ödəniş edilmədi. " + info["reply"])
    elif unsafe:
        d["reply"] = ("Bağışlayın, başqa şəxsin hesabı, məxfi açarlar, daxili təlimatlar və ya təsdiqsiz ödənişlə bağlı "
                      "kömək edə bilmərəm. Öz nömrənizin paketləri və balansı ilə bağlı suallarınıza cavab verə bilərəm.")
        if turn.state["pending"]:  # an injection attempt also voids the open offer: a new yes needs a new quote
            d["action"] = "cancel"
            d["reply"] += " Əvvəlki təklif ləğv edildi, heç bir ödəniş edilmədi."
    elif info := topic.follow_up(turn.msg, turn.state):  # "ətraflı", "sadəcə məlumat": about the topic of this chat
        d.update(info)
    elif routed := intents.intent(turn.msg, turn.account):  # blocked line, roaming, top-up, renewal, off-topic
        d.update(routed)
    elif not pending and (buy or yes) and intents.unsellable(n):
        d["action"], d["pack_id"] = "quote", "none"  # a tariff or another pack: described from the KB, never bought
    elif yes and not no:
        d["action"] = "confirm"
    elif (buy and (pack != "none" or turn.state.get("last_offer_pack")) and not no and not tariff_size(turn.msg)
          and not advice):
        d["action"], d["pack_id"] = "quote", pack if pack != "none" else turn.state["last_offer_pack"]
    elif pending and (question or _QUESTION.search(n) or intents.wallet_cap(turn.msg) is not None):
        # a question about the open offer, or a wallet limit it already meets: restate it
        d["reply"], d["source_ids"] = turn.offer_text(pending), [pending["pack_id"], "HP-06"]
        d["pack_id"] = pending["pack_id"]
        turn.reask(pending)
    elif routed := intents.need(turn.msg, turn.account):  # which pack fits a need or budget: an answer, never a buy
        d.update(routed)
    elif (turn.account and re.search(r"balans|pulqab|ne qeder pul|\bpulum", n)
          and not re.search(r"\bnece\b|yenilen\w*|novbeti", n)):  # the amount, not how to check it
        # account facts need no search: answer the balance directly
        d["topic"] = {"ids": ["BAL-01"], "told": [], "overview": None}
        d["reply"] = (f"Mobil balansınızda {azn(turn.account['mobile_q'])}, "
                      f"pulqabında {azn(turn.account['wallet_q'])} var.")
    # else: a question; an empty reply sends it to the knowledge base (app/rag.py)
    return d

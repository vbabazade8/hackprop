"""What this chat is about: the section of the last real answer and what was already told, kept in the session.

"Ətraflı yaz", "qoşmaq istəmirəm, sadəcə məlumat" or "bu barədə" name no topic, so a search finds nothing useful.
They are answered from the topic of the chat instead: the text of its sections, never a general menu.
"""
import re

from . import intents, kb, rag

_SKIP = ("SUP-", "HP-", "OLD-", "GEN-01", "ROAM-06")  # support, rules and side notes come along with an answer, they are not its topic
_ASKS = re.compile(r"\b(melumat\w*|informasiya\w*|malumat\w*|etrafli\w*|genis|izah\w*|davam|daha cox|daha ne\w*|basqa ne\w*|bilmek|oyrenmek|"
                   r"bu\w* (barede|haqda|haqqda|haqqinda)|basa dusme\w*|tekrar\w*|yeniden)\b")
_AGAIN = re.compile(r"\b(basa dusme\w*|tekrar\w*|yeniden)\b")
# Words that carry no topic of their own, on top of the ones intents.overview() ignores.
_EMPTY = re.compile(r"(melumat\w*|malumat\w*|informasiya\w*|etrafli\w*|genis|izah\w*|davam|daha|cox|basqa|bu|buna|bunu|bunun|onu|onun|"
                    r"o|ona|barede|haqda|haqqda|haqqinda|basa|dusme\w*|tekrar\w*|yeniden|indi|hele|hec|yox|xeyr|ist[ei]mir\w*|"
                    r"isdemir\w*|[qg]os\w*|aktiv\w*|et|ed\w*|elem\w*|yaz\w*|yalniz|ancaq|bilersen|bilersiniz|bilerem|"
                    r"xahis|nese|neyse|birez|biraz|bira[zs]|azca|qisa\w*|sade|tam|bele|olarmi|mumkun\w*|sen|sene|size|bes|ve|amma|ki|sual\w*|soru\w*|mence|yene|lazim\w*|deyil)")
_DECLINES = re.compile(r"\b(ist[ei]mir\w*|isdemir\w*|sadece|ancaq|yalniz)\b")
_POINTS_BACK = re.compile(r"\b(bu|bunun|onun|o|hemin) (barede|haqda|haqqda|haqqinda|movzu\w*)\b")
_ABOUT = re.compile(r"\b(barede|haqda|haqqda|haqqinda)\b")  # after _POINTS_BACK: "universitet haqqında"
_IT = re.compile(r"\b(onu|bunu|onun|bunun)\b")
_PRICE = re.compile(r"\b(qiymet\w*|neceye\w*|necedir|ne qeder\w*|bahadir|pullu\w*)\b")


# What else belongs to a section, most useful first. Written by hand: the nearest sections by meaning drift away
# (after "3 GB" they are the 3-hour pack and the Teams pack).
_MONTHLY = ("NET-07", "NET-28", "NET-08", "NET-29")
_DAILY = ("NET-14", "NET-15", "NET-28")
_TARIFF = ("DM-07", "TAR-02", "TAR-05")
RELATED = {
    **dict.fromkeys(("NET-01", "NET-02", "NET-03", "NET-04", "NET-05"), _MONTHLY),
    "NET-09": ("NET-10", "NET-28", "NET-11"), "NET-12": _DAILY, "NET-13": _DAILY,
    "NET-16": ("NET-18",), "NET-17": ("NET-18",), "NET-20": ("NET-19", "NET-22"), "NET-21": ("NET-19", "NET-22"),
    "NET-07": ("NET-29",), "NET-10": ("NET-11",), "NET-26": ("NET-25", "NET-28"), "NET-30": ("NET-08", "NET-28"),
    **dict.fromkeys(("DM-01", "DM-02", "DM-03", "DM-04", "DM-05", "DM-06"), _TARIFF),
    "PP-01": ("PP-03", "TAR-02", "TAR-05"), "PP-02": ("PP-03", "TAR-02", "TAR-05"), "TAR-02": ("TAR-03",),
    "ROAM-01": ("ROAM-05", "ROAM-02"), "ROAM-02": ("ROAM-03", "ROAM-01"), "ROAM-04": ("ROAM-01",),
    "BAL-01": ("BAL-02", "NET-28"), "BAL-02": ("BAL-01",), "LINE-03": ("LINE-04", "LINE-05", "LINE-06"),
    "LINE-04": ("LINE-03", "LINE-05", "LINE-06"), "PAY-01": ("PAY-02", "PAY-03"), "PAY-03": ("PAY-01",),
}


def _own_words(n: str) -> list:
    return [w for w in re.findall(r"\w+", n) if not (_EMPTY.fullmatch(w) or intents.FILLER.fullmatch(w))]


def _names_another(n: str, topic: dict) -> bool:
    """Does the message name a subject of its own? A word nobody listed ("birez", "qaqa") is not one: only a word the
    knowledge base knows, an off-topic word or "X haqqında" is."""
    own = _own_words(n)
    if _family(topic["ids"][0]) == "NET":
        own = [w for w in own if not w.startswith(("paket", "internet"))]
    known = kb.vocabulary()
    return bool(own) and (len(own) > 3 or bool(_ABOUT.search(n)) or bool(intents.OFFTOPIC.search(n))
                          or any(t in known for w in own for t in kb._tokens(w)))


def _family(code: str) -> str:
    kind = code.split("-")[0]
    return "TAR" if kind in ("DM", "PP") else kind


def follow_up(message: str, state: dict):
    """An answer about the topic of this chat to a message that asks for information and names no other subject, or None.
    "Paket almaq istəmirəm, sadəcə məlumat" names packs: it fits only a chat about packs."""
    topic, n = state.get("topic"), kb.normalize(message)
    if not topic or len(n) > 200 or not _ASKS.search(n):
        return None
    if not _POINTS_BACK.search(n) and _names_another(n, topic):
        return None
    note = " (heç nə aktivləşdirmirəm)" if _DECLINES.search(n) else ""
    if topic.get("overview"):
        return {"reply": f"Oldu, sadəcə məlumat verirəm{note}. {topic['overview']}", "source_ids": topic["ids"], "topic": topic}
    rows, main, told = kb.rows(), topic["ids"][0], topic["told"]
    fresh = [] if _AGAIN.search(n) else [c for c in RELATED.get(main, ()) if c not in told]
    ids = [main] + fresh[:1]
    text = " ".join(rows[i]["text"] for i in ids)
    if not fresh and main in told and not _AGAIN.search(n):
        text += " Bu mövzuda bilik bazamda başqa məlumat yoxdur, konkret sualınız varsa, yazın."
    return {"reply": f"“{rows[main]['title']}” barədə məlumat{note}: {text}", "source_ids": ids,
            "topic": {**topic, "told": told + [i for i in ids if i not in told]}}


def question(message: str, state: dict) -> dict:
    """rag.answer() for a question; one that is unclear alone ("Bəs onu necə dayandırım?") is read with the topic."""
    topic, rows, n = state.get("topic"), kb.rows(), kb.normalize(message)
    last = next((x["text"] for x in reversed(state["history"]) if x["role"] == "user"), "")
    if topic and _PRICE.search(n) and not _own_words(_PRICE.sub(" ", n)) and not topic.get("overview"):
        main = topic["ids"][0]  # "Bəs qiyməti?": the price is in the section itself, roaming prices are not in the KB
        if _family(main) == "ROAM":
            return {**intents.roaming("rominq qiymeti", {}), "rag": None}
        return {"reply": rows[main]["text"], "source_ids": [main], "rag": None}
    r = rag.answer(message)
    points_back = bool(_IT.search(n))
    if not rag.in_domain(message) or (r["rag"]["used"] and not points_back):
        return r  # clear on its own, or a new subject ("Dollar neçə manatdır?"): the topic must not answer it
    if topic and not topic.get("overview"):
        # "Onu necə dayandırım?" after a pack: the section of this topic that shares words with the question
        near = {topic["ids"][0], *RELATED.get(topic["ids"][0], ())}
        best = next((c for c, _ in kb.BM25(rows, kb.questions()).scores(message) if c in near), None)
        if best:
            return {"reply": rows[best]["text"], "source_ids": [best], "rag": {**r["rag"], "used": [best]}}
    if r["rag"]["used"]:
        return r
    return rag.answer(message, last)


def remember(state: dict, result: dict, decision: dict, clear: bool = True) -> None:
    """After a turn: the topic the next message may refer to. clear=False: we only asked what was meant."""
    if decision.get("topic"):
        state["topic"] = decision["topic"]
        return
    ids = [i for i in result["source_ids"] if not i.startswith(_SKIP) and i in kb.rows()]
    if not ids or not clear:
        return
    told = [i for i in ids if kb.rows()[i]["text"] in result["reply"]]
    old = state.get("topic")
    if old and old["ids"][0] == ids[0]:
        told = old["told"] + [i for i in told if i not in old["told"]]
    state["topic"] = {"ids": ids[:8], "told": told,
                      "overview": result["reply"] if decision.get("overview") else None}

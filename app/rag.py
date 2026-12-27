"""Retrieval-augmented answers without a language model: retrieve, check confidence, answer from the source text.

1. Retrieve: hybrid search (app/retrieval.py) ranks the knowledge base sections for the question.
2. Check: both the meaning and the keywords must be close enough. If only one is, ask which of the top three topics
   was meant; if neither is, say the knowledge base has no answer.
3. Answer: the reply is the text of the best section (two for a comparison), with its code as the source.

The "G" is extractive on purpose: every sentence about a price, a code or a rule is copied from the knowledge base,
so it cannot be invented, and an answer costs nothing. The price is style: replies read like the source text.
"""
import logging
import re
import time

from . import kb, retrieval
from .config import RAG_K

log = logging.getLogger("rag")

# Instructions to the assistant, not answers for a subscriber (the rules they state are enforced in code).
NOT_ANSWERS = frozenset(kb.rows(("policy",)))

# Confidence thresholds, chosen on the "dev" questions of data/eval/questions.jsonl (scripts/retrieval_eval.py).
MIN_COSINE = 0.895  # e5 similarities are squeezed into about 0.8-1.0: off-topic questions still reach 0.89
MIN_LEXICAL = 4.5  # BM25

_SIZE = re.compile(r"(?<![\d,.])(\d{1,6}(?:[.,]\d+)?)[\s-]*(gb|qb|giqabayt|mb|meqabayt)")
_COMPARE = re.compile(r"\b(ferq\w*|muqayise\w*)\b")
_PROBLEM = re.compile(r"\b(\w+m[iu]r|\w+mir(em|ik)|olmur|alinmir|\w+m[ae]d[iu]|\w+m[ae]y[iu]b|problem\w*)\b")
UNKNOWN = ("Bu suala bilik bazamda dəqiq cavab tapmadım, ona görə təxmin etmirəm. İnternet paketləri, tariflər, balans, xətt "
           "və rominqlə bağlı kömək edə bilərəm: sualınızı bir az dəqiqləşdirin və ya onlayn dəstəkdə “Operator” yazın.")


def _sizes(text: str) -> set:
    """Data volumes a text names, in MB: "1,5 GB" and "1500 MB" are the same size."""
    return {round(float(n.replace(",", ".")) * (1 if unit.startswith("m") else 1000))
            for n, unit in _SIZE.findall(kb.normalize(text))}


def warm() -> None:
    try:
        retrieval.retriever().search("internet paketi", 1)
    except Exception:
        log.exception("retriever warm-up failed")


def mode() -> str:
    """"hybrid" (vectors + keywords) or "bm25" (keywords only)."""
    return retrieval.retriever().mode


def retrieve(query: str, k: int = RAG_K) -> list:
    """The k best sections. A question about "12 GB" never gets the 6 GB section: to both rankings they look alike."""
    asked = _sizes(query)
    other_size = {c for c, r in kb.rows().items() if asked and _sizes(r["title"]) and not asked & _sizes(r["title"])}
    return retrieval.retriever().search(query, k, exclude=NOT_ANSWERS | other_size)


def confident(hit) -> bool:
    """Meaning and keywords must agree: each alone is fooled by off-topic questions ("Dollar neçə manatdır?")."""
    return (hit.lexical or 0) >= MIN_LEXICAL and (hit.cosine is None or hit.cosine >= MIN_COSINE)


def close(hits: list) -> bool:
    """Not sure enough to answer, but one signal is strong: worth asking which topic was meant."""
    return any((h.lexical or 0) >= MIN_LEXICAL or (h.cosine or 0) >= MIN_COSINE for h in hits[:3])


def choose(query: str, hits: list) -> list:
    """The sections to answer from: the best one, the best of each kind for a comparison, none if unsure."""
    good = [h for h in hits if confident(h)]
    if not good or good[0] is not hits[0]:
        return []
    if _COMPARE.search(kb.normalize(query)):
        other = [h for h in good[1:] if h.code.split("-")[0] != good[0].code.split("-")[0]]
        return [good[0]] + other[:1]
    return good[:1]


def in_domain(message: str) -> bool:
    """Is every word of the message known to the knowledge base? "Dollar neçə manatdır?" after a question about roaming
    is a new subject, not a follow-up."""
    return kb.vocabulary() >= set(kb._tokens(message))


def answer(message: str, previous: str = "") -> dict:
    """{"reply", "source_ids", "rag"} for a question. previous: the subscriber's message before this one, used only
    when this one is unclear on its own ("Bəs onu necə dayandırım?")."""
    t = time.perf_counter()
    query, hits = message, retrieve(message)
    picked = choose(message, hits)
    if not picked and previous and in_domain(message):
        query = previous + " " + message
        again = retrieve(query)
        picked = choose(query, again)
        hits = again if picked else hits
    rows = kb.rows()
    trace = {"mode": mode(), "ms": round((time.perf_counter() - t) * 1000), "used": [h.code for h in picked],
             "hits": [{"code": h.code, "vector_rank": h.vector_rank, "lexical_rank": h.lexical_rank,
                       "cosine": h.cosine and round(h.cosine, 3)} for h in hits]}
    if not picked and close(hits):
        return {"reply": "Sualınızı tam dəqiq başa düşmədim. Bunlardan hansını nəzərdə tuturdunuz: "
                         + "; ".join(f"“{rows[h.code]['title']}”" for h in hits[:3]) + "?",
                "source_ids": [h.code for h in hits[:3]], "rag": trace}
    if not picked:
        return {"reply": UNKNOWN, "source_ids": ["SUP-01"], "rag": trace}
    ids = [h.code for h in picked]
    text = " ".join(rows[c]["text"] for c in ids)
    if _PROBLEM.search(kb.normalize(message)) and not ids[0].startswith("SUP"):
        short = re.sub(r"[“”\"«»\s]+", " ", message).strip()[:160]
        if "Operator" not in text:
            text += " Problem qalarsa, onlayn dəstəkdə “Operator” yazın və ya *1111 nömrəsinə zəng edin."
        text += f" Operator üçün qısa xülasə: “{short}”"
        ids.append("SUP-01")
    return {"reply": text, "source_ids": ids, "rag": trace}

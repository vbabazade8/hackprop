"""Knowledge base access: sections, keyword (BM25) search, source_id checks.

Sections are read from the SQLite store data/kb.db (app/kbstore.py), the source of truth for facts and
source_ids. If it is missing or broken, data/kb/*.jsonl (the files it is built from) is read instead and an
error is logged, so a bad store never takes the chat down.
"""
import json
import logging
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache

from . import kbstore
from .config import ROOT

log = logging.getLogger("kb")

KB_DIR = ROOT / "data" / "kb"
SHARED = ("core", "policy")  # answered from; optional.jsonl is only shown as titles
LOADED_FROM = {}  # scopes -> where rows() read them (shown on /health)


def _file_rows(scopes: tuple) -> dict:
    out = {}
    for name in scopes:
        for line in (KB_DIR / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["source_id"]] = row
    return out


@lru_cache(maxsize=None)
def rows(scopes: tuple = SHARED) -> dict:
    """code -> section, in source order: from the KB store, else from the source files."""
    try:
        st = kbstore.store()
        missing = [s for s in scopes if s not in st.counts()]
        if not missing:
            found = st.sections(scopes)
            LOADED_FROM[scopes] = st.name
            return found
        log.error("%s has no %s sections", st.name, missing)
    except Exception as e:
        log.error("KB store unavailable: %s: %s", type(e).__name__, e)
    log.error("reading data/kb/*.jsonl")
    LOADED_FROM[scopes] = "data/kb/*.jsonl"
    return _file_rows(scopes)


@lru_cache(maxsize=None)
def all_ids() -> frozenset:
    return frozenset(rows(("core", "policy", "optional")))


@lru_cache(maxsize=None)
def questions() -> dict:
    """code -> example questions in everyday words (data/questions.json). Only searched, never shown: the sections
    are written formally ("vəsait", "deaktiv olunur"), people ask "pulum çatmır", "nömrəm itər"."""
    return json.loads((ROOT / "data" / "questions.json").read_text(encoding="utf-8"))


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold().replace("̇", "")
    return s.translate(str.maketrans("əğıöşüç", "egiosuc"))


_SAME = {"manat": "azn", "manatliq": "azn", "meqabayt": "mb", "giqabayt": "gb", "qb": "gb", "kontur": "kart"}


def _tokens(text: str) -> list:
    stop = {"de", "da", "bir", "ve", "ne", "ucun", "bu", "ki", "mi", "men", "ile", "nece", "mene"}
    # "gosmag", "qosmaq": people swap g and q, so the search treats them as one letter
    return [_SAME.get(w, w)[:6].replace("g", "q") for w in re.findall(r"\w+", normalize(text)) if w not in stop]


@lru_cache(maxsize=None)
def vocabulary() -> frozenset:
    """Every search token of the sections and their example questions, plus the words a follow-up is made of."""
    texts = [r["title"] + " " + r["text"] for r in rows().values()] + [q for qs in questions().values() for q in qs]
    return frozenset(w for t in texts for w in _tokens(t)) | frozenset(_tokens("bes onu bunu onun bunun hansi niye harada davam"))


class BM25:
    """Lexical ranking over a set of sections (title counted twice), with Azerbaijani-aware normalisation."""

    def __init__(self, sections: dict, questions: dict = None):
        self.rows = sections
        self.docs = {sid: Counter(_tokens(" ".join([r["title"], r["title"], r["text"], *(questions or {}).get(sid, [])])))
                     for sid, r in sections.items()}
        self.df = Counter(w for d in self.docs.values() for w in d)
        self.avg = sum(sum(d.values()) for d in self.docs.values()) / max(1, len(self.docs))

    def scores(self, query: str) -> list:
        """(code, score) of every section that shares a word with the query, best first."""
        docs, df, avg = self.docs, self.df, self.avg
        q = set(_tokens(query))
        scored = []
        for sid, d in docs.items():
            n = sum(d.values())
            s = sum(math.log((len(docs) + 1) / (df[w] + 0.5)) * d[w] * 2.2 / (d[w] + 1.2 * (0.25 + 0.75 * n / avg))
                    for w in q & d.keys())
            if s > 0:
                scored.append((sid, s))
        return sorted(scored, key=lambda x: -x[1])


def clean_ids(ids) -> list:
    """Keep only known source ids, unique, in order."""
    known = all_ids()
    out = []
    for i in ids or []:
        i = str(i).strip().upper()
        if i in known and i not in out:
            out.append(i)
    return out

"""Hybrid search over the KB store: what a question means (vectors) and what it says (keywords).

- Vectors: a local embedding model (app/vectors.py) and an exact cosine scan with numpy. A knowledge base of this size needs no index.
- Keywords: BM25 (app/kb.py), for exact codes and numbers such as "NET-01" or "3 GB".
- The two rankings are fused with reciprocal rank fusion (RRF).

Without the vector packages (requirements.txt), the model or stored vectors, it ranks by BM25 alone and
says so in the log; it never fails a turn for that. Another backend implements the same three methods.
"""
import logging
import threading
from typing import NamedTuple, Protocol

from . import kb, kbstore

log = logging.getLogger("retrieval")

RRF_K = 60  # reciprocal rank fusion constant (the usual default)


class Hit(NamedTuple):
    code: str
    score: float
    vector_rank: int = None  # 1-based rank in the vector ranking, None if not ranked there
    lexical_rank: int = None  # 1-based rank in the BM25 ranking, None if no keyword matched
    cosine: float = None  # similarity of the question and the section, None without vectors
    lexical: float = None  # BM25 score, None if no keyword matched


class Retriever(Protocol):
    mode: str  # "hybrid" or "bm25"

    def search(self, query: str, k: int, exclude=frozenset()) -> list:
        """The k best sections for a text, as Hit, best first; codes in exclude are skipped."""

    def upsert(self, scope: str, rows: list) -> dict:
        """Add or update sections by code (source_id); returns the codes added, updated and unchanged."""

    def delete(self, codes) -> int:
        """Remove sections by code; returns how many were removed."""


class LocalRetriever:
    """SQLite store + exact vector scan + BM25. Searches the answerable scopes (core + policy)."""

    def __init__(self, store: kbstore.Store = None, scopes: tuple = kb.SHARED, embedder=None, vectors: bool = True):
        self.store = store or kbstore.store()
        self.scopes = scopes
        self.bm25 = kb.BM25(self.store.sections(scopes), kb.questions())
        self.codes, self.emb, self.embedder, self.vector_error = [], None, None, None
        if vectors:
            try:
                self._load_vectors(embedder)
            except Exception as e:  # missing package, model or vectors: keyword search still works
                self.vector_error = f"{type(e).__name__}: {e}"
                log.warning("vector search off, ranking by BM25 only: %s", self.vector_error)

    @property
    def mode(self) -> str:
        return "bm25" if self.emb is None else "hybrid"

    def _load_vectors(self, embedder) -> None:
        import numpy as np

        from . import vectors

        meta = self.store.meta("embedding")
        if not meta:
            raise RuntimeError("the store has no vectors: run python scripts/build_index.py --embed")
        if (meta.get("model"), meta.get("revision")) != (vectors.MODEL_REPO, vectors.MODEL_REVISION):
            raise RuntimeError(f"vectors were made by {meta.get('model')}@{meta.get('revision')}, not the pinned model")
        rows = self.store.vectors(self.scopes)
        total = len(self.bm25.rows)
        if len(rows) < total:
            log.warning("%d of %d sections have no current vector and are found by BM25 only: "
                        "run python scripts/build_index.py --embed", total - len(rows), total)
        if not rows:
            raise RuntimeError("no current vectors")
        self.embedder = embedder or vectors.Embedder()
        # The model in use must give the vector the build gave (catches another model or a broken quantization).
        probe = np.array(meta["probe"], dtype=np.float32)
        self.probe_cosine = float(self.embedder.encode([vectors.PROBE], "query")[0] @ probe)
        if self.probe_cosine < vectors.PROBE_MIN_COSINE:
            raise RuntimeError(f"embedding model differs from the one that built the vectors ({self.probe_cosine:.4f})")
        self.codes = [c for c, _ in rows]
        self.emb = np.frombuffer(b"".join(v for _, v in rows), dtype=np.float32).reshape(len(rows), meta["dim"])
        # example questions (data/questions.json) are embedded here, in about a second, so they are never stale
        pairs = [(c, q) for c in self.codes for q in kb.questions().get(c, [])]
        if pairs:
            self.emb = np.vstack([self.emb, self.embedder.encode([q for _, q in pairs], "query")])
            self.codes += [c for c, _ in pairs]

    def embed(self, text: str):
        return None if self.mode == "bm25" else self.embedder.encode([text], "query")[0]

    def search(self, query: str, k: int, exclude=frozenset()) -> list:
        lexical = {c: s for c, s in self.bm25.scores(query) if c not in exclude}
        cosine = {}
        if self.mode != "bm25":
            # a section is as close as its closest text: its own or one of its example questions
            for c, s in sorted(zip(self.codes, self.emb @ self.embed(query)), key=lambda x: -x[1]):
                if c not in exclude:
                    cosine.setdefault(c, float(s))
        ranks = [{c: n for n, c in enumerate(r, 1)} for r in (cosine, lexical)]  # both dicts are best first
        score = {}
        for ranking in ranks:
            for code, n in ranking.items():
                score[code] = score.get(code, 0.0) + 1.0 / (RRF_K + n)
        best = sorted(score, key=lambda c: -score[c])[:k]
        return [Hit(c, score[c], ranks[0].get(c), ranks[1].get(c), cosine.get(c), lexical.get(c)) for c in best]

    def upsert(self, scope: str, rows: list) -> dict:
        return self.store.upsert(scope, rows)

    def delete(self, codes) -> int:
        return self.store.delete(codes)


_retriever = None
_lock = threading.Lock()


def retriever() -> Retriever:
    """The process-wide retriever (loading the embedding model takes about a second)."""
    global _retriever
    if _retriever is None:
        with _lock:
            if _retriever is None:
                _retriever = LocalRetriever()
    return _retriever

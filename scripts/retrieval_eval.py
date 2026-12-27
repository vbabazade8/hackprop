"""Offline benchmark of the RAG pipeline: no server, no network, no cost. About 10 seconds.

Questions: data/eval/questions.jsonl. "dev" was used to choose the thresholds in app/rag.py; "test" was written
before the pipeline and is only measured. An empty "codes" list means the knowledge base has no answer.

Retrieval (answerable questions): hit@k = an expected section is in the top k; MRR = mean of 1 / its rank.
Answers: right = answered from an expected section; when there is no answer, the pipeline must not answer.

Usage: python scripts/retrieval_eval.py [--split dev|test] [--misses]
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import rag, retrieval  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--split", default="test", choices=("dev", "test"))
    a.add_argument("--misses", action="store_true", help="list wrong answers with their scores")
    args = a.parse_args()
    qs = [json.loads(x) for x in (ROOT / "data/eval/questions.jsonl").read_text(encoding="utf-8").splitlines()]
    qs = [q for q in qs if q["split"] == args.split]
    hybrid = retrieval.retriever()
    if hybrid.mode != "hybrid":
        sys.exit(f"vector search unavailable: {hybrid.vector_error}")
    known = [q for q in qs if q["codes"]]

    def by_vector(q):
        return sorted(hybrid.search(q, 200, exclude=rag.NOT_ANSWERS), key=lambda h: h.vector_rank)

    rankers = {"bm25": lambda q: retrieval.LocalRetriever(vectors=False).search(q, 200, exclude=rag.NOT_ANSWERS),
               "vectors": by_vector, "hybrid": lambda q: hybrid.search(q, 200, exclude=rag.NOT_ANSWERS)}
    print(f"{args.split}: {len(known)} answerable questions, {len(qs) - len(known)} without an answer in the KB\n")
    print(f"{'':9s}{'hit@1':>7s}{'hit@3':>7s}{'hit@5':>7s}{'MRR':>7s}")
    for name, rank in rankers.items():
        pos = []
        for q in known:
            codes = [h.code for h in rank(q["q"])]
            pos.append(min((codes.index(c) + 1 for c in q["codes"] if c in codes), default=10 ** 6))
        print(f"{name:9s}" + "".join(f"{sum(p <= k for p in pos) / len(pos):7.0%}" for k in (1, 3, 5))
              + f"{statistics.mean(1 / p for p in pos):7.2f}")
    right = wrong = asked = declined = refused = 0
    times, bad = [], []
    for q in qs:
        t = time.perf_counter()
        r = rag.answer(q["q"])
        times.append((time.perf_counter() - t) * 1000)
        used = r["rag"]["used"]
        top = r["rag"]["hits"][0]
        if q["codes"]:
            ok = bool(set(used) & set(q["codes"]))
            offered = not used and bool(set(r["source_ids"]) & set(q["codes"]))  # "which of these did you mean?"
            right, wrong, asked = right + ok, wrong + (bool(used) and not ok), asked + offered
            declined += not used and not offered
        else:
            ok = not used
            refused += ok
        if not ok:
            lex = max((h.lexical or 0 for h in rag.retrieve(q["q"])), default=0)
            bad.append(f"  {q['q']}  expected {q['codes'] or 'no answer'}, used {used or 'none'}, "
                       f"top {top['code']} cosine {top['cosine']} bm25 {lex:.1f}")
    print(f"\nanswers: {right}/{len(known)} right, {asked} asked back with the right topic listed, "
          f"{wrong} from another section, {declined} declined\n"
          f"no answer in the KB: {refused}/{len(qs) - len(known)} not answered")
    print(f"latency: p50 {statistics.median(times):.0f} ms, max {max(times):.0f} ms")
    if args.misses:
        print("\n".join(bad))


if __name__ == "__main__":
    main()

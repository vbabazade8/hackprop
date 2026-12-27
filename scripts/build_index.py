"""Load knowledge base sections into the SQLite store (data/kb.db) and embed them with the local model.

Incremental by section code: new and changed sections are written and embedded, unchanged ones are left alone,
codes gone from a source scope are deleted. The first run downloads the embedding model (about 470 MB, pinned by
SHA-256) and keeps an int8 version of about 120 MB.

Usage:
  python scripts/build_index.py                  # sync data/kb/{core,policy,optional}.jsonl and embed
  python scripts/build_index.py --source export.jsonl --scope core   # make scope `core` hold exactly that file
  python scripts/build_index.py --upsert extra.jsonl --scope core    # add or update these, delete nothing
  python scripts/build_index.py --delete NET-31 NET-32               # remove sections by code
  python scripts/build_index.py --check          # store == data/kb files; vectors current and from this model
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import kbstore  # noqa: E402


def _embed(store, everything: bool) -> str:
    try:
        from app import vectors
    except ImportError as e:
        return f"not embedded ({e.name} missing: pip install -r requirements.txt)"
    t = time.monotonic()
    vectors.prepare_model()
    n = vectors.embed_store(store, vectors.Embedder(), everything=everything)
    return f"embedded {n} section(s) in {time.monotonic() - t:.1f}s"


def _report(scope: str, r: dict) -> str:
    parts = [f"{len(r[k])} {k}" for k in ("added", "updated", "deleted", "unchanged") if k in r]
    changed = r["added"] + r["updated"] + r.get("deleted", [])
    return f"{scope}: " + ", ".join(parts) + (f" ({' '.join(changed[:8])}{' ...' if len(changed) > 8 else ''})"
                                               if changed else "")


def check(store) -> int:
    problems = kbstore.diff(store, kbstore.source_rows())
    for p in problems:
        print("STALE", p)
    counts = store.counts()
    for scope, c in sorted(counts.items()):
        print(f"{scope}: {c['sections']} sections, {c['embedded']} with a current vector, ~{c['tokens']} tokens")
    try:
        from app import retrieval, vectors  # noqa: F401
    except ImportError as e:
        print(f"vectors not checked ({e.name} missing)")
        return 1 if problems else 0
    vectors.prepare_model()
    r = retrieval.LocalRetriever(store)
    if r.mode != "hybrid":
        print("VECTORS", r.vector_error)
        return 1
    top = r.search("internet paketi 3 GB 28 gun", 3)
    print(f"vectors OK: {r.mode} search on {store.name}, probe cosine {r.probe_cosine:.4f}, "
          f"'internet paketi 3 GB 28 gun' -> {' '.join(h.code for h in top)}")
    return 1 if problems else 0


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--db", default=str(kbstore.DB_PATH), help="SQLite store")
    a.add_argument("--source", help="JSONL file: the scope will hold exactly these sections")
    a.add_argument("--upsert", help="JSONL file: add or update these sections, delete none")
    a.add_argument("--scope", default="core", help="scope for --source / --upsert (default core)")
    a.add_argument("--delete", nargs="+", metavar="CODE", help="remove sections by code")
    a.add_argument("--no-embed", action="store_true", help="sync text only")
    a.add_argument("--reembed", action="store_true", help="embed every section again")
    a.add_argument("--check", action="store_true", help="verify the store against data/kb and the model")
    args = a.parse_args()

    if args.check:
        sys.exit(check(kbstore.Store(Path(args.db))))
    store = kbstore.Store(Path(args.db), write=True)
    t = time.monotonic()
    if args.delete:
        print(f"deleted {store.delete(args.delete)} section(s)")
    elif args.upsert:
        print(_report(args.scope, store.upsert(args.scope, kbstore.read_jsonl(Path(args.upsert)))))
    elif args.source:
        print(_report(args.scope, store.sync(args.scope, kbstore.read_jsonl(Path(args.source)))))
    else:
        for scope, rows in kbstore.source_rows().items():
            print(_report(scope, store.sync(scope, rows)))
    if not args.no_embed:  # also re-embeds everything when the stored vectors came from another model
        print(_embed(store, args.reembed))
    left = len(store.unembedded())
    if left:
        print(f"{left} section(s) have no current vector")
    store.compact()
    print(f"{Path(args.db).name}: {sum(c['sections'] for c in store.counts().values())} sections ({time.monotonic() - t:.1f}s)")


if __name__ == "__main__":
    main()

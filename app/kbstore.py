"""The knowledge base store: the one place the app reads KB sections from.

One SQLite file, data/kb.db, committed and opened read-only at runtime (standard library only, so the
rest of the app does not depend on the vector packages). One row per section, keyed by its code (source_id):

    code      NET-01                    primary key, the id answers cite in source_ids
    scope     core / policy / optional  which feed it came from (core + policy are searched for answers)
    position  order within the scope   as in the source files
    type      tariff / pack / policy / support / line / ...   metadata for filtering and reports
    topic     the section's topic       
    doc       the section as JSON       exactly as ingested (title, text, page, version, ...)
    sha       SHA-256 of doc            what incremental sync compares
    vec       float32 embedding         of "topic. title. text", NULL until embedded
    vec_sha   sha the vector was made from (a vector with vec_sha != sha is stale and not used)

Filled by scripts/build_index.py from JSONL files (data/kb/*.jsonl, or any file with the same fields).
Sync is incremental by code: new and changed sections are written (and re-embedded when the embedding model
is available), unchanged ones are left alone, codes gone from the source are deleted.

"""
import hashlib
import json
import logging
import math
import os
import sqlite3
import threading
from pathlib import Path

from .config import ROOT

log = logging.getLogger("kbstore")

DB_PATH = Path(os.getenv("KB_DB", str(ROOT / "data" / "kb.db")))
SOURCE_DIR = ROOT / "data" / "kb"
SOURCE_SCOPES = ("core", "policy", "optional")
# Measured on today's KB: 1.67 characters per token (Azerbaijani). Dividing by 1.5 overestimates
# by about 10%. Only shown in the index report.
CHARS_PER_TOKEN = 1.5

# Section type from the code prefix; a source row may carry its own "type", which wins.
TYPES = {"TAR": "tariff", "DM": "tariff", "PP": "tariff", "OLD": "tariff", "NET": "pack", "GEN": "general",
         "BAL": "balance", "PAY": "payment", "LINE": "line", "SUP": "support", "ROAM": "roaming", "HP": "policy"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS sections (
    code TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    position INTEGER NOT NULL,
    type TEXT NOT NULL,
    topic TEXT NOT NULL,
    doc TEXT NOT NULL,
    sha TEXT NOT NULL,
    tokens INTEGER NOT NULL,
    vec BLOB,
    vec_sha TEXT
);
CREATE INDEX IF NOT EXISTS sections_scope ON sections (scope, position);
CREATE INDEX IF NOT EXISTS sections_type ON sections (type);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def section_type(row: dict) -> str:
    return str(row.get("type") or TYPES.get(row["source_id"].split("-")[0], "service"))


def line(row: dict) -> str:
    """The section as one line of text."""
    return f"[{row['source_id']}] {row['title']}: {row['text']}"


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def doc_json(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False)  # source key order kept: the app sees the row as ingested


def read_jsonl(path: Path) -> list:
    out = []
    for n, text in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if text.strip():
            row = json.loads(text)
            for key in ("source_id", "topic", "title", "text"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"{path}:{n}: missing {key}")
            out.append(row)
    return out


def source_rows(scopes: tuple = SOURCE_SCOPES, directory: Path = SOURCE_DIR) -> dict:
    """scope -> rows, from data/kb/<scope>.jsonl (the kit's files, the ingestion source of this store)."""
    return {s: read_jsonl(directory / f"{s}.jsonl") for s in scopes}


class Store:
    """The SQLite KB store. Readers open it read-only; scripts/build_index.py opens it for writing."""

    kind = "sqlite"

    def __init__(self, path: Path = None, write: bool = False):
        self.path = Path(path or DB_PATH)
        if write:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path, check_same_thread=False)
            self.db.executescript(SCHEMA)
        else:
            if not self.path.is_file():
                raise FileNotFoundError(self.path)
            self.db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        self.lock = threading.Lock()
        self.name = f"KB store {self.path.name}"

    # ---------------- read ----------------

    def _scopes_sql(self, scopes: tuple):
        marks = ",".join("?" * len(scopes))
        order = "CASE scope " + " ".join(f"WHEN ? THEN {i}" for i in range(len(scopes))) + " END, position"
        return marks, order, list(scopes) + list(scopes)

    def sections(self, scopes: tuple, codes=None) -> dict:
        """code -> section dict, in source order (scopes in the order given, then position). codes: only these."""
        marks, order, args = self._scopes_sql(scopes)
        sql = f"SELECT code, doc FROM sections WHERE scope IN ({marks}) ORDER BY {order}"
        with self.lock:
            rows = self.db.execute(sql, args).fetchall()
        return {c: json.loads(d) for c, d in rows if codes is None or c in codes}

    def catalog(self, scopes: tuple) -> list:
        """(code, type, tokens) for every section in scopes, in source order, without the texts."""
        marks, order, args = self._scopes_sql(scopes)
        with self.lock:
            return self.db.execute(f"SELECT code, type, tokens FROM sections WHERE scope IN ({marks}) ORDER BY {order}",
                                   args).fetchall()

    def vectors(self, scopes: tuple) -> list:
        """(code, vector bytes) for sections in scopes that have a current vector."""
        marks, order, args = self._scopes_sql(scopes)
        with self.lock:
            return self.db.execute(f"SELECT code, vec FROM sections WHERE scope IN ({marks}) AND vec IS NOT NULL "
                                   f"AND vec_sha = sha ORDER BY {order}", args).fetchall()

    def current_vectors(self) -> list:
        """(code, sha, vector bytes) of every section with a current vector."""
        with self.lock:
            return self.db.execute("SELECT code, sha, vec FROM sections WHERE vec IS NOT NULL AND vec_sha = sha").fetchall()

    def meta(self, key: str, default=None):
        with self.lock:
            row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def counts(self) -> dict:
        with self.lock:
            rows = self.db.execute("SELECT scope, COUNT(*), SUM(vec IS NOT NULL AND vec_sha = sha), SUM(tokens) "
                                   "FROM sections GROUP BY scope").fetchall()
        return {s: {"sections": n, "embedded": e or 0, "tokens": t or 0} for s, n, e, t in rows}

    # ---------------- write (scripts/build_index.py) ----------------

    def set_meta(self, key: str, value) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                            (key, json.dumps(value, sort_keys=True)))

    def upsert(self, scope: str, rows: list, ordered: bool = False) -> dict:
        """Insert new sections, update changed ones (their vector becomes stale), leave unchanged ones.
        ordered: the scope's order becomes the order of rows (sync); otherwise sections keep their place and new
        ones go to the end of the scope. Returns the codes added, updated and unchanged."""
        report = {"added": [], "updated": [], "unchanged": []}
        with self.lock, self.db:
            end = self.db.execute("SELECT COALESCE(MAX(position) + 1, 0) FROM sections WHERE scope = ?",
                                  (scope,)).fetchone()[0]
            for n, row in enumerate(rows):
                code, doc = row["source_id"], doc_json(row)
                sha = hashlib.sha256(doc.encode("utf-8")).hexdigest()
                old = self.db.execute("SELECT sha, scope, position FROM sections WHERE code = ?", (code,)).fetchone()
                if ordered:
                    pos = n
                elif old and old[1] == scope:
                    pos = old[2]
                else:
                    pos, end = end, end + 1
                if old and old[0] == sha and old[1] == scope:
                    report["unchanged"].append(code)
                    if old[2] != pos:
                        self.db.execute("UPDATE sections SET position = ? WHERE code = ?", (pos, code))
                    continue
                self.db.execute(
                    "INSERT INTO sections (code, scope, position, type, topic, doc, sha, tokens) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (code) DO UPDATE SET scope = excluded.scope, "
                    "position = excluded.position, type = excluded.type, topic = excluded.topic, doc = excluded.doc, "
                    "sha = excluded.sha, tokens = excluded.tokens",
                    (code, scope, pos, section_type(row), row["topic"], doc, sha, estimate_tokens(line(row))))
                report["updated" if old else "added"].append(code)
        return report

    def delete(self, codes) -> int:
        with self.lock, self.db:
            return sum(self.db.execute("DELETE FROM sections WHERE code = ?", (c,)).rowcount for c in codes)

    def sync(self, scope: str, rows: list) -> dict:
        """Make the scope hold exactly these rows: upsert them, delete the scope's codes not among them."""
        codes = [r["source_id"] for r in rows]
        if len(set(codes)) != len(codes):
            raise ValueError(f"duplicate codes in {scope}")
        with self.lock:
            held = {c for (c,) in self.db.execute("SELECT code FROM sections WHERE scope = ?", (scope,))}
        report = self.upsert(scope, rows, ordered=True)
        gone = sorted(held - set(codes))
        self.delete(gone)
        report["deleted"] = gone
        return report

    def unembedded(self) -> list:
        """(code, passage text) of sections whose vector is missing or stale."""
        with self.lock:
            rows = self.db.execute("SELECT code, doc FROM sections WHERE vec IS NULL OR vec_sha IS NOT sha "
                                   "ORDER BY scope, position").fetchall()
        return [(c, passage(json.loads(d))) for c, d in rows]

    def set_vectors(self, items) -> None:
        """items: (code, float32 vector bytes) for the section's current text."""
        with self.lock, self.db:
            for code, blob in items:
                self.db.execute("UPDATE sections SET vec = ?, vec_sha = sha WHERE code = ?", (blob, code))

    def clear_vectors(self) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE sections SET vec = NULL, vec_sha = NULL")

    def compact(self) -> None:
        with self.lock:
            self.db.execute("VACUUM")


def passage(row: dict) -> str:
    """Text embedded for one section: topic, title and body."""
    return f"{row['topic']}. {row['title']}. {row['text']}"


def diff(store: Store, source: dict) -> list:
    """Differences between the store and source rows (scope -> rows): [] when the store holds exactly them."""
    out = []
    for scope, rows in source.items():
        held = store.sections((scope,))
        want = {r["source_id"]: r for r in rows}
        if list(held) != list(want):
            missing, extra = sorted(set(want) - set(held)), sorted(set(held) - set(want))
            out.append(f"{scope}: codes or order differ (missing {missing[:5]}, extra {extra[:5]})")
        out += [f"{scope}: {c} differs" for c in want if c in held and held[c] != want[c]]
    return out


_store = None
_store_lock = threading.Lock()


def store() -> Store:
    """The read-only KB store, opened once per process."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = Store()
    return _store

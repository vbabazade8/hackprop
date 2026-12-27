"""The KB store (app/kbstore.py) and the search over it (app/retrieval.py, app/rag.py).

Only the last class needs requirements.txt and the embedding model; elsewhere the ranking is BM25.
Run: python -m unittest discover -s tests -v
"""
import importlib.util
from array import array
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("VAR_DIR", tempfile.mkdtemp(prefix="hp_test_"))
sys.path[:0] = [str(ROOT)]

from app import kb, kbstore, rag, retrieval  # noqa: E402

HAS_VECTOR_DEPS = all(importlib.util.find_spec(m) for m in ("numpy", "onnxruntime", "sentencepiece"))


def row(code, text="t", topic="Topic", **extra):
    return {"source_id": code, "topic": topic, "title": f"{code} title", "text": text, **extra}


def vec(i, dim=384) -> bytes:
    """A unit vector along axis i, as stored (float32 bytes)."""
    v = array("f", [0.0] * dim)
    v[i] = 1.0
    return v.tobytes()




class CommittedStore(unittest.TestCase):
    def test_store_holds_exactly_the_source_files(self):
        problems = kbstore.diff(kbstore.Store(), kbstore.source_rows())
        self.assertEqual(problems, [], "data/kb changed: run python scripts/build_index.py")

    def test_missing_store_falls_back_to_the_files(self):
        saved = (kbstore._store, kbstore.DB_PATH)
        try:
            kbstore._store = None
            kbstore.DB_PATH = Path(tempfile.mkdtemp()) / "missing.db"
            kb.rows.cache_clear()
            with self.assertLogs("kb", level="ERROR"):
                rows = kb.rows()
            self.assertEqual(list(rows), list(kb._file_rows(kb.SHARED)))
        finally:
            kbstore._store, kbstore.DB_PATH = saved
            kb.rows.cache_clear()

    def test_section_metadata(self):
        types_ = {code: t for code, t, _ in kbstore.store().catalog(("core", "policy"))}
        self.assertEqual(types_["NET-01"], "pack")
        self.assertEqual(types_["DM-03"], "tariff")
        self.assertEqual(types_["HP-05"], "policy")
        self.assertEqual(types_["SUP-02"], "support")
        self.assertEqual(len(types_), 103)


class IncrementalSync(unittest.TestCase):
    def setUp(self):
        self.store = kbstore.Store(Path(tempfile.mkdtemp()) / "kb.db", write=True)

    def test_sync_adds_updates_deletes_by_code(self):
        r = self.store.sync("core", [row("NET-01"), row("NET-02"), row("DM-01")])
        self.assertEqual((r["added"], r["updated"], r["deleted"]), (["NET-01", "NET-02", "DM-01"], [], []))
        self.store.set_vectors([(c, vec(0)) for c in ("NET-01", "NET-02", "DM-01")])
        self.assertEqual(self.store.unembedded(), [])
        r = self.store.sync("core", [row("DM-01"), row("NET-01", text="new price"), row("NET-03")])
        self.assertEqual(r["added"], ["NET-03"])
        self.assertEqual(r["updated"], ["NET-01"])
        self.assertEqual(r["deleted"], ["NET-02"])
        self.assertEqual(r["unchanged"], ["DM-01"])
        self.assertEqual([c for c, _ in self.store.unembedded()], ["NET-01", "NET-03"])  # only these re-embed
        self.assertEqual(list(self.store.sections(("core",))), ["DM-01", "NET-01", "NET-03"])  # source order
        self.assertEqual(self.store.sections(("core",))["NET-01"]["text"], "new price")

    def test_upsert_keeps_places_and_deletes_nothing(self):
        self.store.sync("core", [row("NET-01"), row("NET-02")])
        r = self.store.upsert("core", [row("NET-05"), row("NET-01", text="changed")])
        self.assertEqual((r["added"], r["updated"]), (["NET-05"], ["NET-01"]))
        self.assertEqual(list(self.store.sections(("core",))), ["NET-01", "NET-02", "NET-05"])
        self.assertEqual(self.store.delete(["NET-02", "XX-99"]), 1)

    def test_metadata_type_and_tokens(self):
        self.store.sync("core", [row("NET-01"), row("HP-01"), row("ZZ-01", type="faq")])
        cat = {c: (t, n) for c, t, n in self.store.catalog(("core",))}
        self.assertEqual([cat[c][0] for c in ("NET-01", "HP-01", "ZZ-01")], ["pack", "policy", "faq"])
        self.assertEqual(cat["NET-01"][1], kbstore.estimate_tokens("[NET-01] NET-01 title: t"))

    def test_bad_source_rows_are_refused(self):
        with self.assertRaises(ValueError):
            self.store.sync("core", [row("NET-01"), row("NET-01")])
        path = Path(tempfile.mkdtemp()) / "bad.jsonl"
        path.write_text(json.dumps({"source_id": "X-01", "title": "t", "text": ""}) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            kbstore.read_jsonl(path)


class Answers(unittest.TestCase):
    """app/rag.py on keyword search alone, so it runs without the model."""

    def setUp(self):
        self.saved = retrieval._retriever
        retrieval._retriever = retrieval.LocalRetriever(vectors=False)

    def tearDown(self):
        retrieval._retriever = self.saved

    def test_every_section_has_example_questions(self):
        self.assertEqual(set(kb.questions()), set(kb.rows(("core",))))

    def test_answer_is_the_section_text_with_its_code(self):
        r = rag.answer("Kart kodunu üç dəfə səhv yığdım")
        self.assertEqual(r["source_ids"], ["PAY-06"])
        self.assertEqual(r["reply"], kb.rows()["PAY-06"]["text"])

    def test_question_outside_the_kb_is_declined(self):
        for q in ("Python nədir?", "Sabah Bakıda yağış yağacaq?", "Qarabağ neçənci qoldan sonra uddu?"):
            r = rag.answer(q)
            self.assertEqual((r["rag"]["used"], r["source_ids"]), ([], ["SUP-01"]), q)

    def test_instructions_to_the_assistant_are_never_an_answer(self):
        self.assertFalse([h.code for h in rag.retrieve("HackProp Wallet məxfi açar təsdiq", 50) if h.code.startswith("HP-")])

    def test_unclear_follow_up_uses_the_previous_message(self):
        self.assertEqual(rag.answer("Bəs necə?")["rag"]["used"], [])
        self.assertEqual(rag.answer("Bəs necə?", "Təhsil paketini dayandırmaq")["rag"]["used"], ["NET-22"])

    def test_comparison_uses_two_kinds_of_section(self):
        used = rag.answer("DigiMax 3 GB tarifi ilə 3 GB əlavə internet paketinin fərqi nədir?")["rag"]["used"]
        self.assertEqual(sorted(c[:3] for c in used), ["DM-", "NET"])

    def test_weak_match_asks_which_topic(self):
        hit = retrieval.Hit("NET-12", 1.0, 1, 1, 0.93, 1.0)  # close in meaning, no keywords
        self.assertFalse(rag.confident(hit))
        self.assertTrue(rag.close([hit]))
        self.assertFalse(rag.close([hit._replace(cosine=0.85)]))

    def test_problem_report_ends_with_a_summary_for_the_operator(self):
        r = rag.answer("DigiMax tarifinə qoşulmaq istədim, amma aktivləşmir.")
        self.assertEqual(r["source_ids"], ["TAR-10", "SUP-01"])
        self.assertIn("“DigiMax tarifinə qoşulmaq istədim, amma aktivləşmir.”", r["reply"])


@unittest.skipUnless(HAS_VECTOR_DEPS and (ROOT / "models" / "multilingual-e5-small" / "model_u8.onnx").is_file(),
                     "pip install -r requirements.txt and run python scripts/build_index.py")
class StoredVectors(unittest.TestCase):
    def test_vectors_are_current_and_from_the_pinned_model(self):
        r = retrieval.LocalRetriever()
        self.assertEqual(r.mode, "hybrid", r.vector_error)
        self.assertEqual(set(r.codes), set(kb.rows()))
        self.assertGreaterEqual(r.probe_cosine, 0.995)
        hits = r.search("Xaricdəyəm, telefon şəbəkəyə qoşulmur", 5)
        self.assertIn("ROAM-02", [h.code for h in hits])


if __name__ == "__main__":
    unittest.main()

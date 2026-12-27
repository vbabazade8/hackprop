# HackProp assistant: local RAG edition

**Live demo: [hackprop-mauve.vercel.app](https://hackprop-mauve.vercel.app/)**

A chat assistant in Azerbaijani for prepaid mobile subscribers. It answers questions about tariffs, balance, blocked lines and roaming from a knowledge base, and buys an internet pack on a test account after a clear "yes".

**No LLM, no API keys, no cost per message.** Retrieval runs on the CPU with a small open embedding model, and answers are taken word for word from the knowledge base.

> Built on our team's HackProp 2026 hackathon project, which used a paid LLM for every message. This edition replaces it with local retrieval and rules.

## How it works

```
message
  -> mask card numbers, PINs and codes          app/redact.py
  -> read the account                           app/hp.py
  -> what does the subscriber want? (rules)     app/decide.py, app/intents.py
       buy / yes / no   -> eligibility, payment split, offer, consent, activation   app/engine.py, app/consent.py
       a question       -> RAG                  app/rag.py
```

The RAG part:

1. **Retrieve.** 95 sections are ranked twice: by meaning (`multilingual-e5-small`, int8, ONNX) and by keywords (BM25 with Azerbaijani normalisation). Reciprocal rank fusion merges the two lists.
2. **Match everyday language.** The sections are written formally, people are not. Each section also has a few example questions (`data/questions.json`) that are searched but never shown.
3. **Check confidence.** Meaning and keywords must both be close enough. If only one is, the bot asks which of the top three topics was meant; if neither is, it says it does not know.
4. **Answer.** The reply is the text of the section plus its code as the source. Prices and codes cannot be invented, because nothing is generated. The trade-off: replies sound like the source text, not like a person.

The chat has a topic (`app/topic.py`): "tell me more", "I only want information" or "how do I stop it?" are answered from the section the chat is about, and a new subject ("how much is a dollar?") is not.

The "Necə qərar verdim?" panel under each answer shows the retrieved sections, their ranks and every payment check.

Money never depends on search: an offer needs a separate "yes" in the next message, a question is never a yes, and a repeated request never pays twice.

## Results

`python scripts/retrieval_eval.py`, 40 test questions (32 with an answer in the knowledge base, 8 without):

| Ranking | right section first | in the top 3 | MRR |
|---|---|---|---|
| BM25 | 59% | 81% | 0.72 |
| Vectors | 72% | 88% | 0.82 |
| **Hybrid** | **81%** | **100%** | **0.90** |

- Final answers: 22 of 32 right, 5 asked back with the right topic listed, 5 from a wrong section. 7 of the 8 questions without an answer were not answered.
- Search takes about 10 ms per question. The app needs about 340 MB of memory at peak.
- Purchase flow and dialogue: 90 of 90 regression scenarios (`scripts/scenarios.py`).

Limits of these numbers: the set is small, and the same author wrote the test questions and the example questions. Thresholds were chosen on a separate set of 30 questions, but the test set was run several times during development. The regression scenarios were used to fix the rules, so 90 of 90 is a regression check, not an accuracy estimate.

## Run it

Python 3.13:

```
pip install -r requirements.txt
python scripts/build_index.py
python run.py
```

With [uv](https://docs.astral.sh/uv/) and no Python installed (Windows):

```
uv venv --python 3.13 .venv
uv pip install -r requirements.txt
.venv\Scripts\python.exe scripts/build_index.py
.venv\Scripts\python.exe run.py
```

Open http://127.0.0.1:8000. `scripts/build_index.py` downloads the embedding model once (about 470 MB, checked by SHA-256, shrunk to about 120 MB). Without it the app still works, on keyword search only.

Tests: `python -m unittest discover -s tests` (no model or network needed). Benchmark: `python scripts/retrieval_eval.py --misses`. Docker: `docker build -t hackprop . && docker run -p 8080:8080 hackprop`.

Vercel: import the repository, no settings needed. `index.py` runs the chat and the account simulator in one process, `scripts/vercel_build.py` fetches the model at build time. Vercel keeps no files between runs, so the browser carries a signed copy of its own session (`app/snapshot.py`) and a chat continues on any instance.

To change the knowledge base, edit `data/kb/*.jsonl` and run `python scripts/build_index.py`; only changed sections are embedded again.

## Team and credits

The original hackathon project: Emil (backend, LLM integration, purchase logic), Vahid (frontend), Ismayil (frontend and presentation). The local RAG edition was made afterwards with Claude Code.

- The knowledge base (`data/kb`) and the account simulator (`sim/`) come from the HackProp organizers' kit; the BM25 search in `app/kb.py` is adapted from its `starter.py`.
- `intfloat/multilingual-e5-small` (MIT), ONNX Runtime, FastAPI, Uvicorn, Pydantic, httpx, NumPy, SentencePiece. Geist font (SIL Open Font License).

This is a demo with a simulated account. It is not an Azercell product and no real money is involved.

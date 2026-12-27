"""Local embedding model for the KB store's vectors (needs requirements.txt).

Imported only by app/retrieval.py and the ingestion script; without these packages the search uses keywords only.

- Model: intfloat/multilingual-e5-small (MIT license, 384 dimensions, trained on about 100 languages including
  Azerbaijani), run locally on CPU with onnxruntime. No embedding API: no text leaves the server. The fp32 ONNX
  export and the SentencePiece tokenizer come from one pinned Hugging Face revision, checked by SHA-256; the
  model is then quantized to int8 (dynamic, unsigned weights and activations, so the integer kernels give the
  same result on ARM and on x86 with or without VNNI). In memory: about 350 MB instead of about 1.4 GB for fp32
  with the Hugging Face tokenizer; a query embeds in about 5 ms.
- Vectors live in the KB store (app/kbstore.py), one per section, with the model name, revision and a probe
  vector in its metadata, so a server with another model refuses them instead of searching garbage.
"""
import hashlib
import logging
import os
from pathlib import Path

import numpy as np

from .config import ROOT

log = logging.getLogger("vectors")

MODEL_REPO = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_FILES = {  # file in the repo -> SHA-256
    "onnx/model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
    "onnx/sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
}
MODEL_DIR = Path(os.getenv("EMBED_MODEL_DIR", str(ROOT / "models" / "multilingual-e5-small")))
QUANTIZED = "model_u8.onnx"
TOKENIZER = "sentencepiece.bpe.model"
MAX_TOKENS = 512
# Embedded at build time and again at load: the model in use must give the same vector as the one that made the
# stored vectors (catches a different model or a broken quantization, tolerates float noise between CPUs).
PROBE = "Tarifimi dəyişmədən 28 günə 3 GB internet istəyirəm."
PROBE_MIN_COSINE = 0.995


# ---------------- model files ----------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_model(dest: Path = MODEL_DIR, keep_fp32: bool = False) -> Path:
    """Download the pinned files (if missing) and write the int8 model. Needs the `onnx` package; runs once,
    at build time. The fp32 file (470 MB) is deleted afterwards unless keep_fp32."""
    if (dest / QUANTIZED).is_file() and (dest / TOKENIZER).is_file():
        return dest
    import httpx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    dest.mkdir(parents=True, exist_ok=True)
    for name, digest in MODEL_FILES.items():
        path = dest / Path(name).name
        if path.is_file() and _sha256(path) == digest:
            continue
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{name}"
        tmp = path.with_suffix(path.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        if _sha256(tmp) != digest:
            tmp.unlink()
            raise RuntimeError(f"checksum mismatch for {name}")
        tmp.replace(path)
        log.info("downloaded %s", name)
    tmp = dest / (QUANTIZED + ".part")
    quantize_dynamic(str(dest / "model.onnx"), str(tmp), weight_type=QuantType.QUInt8)
    tmp.replace(dest / QUANTIZED)
    if not keep_fp32:
        (dest / "model.onnx").unlink()
    return dest


# ---------------- embedding ----------------

class Embedder:
    """multilingual-e5-small: 'query: ' / 'passage: ' prefixes, mean pooling, L2 normalisation."""

    def __init__(self, model_dir: Path = MODEL_DIR, threads: int = int(os.getenv("EMBED_THREADS", "1"))):
        import onnxruntime as ort
        import sentencepiece as spm

        # XLM-R ids: <s>=0, <pad>=1, </s>=2, <unk>=3, other pieces = SentencePiece id + 1. Gives the same ids as
        # the repo's tokenizer.json (checked on the whole KB), with a fraction of its memory.
        self.sp = spm.SentencePieceProcessor(model_file=str(model_dir / TOKENIZER))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_dir / QUANTIZED), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def ids(self, text: str) -> list:
        return [0] + [i + 1 if i else 3 for i in self.sp.encode(text)][:MAX_TOKENS - 2] + [2]

    def encode(self, texts: list, kind: str) -> np.ndarray:
        """One text per run (no padding), so a long text does not slow down short ones."""
        out = []
        for t in texts:
            ids = np.array([self.ids(f"{kind}: {t}")], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            vec = self.sess.run(None, feed)[0][0].mean(0)  # last_hidden_state [1, tokens, 384] -> mean pooling
            out.append(vec / np.linalg.norm(vec))
        return np.array(out, dtype=np.float32)


def embed_store(store, embedder: "Embedder", everything: bool = False) -> int:
    """Embed the store's sections that have no current vector (all of them if everything, or if the stored
    vectors came from another model) and record the model in the store. Returns how many were embedded."""
    meta = {"model": MODEL_REPO, "revision": MODEL_REVISION, "files": MODEL_FILES, "quantization": "dynamic u8/u8",
            "dim": 384}
    old = store.meta("embedding") or {}
    if everything or any(old.get(k) != v for k, v in meta.items()):
        store.clear_vectors()
    todo = store.unembedded()
    for i in range(0, len(todo), 64):
        chunk = todo[i:i + 64]
        vecs = embedder.encode([text for _, text in chunk], "passage")
        store.set_vectors((code, v.astype(np.float32).tobytes()) for (code, _), v in zip(chunk, vecs))
    meta["probe"] = [round(float(x), 7) for x in embedder.encode([PROBE], "query")[0]]
    store.set_meta("embedding", meta)
    return len(todo)

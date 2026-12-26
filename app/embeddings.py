"""Sentence embeddings with all-MiniLM-L6-v2, run locally on the CPU with ONNX Runtime.

Documents are never sent to an outside embedding service.
"""
import threading
import urllib.request

import numpy as np

from . import config

REPO = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main"
FILES = {"model.onnx": f"{REPO}/onnx/model_quantized.onnx", "tokenizer.json": f"{REPO}/tokenizer.json"}
_lock = threading.Lock()
_loaded = None


def _load():
    global _loaded
    with _lock:
        if _loaded is None:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            folder = config.DATA_DIR / "model"
            folder.mkdir(parents=True, exist_ok=True)
            for name, url in FILES.items():
                target = folder / name
                if not target.exists():
                    partial = target.with_suffix(".part")
                    urllib.request.urlretrieve(url, partial)
                    partial.rename(target)
            tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
            tokenizer.enable_truncation(256)
            tokenizer.enable_padding()
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.enable_cpu_mem_arena = False
            session = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
            _loaded = tokenizer, session
    return _loaded


def embed(texts: list[str], batch: int = 8) -> list[list[float]]:
    tokenizer, session = _load()
    out = []
    for start in range(0, len(texts), batch):
        encoded = tokenizer.encode_batch(texts[start : start + batch])
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        hidden = session.run(
            None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        )[0]
        weights = mask[..., None].astype(np.float32)
        vectors = (hidden * weights).sum(1) / weights.sum(1)
        out.extend((vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).tolist())
    return out

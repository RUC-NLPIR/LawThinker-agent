import json
import os
import threading
from typing import List, Optional, Tuple
import numpy as np

# Configurable root directory for case retrieval corpus & FAISS indices
CASE_KB_ROOT = os.environ.get("CASE_KB_ROOT", "./src/data/knowledge/case")
MODEL_PATH = os.environ.get("SAILER_MODEL_PATH", "CSITFun/SAILER_zh")

MINSHI_CORPUS_PATH = os.path.join(CASE_KB_ROOT, "minshi.jsonl")
MINSHI_INDEX_PATH = os.path.join(CASE_KB_ROOT, "minshi.faiss")
MINSHI_META_PATH = os.path.join(CASE_KB_ROOT, "minshi.meta.jsonl")

XINGSHI_CORPUS_PATH = os.path.join(CASE_KB_ROOT, "xingshi.jsonl")
XINGSHI_INDEX_PATH = os.path.join(CASE_KB_ROOT, "xingshi.faiss")
XINGSHI_META_PATH = os.path.join(CASE_KB_ROOT, "xingshi.meta.jsonl")

EMBED_DIM = int(os.environ.get("CASE_EMBED_DIM", "768"))

_tokenizer = None
_model = None
_INDEX_CACHE = {}
_META_CACHE = {}
_INDEX_LOCK = threading.Lock()


def _ensure_model():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        from transformers import AutoModel, AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        _model = AutoModel.from_pretrained(MODEL_PATH)
        _model.eval()
    return _tokenizer, _model


def _l2_normalize(x: np.ndarray, axis: int = 1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, ord=2, axis=axis, keepdims=True)
    norm = np.maximum(norm, eps)
    return x / norm


def encode_texts(texts: List[str], max_length: int = 512) -> np.ndarray:
    import torch
    tokenizer, model = _ensure_model()
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    emb = outputs.last_hidden_state[:, 0, :].cpu().numpy().astype("float32")
    return _l2_normalize(emb, axis=1)


def _iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def build_and_save_index(
    corpus_path: str,
    index_path: str,
    meta_path: str,
    batch_size: int = 64,
    embed_dim: Optional[int] = None,
) -> Tuple[object, int]:
    import faiss
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    index = None
    total = 0

    with open(meta_path, "w", encoding="utf-8") as fout:
        batch_texts, batch_meta = [], []

        for doc in _iter_jsonl(corpus_path):
            case_name = doc.get("case_name", "")
            content = doc.get("content", "")
            text = f"{case_name}\n{content}".strip()
            if not text:
                continue

            batch_texts.append(text)
            batch_meta.append({"case_name": case_name, "content": content})

            if len(batch_texts) >= batch_size:
                vecs = encode_texts(batch_texts)
                if index is None:
                    index = faiss.IndexFlatIP(embed_dim or vecs.shape[1])
                index.add(vecs)
                for m in batch_meta:
                    fout.write(json.dumps(m, ensure_ascii=False) + "\n")
                total += len(batch_texts)
                batch_texts, batch_meta = [], []

        if batch_texts:
            vecs = encode_texts(batch_texts)
            if index is None:
                index = faiss.IndexFlatIP(embed_dim or vecs.shape[1])
            index.add(vecs)
            for m in batch_meta:
                fout.write(json.dumps(m, ensure_ascii=False) + "\n")
            total += len(batch_texts)

    if index is None:
        index = faiss.IndexFlatIP(embed_dim or EMBED_DIM)
    faiss.write_index(index, index_path)
    print(f"Saved FAISS index: {index_path} (documents={total})")
    print(f"Saved metadata: {meta_path}")
    return index, total


def load_index_and_meta(index_path: str, meta_path: str):
    import faiss
    index = faiss.read_index(index_path)
    meta = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    meta.append(json.loads(line))
                except Exception:
                    continue
    return index, meta


def _ensure_index(index_path: str, meta_path: str):
    key = index_path
    if key in _INDEX_CACHE and key in _META_CACHE:
        return _INDEX_CACHE[key], _META_CACHE[key]

    with _INDEX_LOCK:
        if key in _INDEX_CACHE and key in _META_CACHE:
            return _INDEX_CACHE[key], _META_CACHE[key]

        if not (os.path.exists(index_path) and os.path.exists(meta_path)):
            corpus_path = MINSHI_CORPUS_PATH if "minshi" in index_path else XINGSHI_CORPUS_PATH
            if not os.path.exists(corpus_path):
                raise FileNotFoundError(
                    f"Case index not found at {index_path} and corpus {corpus_path} is absent. "
                    "Run `python scripts/build_case_index.py --help` to build the case retrieval index."
                )
            build_and_save_index(corpus_path, index_path, meta_path)

        index, meta = load_index_and_meta(index_path, meta_path)
        _INDEX_CACHE[key] = index
        _META_CACHE[key] = meta
        return index, meta


def case_retrieval(case_type: str, query: str) -> str:
    """Retrieve top-3 similar civil or criminal precedent cases."""
    if case_type == "民事案件":
        idx_p, meta_p = MINSHI_INDEX_PATH, MINSHI_META_PATH
    elif case_type == "刑事案件":
        idx_p, meta_p = XINGSHI_INDEX_PATH, XINGSHI_META_PATH
    else:
        return "检索的类型错误，正确类型为：民事案件 或 刑事案件。"

    try:
        index, meta = _ensure_index(idx_p, meta_p)
    except FileNotFoundError as e:
        return f"类案索引尚未构建（{e}）。请参考 README 使用 scripts/build_case_index.py 构建索引。"

    if index.ntotal == 0:
        return "索引为空。"

    vec = encode_texts([query])
    k = min(3, index.ntotal)
    _, indices = index.search(vec, k)

    lines = ["检索得到的三个类案分别是："]
    for rank, idx in enumerate(indices[0], 1):
        item = meta[idx]
        lines.append(f"{rank}. {item['case_name']}\n{item['content']}")
    return "\n".join(lines)

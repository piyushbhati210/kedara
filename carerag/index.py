"""Ingestion step 3 + retrieval: embed chunks into a FAISS index and search it.

* Dense:  fastembed (ONNX, CPU, no PyTorch) -> L2-normalised vectors -> FAISS IndexFlatIP
          (exact cosine search; the corpus is ~1k chunks so approximate indexes buy nothing).
* Sparse: BM25 over a simple lowercase tokenisation, rebuilt in memory at load time (<1 s).
* Hybrid: Reciprocal Rank Fusion (RRF) of the dense and BM25 rankings. RRF only uses ranks, so
          it needs no score calibration between cosine similarities and BM25 scores.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from functools import lru_cache

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import chunk_corpus, embedding_text
from .config import INDEX_DIR, MODEL_CACHE, RagConfig
from .ingest import load_docs

RRF_K = 60          # standard RRF constant
CANDIDATES = 30     # how deep each ranking goes before fusion

_STOP = set("""a an the of to in on for and or is are was were be been by with as at from that this
these those it its into than then there their them they he she his her you your we our i me my do does
did can could should would will shall may might what which who whom how when where why not no""".split())
_TOKEN = re.compile(r"[a-z0-9₹]+")


def _normalise(token: str) -> str:
    """Very light stemming so "medicine" matches "medicines" and "pension" matches "pensions".
    Only plural endings; anything smarter (Porter etc.) mangles scheme names and acronyms."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_normalise(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@lru_cache(maxsize=4)
def get_embedder(model_name: str):
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=model_name, cache_dir=str(MODEL_CACHE))


def _embed(model_name: str, texts: list[str], is_query: bool = False) -> np.ndarray:
    model = get_embedder(model_name)
    if is_query and "bge" in model_name.lower():
        # BGE models expect this instruction prefix on queries (not on passages).
        texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
    vecs = np.asarray(list(model.embed(texts, batch_size=32)), dtype="float32")
    faiss.normalize_L2(vecs)
    return vecs


def build_index(cfg: RagConfig, docs: list[dict] | None = None) -> dict:
    """Chunk the corpus with cfg's chunking params, embed, and save to data/index/<index_key>/."""
    docs = docs or load_docs()
    chunks = chunk_corpus(docs, cfg.chunk_words, cfg.overlap_words)
    t0 = time.perf_counter()
    vecs = _embed(cfg.embed_model, [embedding_text(c) for c in chunks])
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    out = INDEX_DIR / cfg.index_key
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "faiss.index"))
    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    meta = {"embed_model": cfg.embed_model, "chunk_words": cfg.chunk_words,
            "overlap_words": cfg.overlap_words, "n_chunks": len(chunks), "n_docs": len(docs),
            "dim": int(vecs.shape[1]), "embed_seconds": round(time.perf_counter() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    Retriever.load.cache_clear()
    return meta


@dataclass
class Hit:
    chunk: dict
    score: float          # fused score used for ranking
    dense_sim: float      # cosine similarity of the chunk to the query (used for refusal gating)


class Retriever:
    def __init__(self, cfg: RagConfig, chunks: list[dict], index: faiss.Index):
        self.cfg = cfg
        self.chunks = chunks
        self.index = index
        self.bm25 = BM25Okapi([tokenize(embedding_text(c)) for c in chunks])

    @classmethod
    @lru_cache(maxsize=8)
    def load(cls, cfg: RagConfig) -> "Retriever":
        folder = INDEX_DIR / cfg.index_key
        if not (folder / "faiss.index").exists():
            print(f"[index] building missing index {cfg.index_key} ...")
            build_index(cfg)
        chunks = [json.loads(line) for line in open(folder / "chunks.jsonl", encoding="utf-8")]
        return cls(cfg, chunks, faiss.read_index(str(folder / "faiss.index")))

    def _dense(self, query: str, depth: int) -> tuple[list[int], np.ndarray]:
        q = _embed(self.cfg.embed_model, [query], is_query=True)
        sims, ids = self.index.search(q, depth)
        return [int(i) for i in ids[0] if i >= 0], q[0]

    def _sparse(self, query: str, depth: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:depth]
        return [int(i) for i in order if scores[i] > 0]

    def search(self, query: str, k: int | None = None, mode: str | None = None) -> list[Hit]:
        k = k or self.cfg.top_k
        mode = mode or self.cfg.mode
        dense_ids, qvec = self._dense(query, CANDIDATES)
        if mode == "dense":
            ranked = [(i, 1.0 / (r + 1)) for r, i in enumerate(dense_ids)]
        elif mode == "bm25":
            ranked = [(i, 1.0 / (r + 1)) for r, i in enumerate(self._sparse(query, CANDIDATES))]
        elif mode == "hybrid":
            fused: dict[int, float] = {}
            for ranking in (dense_ids, self._sparse(query, CANDIDATES)):
                for r, i in enumerate(ranking):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
            ranked = sorted(fused.items(), key=lambda x: -x[1])
        else:
            raise ValueError(f"unknown mode {mode}")
        hits = []
        for i, score in ranked[:k]:
            sim = float(self.index.reconstruct(i) @ qvec)
            hits.append(Hit(chunk=self.chunks[i], score=score, dense_sim=sim))
        return hits

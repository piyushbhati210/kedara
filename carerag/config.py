"""Central configuration: paths and the retrieval configurations used in the experiment."""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SOURCES_CSV = DATA / "sources.csv"
RAW_DIR = DATA / "raw"          # raw HTML/PDF snapshots (gitignored, re-fetchable)
DOCS_DIR = DATA / "docs"        # cleaned, sectioned documents (committed -> reproducible offline)
INDEX_DIR = DATA / "index"      # chunks + FAISS index per configuration
RESULTS_DIR = ROOT / "results"
EVAL_SET = ROOT / "eval" / "questions.jsonl"
DEV_SET = ROOT / "eval" / "dev_questions.jsonl"
MODEL_CACHE = ROOT / ".cache" / "fastembed"   # embedding model weights (gitignored)

# Silence noisy-but-harmless Hugging Face Hub warnings on Windows.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

REFUSAL = "I don't know from these sources."


@dataclass(frozen=True)
class RagConfig:
    """One retrieval configuration. `name` doubles as the index folder name."""
    name: str
    chunk_words: int = 180          # target chunk size (words)
    overlap_words: int = 40         # carried-over context between consecutive chunks
    embed_model: str = "BAAI/bge-small-en-v1.5"
    mode: str = "hybrid"            # "dense" | "bm25" | "hybrid"
    top_k: int = 5

    @property
    def index_key(self) -> str:
        """Configurations that differ only in search mode share one index."""
        model = self.embed_model.split("/")[-1]
        return f"{model}__c{self.chunk_words}_o{self.overlap_words}"

    def to_dict(self) -> dict:
        return asdict(self)


# The default configuration served by the app and the CLI.
DEFAULT = RagConfig(name="hybrid_c180")

# Configurations compared in the experiment (retrieval metrics run on all of them;
# the full answer-quality evaluation runs on the baseline and the default).
EXPERIMENT_CONFIGS = [
    RagConfig(name="dense_c180", mode="dense"),
    RagConfig(name="bm25_c180", mode="bm25"),
    RagConfig(name="hybrid_c180", mode="hybrid"),
    RagConfig(name="dense_c400", mode="dense", chunk_words=400, overlap_words=60),
    RagConfig(name="hybrid_c400", mode="hybrid", chunk_words=400, overlap_words=60),
    RagConfig(name="dense_c180_multilingual", mode="dense",
              embed_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
    RagConfig(name="hybrid_c180_multilingual", mode="hybrid",
              embed_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
]
BASELINE = EXPERIMENT_CONFIGS[0]


def get_config(name: str) -> RagConfig:
    for cfg in EXPERIMENT_CONFIGS:
        if cfg.name == name:
            return cfg
    raise KeyError(f"Unknown config '{name}'. Options: {[c.name for c in EXPERIMENT_CONFIGS]}")

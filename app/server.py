"""FastAPI app: JSON API + a single-page dashboard (app/static/index.html).

Endpoints
  POST /api/ask        {"question": "...", "config": "hybrid_c180"?} -> answer with citations
  GET  /api/meta       backend, configs, corpus statistics and source list
  GET  /api/results    evaluation results (results/*.json) for the Evaluation tab
"""
from __future__ import annotations

import csv
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from carerag.config import (DEFAULT, EXPERIMENT_CONFIGS, RESULTS_DIR, ROOT, SOURCES_CSV,
                            get_config)
from carerag.index import Retriever
from carerag.llm import get_llm
from carerag.rag import answer

STATIC = ROOT / "app" / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the index and run one query so the embedding model is warm before the first user.
    Retriever.load(DEFAULT).search("warm up", k=1)
    yield


app = FastAPI(title="Ask-a-Care-Resource", version="0.1", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    config: str | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    try:
        cfg = get_config(req.config) if req.config else DEFAULT
    except KeyError as exc:
        raise HTTPException(400, str(exc))
    try:
        return answer(req.question.strip(), cfg, get_llm())
    except Exception as exc:  # LLM/network failure: surface it instead of a bare 500
        raise HTTPException(502, f"Answering failed: {exc.__class__.__name__}: {exc}")


@app.get("/api/meta")
def meta() -> dict:
    with open(SOURCES_CSV, encoding="utf-8") as f:
        sources = list(csv.DictReader(f))
    retriever = Retriever.load(DEFAULT)
    llm = get_llm()
    return {
        "backend": f"{llm.name}:{llm.model}",
        "default_config": DEFAULT.name,
        "configs": [c.name for c in EXPERIMENT_CONFIGS],
        "n_sources": len(sources),
        "n_chunks": len(retriever.chunks),
        "sources": sources,
    }


@app.get("/api/results")
def results() -> dict:
    out: dict = {"retrieval": None, "answers": {}}
    retrieval = RESULTS_DIR / "retrieval.json"
    if retrieval.exists():
        data = json.loads(retrieval.read_text(encoding="utf-8"))
        out["retrieval"] = {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in data.items()}
    for path in sorted(RESULTS_DIR.glob("answers_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        out["answers"][data["config"]["name"]] = {
            "backend": data["backend"], "summary": data["summary"],
            "rows": [{k: r.get(k) for k in ("id", "category", "lang", "question", "answer", "refused",
                                            "correct", "cited_docs", "expected_sources")}
                     for r in data["rows"]]}
    return out

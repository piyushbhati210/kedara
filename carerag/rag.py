"""Answering with citations and an explicit "I don't know".

Refusal has two layers:
  1. Retrieval gate (cheap, before the LLM): if even the best retrieved chunk is only weakly
     similar to the question, refuse without generating. Used by default only for the
     extractive backend: with an LLM, the gate-off ablation removed every false refusal and
     the LLM still refused all unanswerable test questions.
  2. Prompted refusal: the LLM is told to answer only from the numbered sources and to reply
     with the exact refusal sentence otherwise.
After generation, citations are parsed and validated. An answer that cites nothing (or only
non-existent source numbers) is not trusted and becomes a refusal: in a care setting an
unsupported answer is worse than no answer.
"""
from __future__ import annotations

import re
import time

from .config import DEFAULT, REFUSAL, RagConfig
from .index import Retriever, tokenize
from .llm import LLM, get_llm

# Minimum cosine similarity of the best chunk, per embedding model. Calibrated on the separate
# dev set (eval/dev_questions.jsonl, `python -m carerag calibrate`), never on the test questions.
# The gate is deliberately conservative: it should only catch clearly off-topic questions
# (informal/Hinglish phrasing scores lower than clean English), so it sits ~0.1 below the
# lowest answerable dev question. On-topic-but-unanswerable questions are left to the LLM.
#   bge-small:      answerable dev min 0.697, unanswerable dev max 0.623 -> 0.60
#   multilingual:   answerable dev min 0.538, unanswerable dev max 0.604 (overlap) -> 0.45
GATE = {"BAAI/bge-small-en-v1.5": 0.60,
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 0.45}

SYSTEM_PROMPT = f"""You are a care-resource assistant for Indian families looking after an ageing parent.
You answer questions about government schemes, pensions, health cover, helplines and laws for senior citizens.

Rules:
1. Use ONLY the numbered sources provided. Never use outside knowledge, even if you know the answer.
2. Put a citation like [1] or [2][3] after every sentence that states a fact, using the source numbers.
3. If the sources do not contain the answer, reply with exactly: {REFUSAL}
   Do not guess, do not give general advice, and do not add anything else in that case.
4. If the sources answer only part of the question, answer that part and say clearly what the sources do not cover.
5. Be brief and practical: at most 5 short sentences or bullets, plain English, no preamble.
   The user may write informally or in Hinglish; always answer in simple English.
6. Amounts, limits and counts can change over time: state them as given in the source."""


def build_prompt(question: str, hits) -> str:
    blocks = []
    for n, h in enumerate(hits, start=1):
        c = h.chunk
        blocks.append(f"[{n}] {c['title']} - {c['section']}\n{c['text']}")
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def parse_citations(answer: str, n_sources: int) -> list[int]:
    nums: list[int] = []
    for group in _CITE.findall(answer):
        for x in group.split(","):
            n = int(x)
            if 1 <= n <= n_sources and n not in nums:
                nums.append(n)
    return nums


_REFUSAL_LINE = re.compile(r"\s*I (?:don['’]t|do not) know from these sources\.?", re.IGNORECASE)


def is_refusal(answer: str) -> bool:
    norm = answer.lower().replace("’", "'")
    return "i don't know from these sources" in norm or "i do not know from these sources" in norm


def extractive_answer(question: str, hits) -> str:
    """LLM-free fallback: the 2-3 sentences from the top chunks that best overlap the question."""
    q = set(tokenize(question))
    scored = []
    for n, h in enumerate(hits[:3], start=1):
        for sent in re.split(r"(?<=[.!?])\s+|\n", h.chunk["text"]):
            words = sent.split()
            if 6 <= len(words) <= 60:
                overlap = len(q & set(tokenize(sent)))
                scored.append((overlap / (len(q) or 1), n, sent.strip()))
    scored.sort(key=lambda x: -x[0])
    best = [s for s in scored[:3] if s[0] > 0]
    if not best:
        return REFUSAL
    return " ".join(f"{sent} [{n}]" for _, n, sent in best)


def answer(question: str, cfg: RagConfig = DEFAULT, llm: LLM | None = None,
           use_gate: bool | None = None) -> dict:
    llm = llm or get_llm()
    retriever = Retriever.load(cfg)

    t0 = time.perf_counter()
    hits = retriever.search(question, cfg.top_k)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    best_sim = max((h.dense_sim for h in hits), default=0.0)
    if use_gate is None:
        # The gate is the only refusal mechanism the extractive backend has. With an LLM the
        # ablation showed it only caused false refusals (results/RESULTS.md), so it is off.
        use_gate = llm.name == "extractive"
    gated = use_gate and best_sim < GATE.get(cfg.embed_model, 0.0)

    t1 = time.perf_counter()
    if gated:
        raw = REFUSAL
    elif llm.name == "extractive":
        raw = extractive_answer(question, hits)
    else:
        raw = llm.complete(SYSTEM_PROMPT, build_prompt(question, hits))
    generation_ms = (time.perf_counter() - t1) * 1000

    cited = parse_citations(raw, len(hits))
    refused = is_refusal(raw)
    if refused and cited:
        # The model gave a cited partial answer and then appended the refusal sentence
        # (rule 4 vs rule 3 of the prompt). Keep the cited part; drop the contradictory line.
        raw = _REFUSAL_LINE.sub("", raw).strip()
        refused = is_refusal(raw)
    uncited = not refused and not cited
    final = REFUSAL if (refused or uncited) else raw

    return {
        "question": question,
        "answer": final,
        "raw_answer": raw,
        "refused": refused or uncited,
        "refusal_reason": ("retrieval_gate" if gated else "llm" if refused
                           else "no_valid_citation" if uncited else None),
        "citations": [] if (refused or uncited) else [
            {"n": n, **_public(hits[n - 1])} for n in cited],
        "retrieved": [{"rank": r, **_public(h)} for r, h in enumerate(hits, start=1)],
        "best_similarity": round(best_sim, 4),
        "latency_ms": {"retrieval": round(retrieval_ms, 1), "generation": round(generation_ms, 1)},
        "backend": f"{llm.name}:{llm.model}",
        "config": cfg.name,
    }


def _public(hit) -> dict:
    c = hit.chunk
    return {"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "title": c["title"],
            "section": c["section"], "url": c["url"], "text": c["text"],
            "similarity": round(hit.dense_sim, 4)}

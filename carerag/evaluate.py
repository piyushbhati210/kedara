"""Evaluation: retrieval quality, answer quality, refusal behaviour, latency.

How each metric is scored (all deterministic except the optional LLM judge):

Retrieval (answerable questions only; ranking is over documents, deduplicated by first
appearance in the chunk ranking, because the eval set labels expected *sources*):
  * Hit@k  - 1 if any expected source is among the top-k documents.
  * MRR    - 1 / rank of the first expected source (0 if not in top 10).

Answers:
  * Refusal accuracy  - share of unanswerable questions answered with the refusal sentence.
  * False refusals    - share of answerable questions that were refused.
  * Key-fact accuracy - an answer is correct if, for every `must_include` group, at least one
                        alternative string appears in it (case-insensitive). Refusals count as wrong.
  * Citation accuracy - share of answered (answerable) questions where at least one cited chunk
                        comes from an expected source.
  * Citation precision- share of all cited chunks that come from an expected source.
  * Faithfulness      - optional LLM judge: is every claim in the answer supported by the cited
                        chunks? (same local model as the generator, so it is a weak, biased judge;
                        we report it next to a manual review of the default configuration.)
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from .config import (BASELINE, DEFAULT, DEV_SET, EVAL_SET, EXPERIMENT_CONFIGS, RESULTS_DIR,
                     RagConfig)
from .index import Retriever
from .llm import LLM, get_judge, get_llm
from .rag import answer

KS = (1, 3, 5)


def load_questions(path: Path = EVAL_SET) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def _doc_ranking(hits) -> list[str]:
    seen: list[str] = []
    for h in hits:
        if h.chunk["doc_id"] not in seen:
            seen.append(h.chunk["doc_id"])
    return seen


def _pct(x: float) -> float:
    return round(100 * x, 1)


# ----------------------------------------------------------------------------- retrieval
def evaluate_retrieval(cfg: RagConfig, questions: list[dict]) -> dict:
    retriever = Retriever.load(cfg)
    rows, latencies = [], []
    for q in questions:
        t0 = time.perf_counter()
        hits = retriever.search(q["question"], k=20)
        latencies.append((time.perf_counter() - t0) * 1000)
        docs = _doc_ranking(hits)[:10]
        best_sim = max(h.dense_sim for h in hits[:cfg.top_k])
        row = {"id": q["id"], "category": q["category"], "lang": q["lang"],
               "answerable": bool(q["expected_sources"]), "top_docs": docs[:5],
               "best_sim": round(best_sim, 4)}
        if q["expected_sources"]:
            ranks = [i + 1 for i, d in enumerate(docs) if d in q["expected_sources"]]
            first = ranks[0] if ranks else None
            row.update({f"hit@{k}": int(first is not None and first <= k) for k in KS})
            row["rr"] = 1 / first if first else 0.0
        rows.append(row)

    def summarise(subset):
        if not subset:
            return {}
        out = {f"hit@{k}": _pct(statistics.mean(r[f"hit@{k}"] for r in subset)) for k in KS}
        out["mrr"] = round(statistics.mean(r["rr"] for r in subset), 3)
        out["n"] = len(subset)
        return out

    answerable = [r for r in rows if r["answerable"]]
    return {
        "config": cfg.to_dict(),
        "all": summarise(answerable),
        "factual": summarise([r for r in answerable if r["category"] == "factual"]),
        "stressed": summarise([r for r in answerable if r["category"] == "stressed"]),
        "hinglish": summarise([r for r in answerable if r["lang"] == "hinglish"]),
        "latency_ms_p50": round(statistics.median(latencies), 1),
        "rows": rows,
    }


# ----------------------------------------------------------------------------- answers
JUDGE_PROMPT = """You check whether an answer is supported by its sources.
Reply with one word: SUPPORTED if every factual claim in the answer is stated in the sources,
otherwise UNSUPPORTED."""


def judge_faithfulness(judge: LLM, result: dict) -> bool | None:
    if result["refused"] or judge.name == "extractive":
        return None
    sources = "\n\n".join(f"[{c['n']}] {c['text']}" for c in result["citations"])
    verdict = judge.complete(JUDGE_PROMPT, f"Sources:\n{sources}\n\nAnswer:\n{result['answer']}\n\nVerdict:",
                             max_tokens=5)
    return verdict.strip().upper().startswith("SUPPORTED")


def key_fact_score(text: str, must_include: list[list[str]]) -> float:
    if not must_include:
        return 0.0
    low = text.lower()
    hits = sum(any(alt.lower() in low for alt in group) for group in must_include)
    return hits / len(must_include)


def evaluate_answers(cfg: RagConfig, questions: list[dict], llm: LLM, judge: bool = True,
                     use_gate: bool = True) -> dict:
    judge_llm = get_judge(llm) if judge else None
    rows = []
    for q in questions:
        res = answer(q["question"], cfg, llm, use_gate=use_gate)
        expected = set(q["expected_sources"])
        cited_docs = [c["doc_id"] for c in res["citations"]]
        row = {"id": q["id"], "category": q["category"], "lang": q["lang"],
               "question": q["question"], "answerable": bool(expected),
               "answer": res["answer"], "raw_answer": res["raw_answer"],
               "refused": res["refused"], "refusal_reason": res["refusal_reason"],
               "cited_docs": cited_docs, "expected_sources": sorted(expected),
               "retrieved_docs": _doc_ranking_from_public(res["retrieved"]),
               "best_similarity": res["best_similarity"], "latency_ms": res["latency_ms"]}
        if expected:
            row["key_fact_score"] = 0.0 if res["refused"] else key_fact_score(res["answer"], q["must_include"])
            row["correct"] = row["key_fact_score"] == 1.0
            row["citation_ok"] = (not res["refused"]) and bool(expected & set(cited_docs))
            row["citation_precision"] = (sum(d in expected for d in cited_docs) / len(cited_docs)
                                         if cited_docs else None)
        else:
            row["correct"] = res["refused"]
        row["faithful"] = judge_faithfulness(judge_llm, res) if judge_llm else None
        rows.append(row)
        flag = "ok " if row["correct"] else "BAD"
        print(f"  [{flag}] {q['id']} {res['latency_ms']['generation']:>7.0f} ms  {res['answer'][:90]!r}")
    run_name = f"{cfg.name}_{'gate' if use_gate else 'nogate'}"
    return {"config": {**cfg.to_dict(), "name": run_name, "use_gate": use_gate},
            "backend": f"{llm.name}:{llm.model}",
            "judge": f"{judge_llm.name}:{judge_llm.model}" if judge_llm else None,
            "summary": summarise_answers(rows), "rows": rows}


def _doc_ranking_from_public(retrieved: list[dict]) -> list[str]:
    out: list[str] = []
    for r in retrieved:
        if r["doc_id"] not in out:
            out.append(r["doc_id"])
    return out


def summarise_answers(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["refused"]]
    precisions = [r["citation_precision"] for r in answered if r["citation_precision"] is not None]
    judged = [r["faithful"] for r in rows if r["faithful"] is not None]
    gen = [r["latency_ms"]["generation"] for r in rows]
    tot = [r["latency_ms"]["generation"] + r["latency_ms"]["retrieval"] for r in rows]

    def p95(xs):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]

    return {
        "n_answerable": len(ans), "n_unanswerable": len(unans),
        "refusal_accuracy": _pct(statistics.mean(r["refused"] for r in unans)) if unans else None,
        "false_refusal_rate": _pct(statistics.mean(r["refused"] for r in ans)) if ans else None,
        "key_fact_accuracy": _pct(statistics.mean(r["correct"] for r in ans)) if ans else None,
        "key_fact_accuracy_stressed": _pct(statistics.mean(
            r["correct"] for r in ans if r["category"] == "stressed")) if ans else None,
        "citation_accuracy": _pct(statistics.mean(r["citation_ok"] for r in answered)) if answered else None,
        "citation_precision": _pct(statistics.mean(precisions)) if precisions else None,
        "faithfulness_llm_judge": _pct(statistics.mean(judged)) if judged else None,
        "overall_accuracy": _pct(statistics.mean(r["correct"] for r in rows)),
        "latency_generation_ms_p50": round(statistics.median(gen)),
        "latency_total_ms_p50": round(statistics.median(tot)),
        "latency_total_ms_p95": round(p95(tot)),
    }


# ----------------------------------------------------------------------------- calibration
def calibrate_gate(cfg: RagConfig = DEFAULT) -> dict:
    """Best-chunk similarity for answerable vs unanswerable DEV questions (not the test set)."""
    retriever = Retriever.load(cfg)
    rows = []
    for q in load_questions(DEV_SET):
        hits = retriever.search(q["question"], cfg.top_k)
        rows.append((q["answerable"], max(h.dense_sim for h in hits), q["question"]))
    pos = sorted(s for a, s, _ in rows if a)
    neg = sorted(s for a, s, _ in rows if not a)
    for a, s, text in sorted(rows, key=lambda r: r[1]):
        print(f"  {'ANS ' if a else 'NONE'} {s:.3f}  {text}")
    print(f"  answerable min={pos[0]:.3f}  unanswerable max={neg[-1]:.3f}")
    return {"answerable": pos, "unanswerable": neg}


# ----------------------------------------------------------------------------- driver
def run(answer_configs: list[RagConfig] | None = None, llm_choice: str | None = None,
        retrieval_only: bool = False, judge: bool = True) -> dict:
    RESULTS_DIR.mkdir(exist_ok=True)
    questions = load_questions()
    print(f"Evaluating {len(questions)} questions "
          f"({sum(1 for q in questions if not q['expected_sources'])} unanswerable)")

    retrieval = {}
    for cfg in EXPERIMENT_CONFIGS:
        retrieval[cfg.name] = evaluate_retrieval(cfg, questions)
        r = retrieval[cfg.name]["all"]
        print(f"[retrieval] {cfg.name:<26} hit@1={r['hit@1']:>5} hit@5={r['hit@5']:>5} mrr={r['mrr']}")
    _dump(RESULTS_DIR / "retrieval.json", retrieval)

    answers = {}
    if not retrieval_only:
        llm = get_llm(llm_choice)
        print(f"[answers] LLM backend: {llm.name}:{llm.model}")
        # Experiment 1: dense baseline vs hybrid default. Ablation: the default without the
        # retrieval gate, so refusal is left entirely to the LLM.
        if answer_configs:
            runs = [(c, llm.name == "extractive") for c in answer_configs]
        else:
            runs = [(BASELINE, True), (DEFAULT, True), (DEFAULT, False)]
        for cfg, use_gate in runs:
            result = evaluate_answers(cfg, questions, llm, judge=judge, use_gate=use_gate)
            name = result["config"]["name"]
            print(f"[answers] {name}:", json.dumps(result["summary"]))
            answers[name] = result
            _dump(RESULTS_DIR / f"answers_{name}.json", result)
    from .report import write_report
    write_report(retrieval, answers)
    return {"retrieval": retrieval, "answers": answers}


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")

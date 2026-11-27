"""Command line entry point:  python -m carerag <command>

  build       fetch + clean sources, chunk, embed and index every experiment configuration
  ask "..."   answer one question with citations
  eval        run the full evaluation and write results/RESULTS.md
  calibrate   show refusal-gate similarities on the dev questions
  serve       start the API + dashboard on http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles + Hindi/₹ characters
    p = argparse.ArgumentParser(prog="carerag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="ingest sources and build all indexes")
    b.add_argument("--refresh", action="store_true", help="re-download sources even if cached")

    a = sub.add_parser("ask", help="answer a question")
    a.add_argument("question")
    a.add_argument("--config", default=None, help="experiment config name (default: hybrid_c180)")
    a.add_argument("--llm", default=None, help="auto | groq | gemini | ollama | extractive")
    a.add_argument("--json", action="store_true", help="print the full JSON result")

    e = sub.add_parser("eval", help="run the evaluation")
    e.add_argument("--llm", default=None)
    e.add_argument("--retrieval-only", action="store_true")
    e.add_argument("--no-judge", action="store_true", help="skip the LLM faithfulness judge")
    e.add_argument("--configs", nargs="*", default=None, help="configs for the answer evaluation")

    c = sub.add_parser("calibrate", help="refusal-gate calibration on dev questions")
    c.add_argument("--config", default=None)

    s = sub.add_parser("serve", help="run API + dashboard")
    s.add_argument("--port", type=int, default=8000)

    args = p.parse_args(argv)

    if args.cmd == "build":
        from . import ingest
        from .config import EXPERIMENT_CONFIGS
        from .index import build_index
        print("[1/2] fetching and cleaning sources")
        docs = ingest.run(refresh=args.refresh)
        print("[2/2] chunking + embedding")
        done = set()
        for cfg in EXPERIMENT_CONFIGS:
            if cfg.index_key not in done:
                meta = build_index(cfg, docs)
                done.add(cfg.index_key)
                print(f"  {cfg.index_key}: {meta['n_chunks']} chunks in {meta['embed_seconds']} s")

    elif args.cmd == "ask":
        from .config import DEFAULT, get_config
        from .llm import get_llm
        from .rag import answer
        cfg = get_config(args.config) if args.config else DEFAULT
        res = answer(args.question, cfg, get_llm(args.llm))
        if args.json:
            print(json.dumps(res, indent=1, ensure_ascii=False))
            return
        print(f"\n{res['answer']}\n")
        for c in res["citations"]:
            print(f"  [{c['n']}] {c['title']} - {c['section']}\n      {c['url']}")
        print(f"\n  ({res['backend']}, retrieval {res['latency_ms']['retrieval']} ms, "
              f"generation {res['latency_ms']['generation']} ms)")

    elif args.cmd == "eval":
        from .config import get_config
        from .evaluate import run
        cfgs = [get_config(n) for n in args.configs] if args.configs else None
        run(cfgs, args.llm, retrieval_only=args.retrieval_only, judge=not args.no_judge)

    elif args.cmd == "calibrate":
        from .config import DEFAULT, get_config
        from .evaluate import calibrate_gate
        calibrate_gate(get_config(args.config) if args.config else DEFAULT)

    elif args.cmd == "serve":
        import uvicorn
        print(f"Dashboard: http://127.0.0.1:{args.port}")
        uvicorn.run("app.server:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()

# Ask-a-Care-Resource

A small retrieval-augmented assistant that answers questions from families caring for an ageing
parent in India — pensions, health cover, helplines, legal rights — using **only** 22 official
public sources, **citing** the passages it used, and saying **"I don't know from these sources."**
when the corpus doesn't contain the answer. The larger half of the work is the evaluation: a
hand-written test set, retrieval and answer metrics, and an experiment comparing seven retrieval
configurations.

![dashboard](docs/dashboard.png)

---

## Run it

Python 3.10+ (tested on 3.14, Windows 11, CPU only — no GPU or PyTorch needed).

```bash
pip install -r requirements.txt
python -m carerag build      # fetch + clean 22 sources, chunk, embed, build 3 FAISS indexes (~3 min)
python -m carerag eval       # run the evaluation, writes results/RESULTS.md
```

Then ask questions from the terminal or the dashboard:

```bash
python -m carerag ask "papa 72 saal ke hain, free ilaaj wala card kaise banega?"
python -m carerag serve      # dashboard + API at http://127.0.0.1:8000
```

**Choosing the LLM.** Any of these works; `auto` picks the first one available:

| backend | how to enable | notes |
|---|---|---|
| Groq | `export GROQ_API_KEY=...` (free tier) | default model `llama-3.1-8b-instant` (`GROQ_MODEL` to change) |
| Gemini | `export GEMINI_API_KEY=...` (free tier) | default `gemini-2.0-flash` |
| Ollama | install Ollama, `ollama pull qwen2.5:3b` | fully local; `OLLAMA_MODEL` to change |
| extractive | nothing — the fallback | no LLM: returns the best-matching cited sentences; refusal comes only from the retrieval gate |

Force one with `--llm groq|gemini|ollama|extractive` or `CARERAG_LLM=...`.
The cleaned corpus (`data/docs/`) is committed, so `build` still works if a source site is down.

---

## How it works

```
sources.csv ──► ingest.py ──────────► chunking.py ─────────► index.py ───────────────► rag.py
 22 URLs        fetch (cached, polite)  section-aware packing   fastembed bge-small        retrieve top-5 (hybrid)
                clean PDF / Wikipedia   180 words, 40 overlap   FAISS IndexFlatIP (cosine) gate: best sim < 0.60 → refuse
                → data/docs/*.json      "title | section" prefix BM25 (rank-bm25)           LLM: answer only from [1..5], cite
                  {title, section…}                              RRF fusion (k=60)          validate citations → else refuse
```

| file | what it does |
|---|---|
| `carerag/ingest.py` | Downloads each source once into `data/raw/`, then cleans it into `{doc_id, url, title, publisher, sections:[{heading, text}]}` in `data/docs/`. One small explicit cleaner per source type (PDF, Wikipedia). |
| `carerag/chunking.py` | Section-aware chunking (below). |
| `carerag/index.py` | Embeds chunks, stores them in FAISS, and searches with `dense`, `bm25` or `hybrid` (Reciprocal Rank Fusion). |
| `carerag/rag.py` | Prompt, citation parsing/validation and the two-layer refusal logic; an LLM-free extractive fallback. |
| `carerag/llm.py` | Plain-HTTP clients for Groq, Gemini and Ollama (no SDKs, every call visible). |
| `carerag/evaluate.py`, `report.py` | Metrics, experiment runner and `results/RESULTS.md`. |
| `app/server.py`, `app/static/index.html` | FastAPI API + single-page dashboard (Ask / Evaluation / Sources). |
| `eval/questions.jsonl` | 35 hand-written test questions. `eval/dev_questions.jsonl`: 10 separate questions used only to calibrate the refusal threshold. |

### Design choices and why

**Chunking.** Chunks never cross a section boundary, and within a section whole paragraphs are packed
up to ~180 words with a 40-word overlap; the embedded text is prefixed with `title | section`. Government
explainers are organised as one scheme or topic per section, so section-bounded chunks give every chunk
one clean citation and keep, say, a pension amount from blending into a neighbouring health scheme; the
prefix lets a short bullet like "Rs. 500 per month" still be found by a question about IGNOAPS. 180 words
won over 400 in the experiment below.

**Embeddings + vector store.** `BAAI/bge-small-en-v1.5` through `fastembed` (ONNX on CPU, no PyTorch) and
an exact `faiss.IndexFlatIP` on normalised vectors. With ~740 chunks, exact search takes milliseconds,
so an approximate index would only add tuning knobs.

**Hybrid search.** BM25 and dense rankings are fused with Reciprocal Rank Fusion. RRF uses only ranks,
so there is no need to calibrate BM25 scores against cosine similarities. The experiment shows why both
are needed: BM25 nails exact terms (scheme acronyms, "14567", the English keywords inside Hinglish
questions) while dense retrieval handles vague, emotional questions with no keywords at all.

**Refusal in two layers, then a citation check.**
1. *Retrieval gate* — if even the best retrieved chunk has cosine similarity < 0.60 the assistant refuses
   without calling the LLM. The threshold was calibrated on a **separate dev set** (never on the test
   questions) and set deliberately low, below every answerable dev question, because it should only
   catch clearly off-topic questions.
2. *Prompted refusal* — the LLM is told to use only the numbered sources and to reply with the exact
   refusal sentence otherwise.
3. *Citation validation* — citations like `[2]` are parsed and checked against the retrieved list. An
   answer with no valid citation is withheld and turned into a refusal: for a family making care
   decisions, an unsupported answer is worse than none.

**Plain HTTP for LLMs, extractive fallback.** The whole system runs with zero API keys (the extractive
backend), so reviewers can always reproduce the retrieval experiment, and any free LLM tier can be
plugged in with one environment variable.

### Corpus and assumptions

22 sources: 16 official **Press Information Bureau (PIB)** explainer PDFs and 6 Wikipedia articles,
about 94k words, 739 chunks. All URLs are in [`data/sources.csv`](data/sources.csv) and listed below.

- **PIB press-release HTML pages were left out on purpose.** `pib.gov.in` returns HTTP 403 to automated
  clients. Rather than spoof a browser user agent, the fetcher identifies itself honestly and uses PIB's
  static PDF explainers (which allow it), plus Wikipedia for legal and scheme overviews.
- Several sources are dated (2021–2026) and some figures differ between them (for example, 696 senior
  citizen homes in Aug 2025 vs 764 in Oct 2026). I kept both and tell the model to report figures as
  given in the source, rather than silently picking one.
- Answers are in English even for Hinglish questions: the sources are English, and it keeps
  key-fact scoring simple. Replying in the asker's language is listed under next steps.
- PDF text extraction of multi-column layouts is imperfect (split words like "T he"). I repaired the
  common hyphenation case and otherwise kept one section per PDF page; this is a known source of noise.

<details>
<summary>All 22 source URLs</summary>

| doc_id | source |
|---|---|
| pib_elderly_in_india_2025 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2025/oct/doc20251028678601.pdf |
| pib_avyay_2026 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2026/oct/doc_10272_20261027_10553801.pdf |
| pib_senior_citizen_day_2024 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2024/aug/doc2024820378501.pdf |
| pib_mosje_booklet_2023 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2023/may/doc2023519200401.pdf |
| pib_nsap_2025 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2025/nov/doc2025117686801.pdf |
| pib_vayvandana_2024 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2024/nov/doc20241118436001.pdf |
| pib_healthcare_for_all_2025 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2025/jun/doc2025617571401.pdf |
| pib_mohfw_achievements_2025 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2026/jan/doc202611749801.pdf |
| pib_pension_landscape_2026 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2026/may/doc202657865401.pdf |
| pib_apy_factsheet_2025 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2025/may/doc202558551701.pdf |
| pib_social_security_2026 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2026/oct/doc_10326_20261031_09462801.pdf |
| pib_dlc_pensioners_2021 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2021/sep/doc202191781.pdf |
| pib_pensioners_ease_2022 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2022/dec/doc2022122139501.pdf |
| pib_ippb_2024 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2024/aug/doc2024823379601.pdf |
| pib_budget_speech_2023 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2023/feb/doc202321156401.pdf |
| pib_budget_highlights_2025 | https://static.pib.gov.in/WriteReadData/specificdocs/documents/2025/feb/doc202521492701.pdf |
| wiki_mwpsc_act | https://en.wikipedia.org/wiki/Maintenance_and_Welfare_of_Parents_and_Senior_Citizens_Act,_2007 |
| wiki_pmjay | https://en.wikipedia.org/wiki/Ayushman_Bharat_Pradhan_Mantri_Jan_Arogya_Yojana |
| wiki_nsas | https://en.wikipedia.org/wiki/National_Social_Assistance_Scheme |
| wiki_apy | https://en.wikipedia.org/wiki/Atal_Pension_Yojana |
| wiki_jeevan_pramaan | https://en.wikipedia.org/wiki/Jeevan_Pramaan |
| wiki_cghs | https://en.wikipedia.org/wiki/Central_Government_Health_Scheme |

</details>

---

## Evaluation

### The test set ([`eval/questions.jsonl`](eval/questions.jsonl))

35 questions written by hand after reading the sources, each with its acceptable source document(s)
and the key facts a correct answer must contain:

- **20 factual** questions, e.g. *"What is the punishment for abandoning a senior citizen you are supposed to care for?"*
- **8 "stressed family member"** questions — informal English or Hinglish, e.g. *"who do i even call?? dad lives alone, he is confused and scared and nobody is helping"*, *"dadi ki pension band ho gayi, bank bol raha life certificate nahi diya. ghar baithe kaise jama karein?"*
- **7 unanswerable** questions that sound in scope but are not covered: Delhi's state pension amount,
  railway concessions (in Hinglish), reverse mortgages, a drug dose, specific dementia homes in Pune,
  passports, and US Medicare (a lexical trap: the corpus mentions "Mobile **Medicare** Units").

A separate 10-question dev set is used only to calibrate the refusal threshold.

### How it is scored

| metric | definition |
|---|---|
| Hit@k | 1 if any expected source is among the top-k retrieved **documents** (chunks deduplicated by document). Answerable questions only. |
| MRR | mean of 1 / rank of the first expected document (0 if not in the top 10). |
| Correct refusals | share of the 7 unanswerable questions answered with the refusal sentence. |
| False refusals | share of the 28 answerable questions that were refused. |
| Key-fact accuracy | an answer is correct when, for every required fact, one accepted spelling appears in it (for example `200` **and** `500` for the IGNOAPS amounts). Refusals count as wrong. Deterministic and transparent; it can't reward a fluent but wrong answer. |
| Citation accuracy / precision | share of answers citing at least one expected source / share of all citations that point to an expected source. |
| Faithfulness | optional LLM judge (*"is every claim supported by the cited passages?"*), reported next to my own reading of the answers. |
| Latency | retrieval and generation time per question, p50 / p95. |

### Results

Full auto-generated tables, including the five worst answers: [`results/RESULTS.md`](results/RESULTS.md).

**Experiment: seven retrieval configurations** (28 answerable questions, document level):

| config | Hit@1 | Hit@5 | MRR | Hit@1 factual (20) | Hit@1 stressed (8) | Hit@1 Hinglish (4) |
|---|---|---|---|---|---|---|
| dense, 180 words (baseline) | 82.1 | 96.4 | 0.892 | 85.0 | 75.0 | 50.0 |
| BM25, 180 words | **89.3** | 96.4 | **0.929** | **100** | 62.5 | **100** |
| **hybrid (RRF), 180 words — default** | 82.1 | **100** | 0.893 | 85.0 | 75.0 | 75.0 |
| dense, 400 words | 75.0 | 96.4 | 0.849 | 75.0 | 75.0 | 50.0 |
| hybrid, 400 words | 75.0 | **100** | 0.858 | 80.0 | 62.5 | 50.0 |
| dense, multilingual MiniLM | 71.4 | 92.9 | 0.801 | 70.0 | 75.0 | 50.0 |
| hybrid, multilingual MiniLM | 75.0 | **100** | 0.843 | 75.0 | 75.0 | 75.0 |

**Answer quality** (35 questions, top-5 chunks to the generator):

| metric | dense baseline | hybrid (default) |
|---|---|---|
| Correct refusals on unanswerable | 42.9% (3/7) | 42.9% (3/7) |
| False refusals on answerable | 10.7% (3/28) | 10.7% (3/28) |
| Key-fact accuracy, answerable | 57.1% | 64.3% |
| Key-fact accuracy, stressed / Hinglish | 25.0% | 25.0% |
| Citation hits an expected source | 92.0% | 96.0% |
| Citation precision | 78.7% | 81.3% |
| End-to-end latency p50 / p95 | 22 / 71 ms | 17 / 24 ms |

> These answer numbers are for the **extractive (no-LLM) backend**, the configuration reproducible with
> zero setup. Re-run `python -m carerag eval` with an LLM configured to regenerate them; see
> [`results/RESULTS.md`](results/RESULTS.md) for the latest run.

### Observations (including where it fails)

1. **BM25 and dense retrieval fail on different questions, which is why hybrid wins where it matters.**
   BM25 alone had the best Hit@1 — perfect on factual and even Hinglish questions, because Hinglish
   questions still carry English keywords ("hearing aid", "TDS", "life certificate"). But it failed on the
   most human questions with no keywords (*"who do i even call??"*, *"my brother took dad's house…"*).
   Dense retrieval is the reverse. Fusing them gave the only configurations with **100% Hit@5**, which is
   what the generator actually sees. Hybrid did not improve Hit@1 over dense, though: RRF with equal
   weights sometimes lets a mediocre dense hit outrank BM25's exact match (q02, q12).
2. **The multilingual embedding model was worse, against my expectation.** I expected
   `paraphrase-multilingual-MiniLM` to help with Hinglish, but it lost on every overall metric and did
   not beat bge-small on Hinglish Hit@1. Romanised Hindi is neither English nor Devanagari, so a
   "multilingual" model has no special advantage; the English keywords mixed into the question matter more.
3. **Bigger chunks hurt.** 400-word chunks dropped Hit@1 from 82% to 75%: larger chunks mix several
   schemes, which dilutes the embedding, and give the generator more irrelevant text.
4. **A similarity threshold alone cannot detect unanswerable questions.** On the test set, the best-chunk
   similarity of unanswerable questions (0.56–0.70) overlaps with informal answerable ones (0.56–0.68).
   With the calibrated gate, the extractive backend refused only 3 of 7 unanswerable questions and wrongly
   refused 3 answerable stressed ones (q21, q23, q26 — two of them the Hinglish/emotional questions a
   family would actually type). Real refusal needs the LLM to read the passages; the gate is only a
   cheap first filter, and arguably should be lower still.
5. **Where it fails worst:** answering unanswerable questions with loosely related text (a question
   about Delhi's pension amount gets Atal Pension Yojana contribution rules; "reverse mortgage" gets
   the SACRED jobs portal), and PDF extraction artefacts cutting key numbers out of extracted sentences
   (q05 lost "₹5 lakh" because the sentence split at "Rs.").

---

## What I would do next

- **Better refusal:** a small cross-encoder reranker score (or an LLM "is this answerable?" check) as the
  gate instead of raw cosine similarity, evaluated on a larger unanswerable set.
- **Query rewriting for Hinglish:** translate or normalise the question to English before retrieval, and
  answer back in the asker's language.
- **Fresher, more local data:** state-specific pension and helpline pages, with a `last_verified` date
  shown next to every amount; flag conflicting figures across sources instead of leaving it to the model.
- **Weighted RRF / reranker experiment**, and a bigger eval set with several annotators.
- **Better PDF parsing** (layout-aware extraction) to fix split words and recover real section headings.

## AI tools used

- **Claude Code (Anthropic)** — pair-programming throughout: scaffolding modules, writing and debugging
  the cleaners, the evaluation harness and the dashboard, and searching for official source documents.
- The evaluation questions, expected sources and key facts were written by reading the source documents
  (with grep over the cleaned corpus to locate facts); I reviewed every answer in `results/`.
- Background photos: Unsplash, under the Unsplash License (links in the dashboard footer).

**Time spent:** _(fill in before submitting)_

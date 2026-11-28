# Ask-a-Care-Resource

A small retrieval-augmented assistant that answers questions from families caring for an ageing
parent in India — pensions, health cover, helplines, legal rights — using **only** 22 official
public sources, **citing** the passages it used, and saying **"I don't know from these sources."**
when the corpus doesn't contain the answer. The larger half of the work is the evaluation: a
hand-written test set, retrieval and answer metrics, and an experiment comparing seven retrieval
configurations.

![dashboard](docs/dashboard.jpg)

**Why India, and how this maps to Kedara Guide.** The brief offered an India or a US corpus. I chose
India because I could judge the answers myself, and because it let me test how the assistant handles
the way many Indian families actually write: informal English and Hinglish. That ties in with Kedara's
stated aim of being multilingual and culturally tuned. The pipeline is corpus-agnostic: `data/sources.csv`
drives everything. Pointing it at Bay Area county resources, as Kedara Guide covers today, would need a
generic HTML cleaner next to the existing PDF and Wikipedia ones (county pages are plain HTML) and a new
hand-written eval set. Retrieval, refusal, citations and the evaluation harness stay unchanged.

---

## Run it

Python 3.10+ (tested on 3.14, Windows 11, CPU only — no GPU or PyTorch needed).

```bash
pip install -r requirements.txt
python -m carerag build      # fetch + clean 22 sources, chunk, embed, build 3 FAISS indexes (~3 min)
python -m carerag eval       # run the evaluation, writes results/RESULTS.md
```

Set `GROQ_API_KEY` first (free, see below) to reproduce the reported numbers; the eval run takes about
10 minutes on the free tier because of rate limits. Without any key everything still runs, using the
no-LLM extractive backend, and `python -m carerag eval --retrieval-only` reproduces the retrieval
experiment in under a minute.

Then ask questions from the terminal or the dashboard:

```bash
python -m carerag ask "papa 72 saal ke hain, free ilaaj wala card kaise banega?"
python -m carerag serve      # dashboard + API at http://127.0.0.1:8000
```

**Choosing the LLM.** Any of these works; `auto` picks the first one available:

| backend | how to enable | notes |
|---|---|---|
| Groq (used for the reported results) | `export GROQ_API_KEY=...` (free tier; PowerShell: `$env:GROQ_API_KEY="..."`) | generator `qwen/qwen3.8-27b` (thinking off), judge `openai/gpt-oss-20b`; change with `GROQ_MODEL` / `GROQ_JUDGE_MODEL` |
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
                clean PDF / Wikipedia   180 words, 40 overlap   FAISS IndexFlatIP (cosine) (no-LLM only: sim < 0.60 → refuse)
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

**Refusal: prompted refusal plus a citation check (and a retrieval gate for the no-LLM backend).**
1. *Prompted refusal* — the LLM is told to use only the numbered sources and to reply with the exact
   refusal sentence otherwise.
2. *Retrieval gate* — if the best retrieved chunk has cosine similarity < 0.60, refuse without
   generating. The threshold was calibrated on a **separate dev set**, never on the test questions. I
   built this as the first layer for every backend, but the ablation (observation 3) showed it only
   caused false refusals once an LLM reads the passages, so it is now used only by the extractive backend.
3. *Citation validation* (all backends) — citations like `[2]` are parsed and checked against the retrieved list. An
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
| dense, 180 words (baseline) | **82.1** | 96.4 | 0.892 | 85.0 | **75.0** | 50.0 |
| BM25, 180 words | **82.1** | **100** | **0.911** | **95.0** | 50.0 | **75.0** |
| **hybrid (RRF), 180 words — default** | **82.1** | **100** | 0.899 | 85.0 | **75.0** | **75.0** |
| dense, 400 words | 75.0 | 96.4 | 0.849 | 75.0 | **75.0** | 50.0 |
| hybrid, 400 words | 78.6 | 96.4 | 0.875 | 80.0 | **75.0** | **75.0** |
| dense, multilingual MiniLM | 71.4 | 92.9 | 0.801 | 70.0 | **75.0** | 50.0 |
| hybrid, multilingual MiniLM | 71.4 | **100** | 0.835 | 75.0 | 62.5 | **75.0** |

<sub>BM25 uses light plural stemming ("medicines" → "medicine"), added after the first run; see observation 5.
Before it, BM25 alone had Hit@1 89.3 / MRR 0.929 and the default hybrid MRR 0.893.</sub>

**Answer quality** (35 questions, top-5 chunks, generator `qwen/qwen3.8-27b` on Groq):

| metric | dense + gate | hybrid + gate | **hybrid, no gate (final)** | no-LLM extractive (hybrid + gate) |
|---|---|---|---|---|
| Correct refusals on unanswerable | 100% (7/7) | 100% (7/7) | **100% (7/7)** | 42.9% (3/7) |
| False refusals on answerable | 10.7% (3/28) | 10.7% (3/28) | **0% (0/28)** | 10.7% |
| Key-fact accuracy, answerable | 82.1% | 82.1% | **92.9%** | 64.3% |
| Key-fact accuracy, stressed / Hinglish | 37.5% | 37.5% | **75.0%** | 25.0% |
| Citation hits an expected source | 96.0% | 96.0% | 96.4% | 96.0% |
| Citation precision | 90.7% | 94.0% | 94.6% | 81.3% |
| Faithful — my manual review | – | – | **96.4% (27/28)** | – |
| Faithful — LLM judge (`gpt-oss-20b`) | 100% | 96.0% | 96.4% | – |
| Overall accuracy, all 35 questions | 85.7% | 85.7% | **94.3%** | 60.0% |

**Latency** (final config, measured separately with pauses so the free tier doesn't throttle):
retrieval p50 0.36 s, generation p50 0.92 s (max 1.1 s), **end-to-end p50 1.3 s**
([`results/latency_uncontended.json`](results/latency_uncontended.json)). The ~11 s p50 inside
`RESULTS.md` is mostly Groq free-tier rate-limit waiting during the 210-call eval run, not model time.

**How I scored faithfulness by hand:** I read all 35 final answers against their cited passages. One
answer was unfaithful (q22, below). In the final run the LLM judge agrees (it flags only q22), but in an
earlier run of the same configuration it flagged a correct answer (q26 — the helpline number it quotes
is in the cited passage) and it passed q22 in one run while failing the identical text in another. So
I report the judge, but I trust the manual review more.

### Observations (including where it fails)

1. **BM25 and dense retrieval fail on different questions, which is why hybrid wins where it matters.**
   BM25 alone is the strongest on factual questions (95% Hit@1) and does well on Hinglish, because Hinglish
   questions still carry English keywords ("hearing aid", "TDS", "life certificate"). But it fails on the
   most human questions with no keywords (*"who do i even call??"*, *"my brother took dad's house…"*).
   Dense retrieval is the reverse. Fusing them gave the only configurations with **100% Hit@5**, which is
   what the generator actually sees. Hybrid did not improve Hit@1 over dense, though: RRF with equal
   weights sometimes lets a mediocre dense hit outrank BM25's exact match (q02, q12).
2. **The multilingual model was worse, against my expectation; bigger chunks were worse, as expected.**
   I expected `paraphrase-multilingual-MiniLM` to help with Hinglish, but it had the lowest Hit@1 and MRR
   of all configurations and did not beat bge-small on Hinglish Hit@1. Romanised Hindi is neither English
   nor Devanagari, so a "multilingual" model has no special advantage; the English keywords mixed into the
   question matter more. 400-word chunks lowered Hit@1 for dense (82% → 75%) and hybrid, because larger
   chunks mix several schemes and dilute the embedding.
3. **The refusal gate I designed made things worse, so I removed it for the LLM.** Best-chunk
   similarity of unanswerable test questions (0.56–0.70) overlaps with informal answerable ones
   (0.56–0.68), so no threshold separates them. With the gate on, all three false refusals were
   stressed questions a family would actually type (q21 Hinglish, q23, q26), while the LLM refused all 7
   unanswerable questions on its own either way. Turning the gate off took stressed/Hinglish accuracy
   from 37.5% to 75% at no cost in refusals. Caveat: this decision is informed by the test set and only
   7 unanswerable questions, so a larger unanswerable set should confirm it. The gate stays on for the
   no-LLM backend, where it is the only refusal mechanism (and refused just 3 of 7).
4. **Where it still fails** (the worst answers of the final configuration):
   - **q22, the one unfaithful answer, and the most worrying:** *"my mom is 81, we are BPL…"* The model
     invented that the mother is a **widow** and gave the widow-pension amount (₹300) instead of the
     ₹500 old-age pension for 80+. None of the top 5 passages contained the ₹500 figure; the model filled
     the gap with a plausible but wrong reading of what was retrieved. This also shows a blind spot in
     my retrieval metric: it scores at **document** level, so q22 counts as a hit (the right Wikipedia
     article was retrieved) even though the right **passage** was not. Chunk-level labels would catch it.
   - **q24 (Hinglish, hearing aid):** a faithful but unhelpful answer about a general disability scheme;
     the senior-specific Rashtriya Vayoshri Yojana was not retrieved.
   - **q23 (stale source):** correct overall, but it quotes the ₹10,000 maintenance cap from Wikipedia,
     which a newer PIB explainer says was removed. Conflicting dated sources are a real risk.
   - **q21:** finds the right card (Vay Vandana), but "apply via the official link in the source" is all
     it can say about *how*. The corpus barely covers the application process.
   - Without an LLM (extractive), the failures are cruder: unanswerable questions get loosely related
     sentences (a Delhi-pension question gets Atal Pension Yojana rules).
5. **A bug found by using the app, and a fix that isn't free.** Trying the dashboard, *"my age is 23, can
   i get free medicine"* was refused, although the corpus covers the National Free Drugs Service
   Initiative. Dense search ranked that passage 4th, but BM25 had no stemming ("medicine" ≠ "medicines")
   and matched "age" to dozens of senior-citizen passages, so after fusion it fell to 12th. Light plural
   stemming moved it to 1st and left the default hybrid unchanged on the test set (MRR 0.893 → 0.899),
   but it **lowered BM25-alone Hit@1 from 89% to 82%** by blurring some exact-term matches. I kept it
   because the default isn't hurt. Even then the question was still refused, which exposed a second
   bug: the model wrote a correct, cited *partial* answer ("nothing specific for a 23-year-old; CGHS
   beneficiaries get free medicines [2]; Jan Aushadhi Kendras sell affordable medicines [1]") and then
   appended the refusal sentence, and my post-processing threw the whole answer away. Now a cited
   answer keeps its content and only the contradictory sentence is dropped. None of the 105 evaluation
   answers had this pattern, so no reported number changed.

---

## What I would do next

- **Catch "filled-in" answers like q22:** a check that every entity or attribute in the answer (widow,
  age band, amount) appears in the cited passage or the question, and a larger unanswerable and
  "partly answerable" test set to confirm the gate-off decision.
- **Reranker:** a small cross-encoder over the top 20, to pull passages like the ₹500 one into the top 5.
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

**Time spent:** About 4 hours (with AI coding assistance).

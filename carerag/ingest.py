"""Ingestion step 1: fetch every source, snapshot it, and clean it into sectioned documents.

Output: one JSON per source in data/docs/:
    {doc_id, url, title, publisher, date, kind, sections: [{heading, text}]}

Each source type gets a small, explicit cleaner instead of a generic boilerplate
remover, because the corpus has only two shapes (PIB explainer PDFs and Wikipedia
articles) and explicit rules are easier to debug.
"""
from __future__ import annotations

import csv
import io
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import DOCS_DIR, RAW_DIR, SOURCES_CSV

# An honest, identifiable user agent. Sources that refuse automated clients (pib.gov.in's HTML
# press-release pages return 403) are respected and left out rather than worked around.
USER_AGENT = "care-resource-rag/0.1 (educational take-home project; single-threaded, cached fetcher)"


# --------------------------------------------------------------------------- fetch
def _session() -> requests.Session:
    retry = Retry(total=6, backoff_factor=2.0, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), raise_on_status=False)
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def load_sources() -> list[dict]:
    with open(SOURCES_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _raw_path(src: dict) -> Path:
    ext = {"pdf": ".pdf", "wiki": ".json"}[src["kind"]]
    return RAW_DIR / f"{src['doc_id']}{ext}"


def fetch(src: dict, session: requests.Session, refresh: bool = False) -> Path:
    """Download one source to data/raw (cached). Wikipedia goes through the parse API."""
    path = _raw_path(src)
    if path.exists() and not refresh:
        return path
    if src["kind"] == "wiki":
        page = requests.utils.unquote(src["url"].rsplit("/wiki/", 1)[1])
        resp = session.get("https://en.wikipedia.org/w/api.php", timeout=40, params={
            "action": "parse", "page": page, "prop": "text|displaytitle",
            "format": "json", "redirects": 1, "formatversion": 2})
    else:
        resp = session.get(src["url"], timeout=40)
    resp.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    time.sleep(1.0)  # be polite to government servers
    return path


# --------------------------------------------------------------------------- clean
_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    text = re.sub(r"[-❖]", " ", text)  # PDF private-use bullet glyphs
    text = _WS.sub(" ", text.replace("\xa0", " ")).strip()
    # PDF extraction splits hyphenated words ("community -based"); repair the common case.
    return re.sub(r"(\w) -(?=[a-z])", r"\1-", text)


def _sections_from_blocks(blocks: list[tuple[str, str]], default_heading: str) -> list[dict]:
    """blocks = [(kind, text)] with kind in {"h", "p"} -> [{heading, text}]"""
    sections, heading, buf = [], default_heading, []
    for kind, text in blocks:
        if kind == "h":
            if buf:
                sections.append({"heading": heading, "text": "\n".join(buf)})
            heading, buf = text, []
        else:
            buf.append(text)
    if buf:
        sections.append({"heading": heading, "text": "\n".join(buf)})
    return sections


def clean_wiki(raw_json: str) -> dict:
    data = json.loads(raw_json)["parse"]
    soup = BeautifulSoup(data["text"], "html.parser")
    for bad in soup.select("table, sup.reference, .reflist, .references, .navbox, .mw-editsection, "
                           ".hatnote, .metadata, style, script, figure, .thumb, .infobox, .toc, #toc"):
        bad.decompose()
    blocks: list[tuple[str, str]] = []
    stop = {"references", "external links", "see also", "further reading", "notes", "sources"}
    for el in soup.find_all(["h2", "h3", "p", "li"]):
        text = _norm(el.get_text(" "))
        text = re.sub(r"\[\s*\d+\s*\]", "", text).strip()
        if not text:
            continue
        if el.name in ("h2", "h3"):
            if text.lower() in stop:
                break
            blocks.append(("h", text))
        elif el.name == "li" and el.find_parent(["ol", "ul"], class_=True) is not None:
            continue
        else:
            blocks.append(("p", text))
    title = BeautifulSoup(data.get("displaytitle", data["title"]), "html.parser").get_text()
    return {"title": title, "publisher": "Wikipedia", "date": "",
            "sections": _sections_from_blocks(blocks, "Overview")}


def clean_pdf(raw: bytes) -> dict:
    from pypdf import PdfReader

    # PIB explainer PDFs use multi-column layouts whose text extraction breaks words and lines
    # unpredictably, so heading detection was unreliable. We keep it simple and honest:
    # one section per page ("Page N"); the chunker still adds the document title as context.
    reader = PdfReader(io.BytesIO(raw))
    sections = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text(extraction_mode="layout") or ""
        paras = [p for p in (_norm(block) for block in re.split(r"\n\s*\n|\n\s*[•●]\s*", text)) if p]
        if paras:
            sections.append({"heading": f"Page {i}", "text": "\n".join(paras)})
    meta = reader.metadata or {}
    first_line = sections[0]["text"].split("\n")[0] if sections else ""
    title = (meta.get("/Title") or "").strip() or " ".join(first_line.split()[:12])
    return {"title": title, "publisher": "PIB (explainer PDF)", "date": "", "sections": sections}


def clean(src: dict, raw_path: Path) -> dict:
    if src["kind"] == "pdf":
        doc = clean_pdf(raw_path.read_bytes())
    elif src["kind"] == "wiki":
        doc = clean_wiki(raw_path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported source kind: {src['kind']}")
    # Drop near-empty sections (stray captions, single bullets of < 5 words).
    doc["sections"] = [s for s in doc["sections"] if len(s["text"].split()) >= 5]
    doc.update(doc_id=src["doc_id"], url=src["url"], kind=src["kind"], topic=src["topic"])
    doc["title"] = doc["title"] or src["topic"]
    return doc


# --------------------------------------------------------------------------- driver
def run(refresh: bool = False) -> list[dict]:
    """Fetch (cached) + clean every source. Sources that cannot be fetched but already have a
    cleaned document in data/docs are kept, so the pipeline also works offline."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    session = _session()
    docs, failures = [], []
    for src in load_sources():
        out = DOCS_DIR / f"{src['doc_id']}.json"
        try:
            raw = fetch(src, session, refresh=refresh)
            doc = clean(src, raw)
            out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception as exc:  # network errors etc.
            if out.exists():
                doc = json.loads(out.read_text(encoding="utf-8"))
                print(f"  ! {src['doc_id']}: fetch failed ({exc.__class__.__name__}); using cached doc")
            else:
                failures.append(src["doc_id"])
                print(f"  x {src['doc_id']}: {exc}")
                continue
        n_words = sum(len(s["text"].split()) for s in doc["sections"])
        print(f"  ok {src['doc_id']:<32} {len(doc['sections']):>3} sections {n_words:>6} words")
        docs.append(doc)
    if failures:
        print(f"WARNING: {len(failures)} sources unavailable: {failures}")
    return docs


def load_docs() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(DOCS_DIR.glob("*.json"))]


if __name__ == "__main__":
    run()

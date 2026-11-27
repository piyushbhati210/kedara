"""Ingestion step 2: split cleaned documents into retrieval chunks.

Strategy (section-aware packing):
  * Chunks never cross a section boundary, so every chunk has one clear (title, section)
    citation and a chunk about pensions never bleeds into one about health insurance.
  * Inside a section, whole paragraphs (or sentences, for very long paragraphs) are packed
    until the target size is reached; the last ~`overlap_words` of a chunk are repeated at the
    start of the next so a fact split across a boundary is still retrievable.
  * The text that gets embedded is prefixed with "title | section" so short chunks keep
    their context (e.g. a bullet "Rs. 500 per month" still knows it is about IGNOAPS).
"""
from __future__ import annotations

import re

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(₹•●])")


def _units(text: str, max_words: int) -> list[str]:
    """Paragraphs, with over-long paragraphs broken into sentences (and then hard-split)."""
    units: list[str] = []
    for para in (p.strip() for p in text.split("\n")):
        if not para:
            continue
        if len(para.split()) <= max_words:
            units.append(para)
            continue
        for sent in _SENT_SPLIT.split(para):
            words = sent.split()
            for i in range(0, len(words), max_words):  # pathological run-on "sentences"
                units.append(" ".join(words[i:i + max_words]))
    return units


def _tail(units: list[str], overlap_words: int) -> list[str]:
    """Trailing units whose total length is <= overlap_words (at least nothing, never everything)."""
    out, total = [], 0
    for u in reversed(units[1:]):
        n = len(u.split())
        if total + n > overlap_words:
            break
        out.insert(0, u)
        total += n
    return out


def chunk_document(doc: dict, chunk_words: int, overlap_words: int) -> list[dict]:
    chunks: list[dict] = []
    for s_idx, section in enumerate(doc["sections"]):
        units = _units(section["text"], chunk_words)
        current: list[str] = []
        packed: list[list[str]] = []
        for unit in units:
            size = sum(len(u.split()) for u in current)
            if current and size + len(unit.split()) > chunk_words:
                packed.append(current)
                current = _tail(current, overlap_words)
            current.append(unit)
        if current:
            # Fold a tiny remainder into the previous chunk instead of creating a stub.
            fresh = current[len(_tail(packed[-1], overlap_words)):] if packed else current
            if packed and sum(len(u.split()) for u in fresh) < chunk_words // 4:
                packed[-1].extend(fresh)
            else:
                packed.append(current)
        for c_idx, parts in enumerate(packed):
            text = "\n".join(parts)
            chunks.append({
                "chunk_id": f"{doc['doc_id']}#s{s_idx}c{c_idx}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "section": section["heading"],
                "url": doc["url"],
                "publisher": doc.get("publisher", ""),
                "text": text,
                "n_words": len(text.split()),
            })
    return chunks


def embedding_text(chunk: dict) -> str:
    return f"{chunk['title']} | {chunk['section']}\n{chunk['text']}"


def chunk_corpus(docs: list[dict], chunk_words: int, overlap_words: int) -> list[dict]:
    return [c for d in docs for c in chunk_document(d, chunk_words, overlap_words)]

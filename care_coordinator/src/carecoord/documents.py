"""Paragraph-aware chunking of documents for the Vector Search index."""

from typing import Dict, Iterable, List


def chunk_text(text: str, max_chars: int = 600) -> List[str]:
    """Greedy paragraph packing: paragraphs are never split unless a single one exceeds max_chars."""
    if max_chars < 50:
        raise ValueError("max_chars must be >= 50")
    chunks, current = [], ""
    for para in (p.strip() for p in (text or "").split("\n\n")):
        if not para:
            continue
        pieces = [para[i:i + max_chars] for i in range(0, len(para), max_chars)] if len(para) > max_chars else [para]
        for piece in pieces:
            if current and len(current) + 2 + len(piece) > max_chars:
                chunks.append(current)
                current = piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def build_chunks(documents: Iterable[Dict], max_chars: int = 600) -> List[Dict]:
    """One row per chunk with a stable id, keeping metadata used as Vector Search filters."""
    rows = []
    for doc in documents:
        for i, chunk in enumerate(chunk_text(doc["text"], max_chars)):
            rows.append({
                "chunk_id": f"{doc['doc_id']}-{i:02d}",
                "doc_id": doc["doc_id"],
                "doc_type": doc["doc_type"],
                "title": doc["title"],
                "plan_id": doc.get("plan_id") or "ALL",
                "chunk_text": f"{doc['title']}\n{chunk}",
            })
    return rows

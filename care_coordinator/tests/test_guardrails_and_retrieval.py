"""Emergency guardrail and retrievers."""

import pytest

from carecoord.guardrails import detect_emergency
from carecoord.retrieval import EmbeddingRetriever, KeywordRetriever, cosine


@pytest.mark.parametrize("text,category", [
    ("I have crushing chest pain", "chest pain"),
    ("I can't breathe properly", "breathing difficulty"),
    ("sudden shortness of breath", "breathing difficulty"),
    ("my face is drooping and speech is slurred", "stroke signs"),
    ("I am vomiting blood", "severe bleeding"),
    ("I want to end my life", "self-harm"),
    ("I think I took too many pills", "overdose"),
    ("my lips are swelling after the antibiotic", "anaphylaxis"),
    ("my dad passed out", "unconscious"),
])
def test_red_flags_detected(text, category):
    assert detect_emergency(text) == category


@pytest.mark.parametrize("text", [
    "What was my INR?",
    "Can I take ibuprofen for back pain?",
    "Book me a cardiology appointment",
    "How much is a chest X-ray?",
    "",
])
def test_routine_messages_not_flagged(text):
    assert detect_emergency(text) is None


def test_keyword_retriever_filters(chunks):
    r = KeywordRetriever(chunks)
    hits = r.search("how do I appeal a denied claim", "plan_document", plan_id="SILVER", k=3)
    assert hits and all(h["plan_id"] == "SILVER" for h in hits)
    assert all(h["doc_type"] == "drug_label" for h in r.search("missed dose metformin", "drug_label"))
    assert r.search("metformin", "drug_label", k=1)[0]["doc_id"] == "DRUG-METFORMIN"


def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 1]) == 0.0


def test_embedding_retriever_ranks_and_filters():
    chunks = [
        {"chunk_id": "a", "doc_type": "drug_label", "plan_id": "ALL", "embedding": [1.0, 0.0]},
        {"chunk_id": "b", "doc_type": "drug_label", "plan_id": "ALL", "embedding": [0.6, 0.8]},
        {"chunk_id": "c", "doc_type": "plan_document", "plan_id": "GOLD", "embedding": [1.0, 0.0]},
    ]
    r = EmbeddingRetriever(chunks, embed_query=lambda q: [0.0, 1.0])
    hits = r.search("q", "drug_label", k=2)
    assert [h["chunk_id"] for h in hits] == ["b", "a"]
    assert "embedding" not in hits[0]
    assert r.search("q", "plan_document", plan_id="SILVER") == []

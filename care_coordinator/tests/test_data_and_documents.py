"""Synthetic data generator and document chunking."""

import datetime as dt

import pytest

from carecoord import data_generator as dg
from carecoord.documents import build_chunks, chunk_text


def test_deterministic_and_seed_sensitive():
    assert dg.generate(10, seed=1) == dg.generate(10, seed=1)
    assert dg.generate(10, seed=1)["appointments"] != dg.generate(10, seed=2)["appointments"]
    with pytest.raises(ValueError):
        dg.generate(2)


def test_referential_integrity(data):
    pids = {p["patient_id"] for p in data["patients"]}
    plans = {p["plan_id"] for p in data["plans"]}
    provs = {p["provider_id"] for p in data["providers"]}
    assert len(pids) == 40 and {"P0001", "P0002", "P0003"} <= pids
    assert all(p["plan_id"] in plans and p["pcp_provider_id"] in provs for p in data["patients"])
    assert all(m["patient_id"] in pids for m in data["medications"])
    assert all(a["patient_id"] in pids for a in data["appointments"] if a["patient_id"])
    slot_ids = [a["slot_id"] for a in data["appointments"]]
    assert len(slot_ids) == len(set(slot_ids))
    assert all(dt.datetime.fromisoformat(a["start_time"]).weekday() < 5 for a in data["appointments"])


def test_scripted_patients_are_stable(data):
    p1_appts = [a for a in data["appointments"] if a["patient_id"] == "P0001"]
    assert [a["slot_id"] for a in p1_appts] == ["S-PR01-20261218-1030"]
    assert not [a for a in data["appointments"] if a["patient_id"] == "P0003"]
    inr = [r for r in data["lab_results"] if r["patient_id"] == "P0001" and r["test_name"] == "INR"][0]
    assert inr["value"] == 3.4 and inr["flag"] == "H"


def test_benefit_categories_identical_across_plans(data):
    cats = {}
    for b in data["benefits"]:
        cats.setdefault(b["plan_id"], set()).add(b["service_category"])
    assert len({frozenset(v) for v in cats.values()}) == 1
    assert all(i["drug_a"] == i["drug_a"].lower() and i["drug_b"] == i["drug_b"].lower() for i in data["drug_interactions"])


def test_typed_rows_follow_schema(data):
    rows = dg.typed_rows("appointments", data["appointments"][:3])
    assert len(rows[0]) == len(dg.TABLE_SCHEMAS["appointments"].split(","))
    assert isinstance(rows[0][4], dt.datetime)
    labs = dg.typed_rows("lab_results", data["lab_results"][:1])
    assert isinstance(labs[0][7], dt.date)
    assert set(dg.TABLE_SCHEMAS) <= set(data)


def test_chunk_text_packs_paragraphs():
    text = "\n\n".join(["a" * 100, "b" * 100, "c" * 450])
    chunks = chunk_text(text, max_chars=250)
    assert chunks[0] == "a" * 100 + "\n\n" + "b" * 100
    assert all(len(c) <= 250 for c in chunks)
    assert "".join(chunks).replace("\n", "").count("c") == 450
    with pytest.raises(ValueError):
        chunk_text("x", max_chars=10)


def test_build_chunks_metadata(data, chunks):
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert {c["doc_id"] for c in chunks} == {d["doc_id"] for d in data["documents"]}
    assert all(c["plan_id"] == "ALL" for c in chunks if c["doc_type"] == "drug_label")
    assert {c["plan_id"] for c in chunks if c["doc_type"] == "plan_document"} == {"GOLD", "SILVER", "BRONZE"}
    assert all(c["chunk_text"].startswith(c["title"]) for c in build_chunks(data["documents"][:2]))

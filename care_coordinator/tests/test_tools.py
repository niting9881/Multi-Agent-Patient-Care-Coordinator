"""Patient-scoped tools: no cross-patient access, booking guard, audit log."""

import json

import pytest
from conftest import TODAY

from carecoord.retrieval import KeywordRetriever
from carecoord.tools import AGENTS, Session, build_tools


@pytest.fixture
def make(backend, chunks):
    def _make(pid="P0001"):
        s = Session(patient_id=pid, today=TODAY)
        tools = build_tools(backend, KeywordRetriever(chunks), s)
        return s, {t.name: t for ts in tools.values() for t in ts}, tools
    return _make


def test_tool_groups_and_no_patient_id_argument(make):
    _, by_name, tools = make()
    assert list(tools) == AGENTS
    assert sum(len(v) for v in tools.values()) == 10
    for t in by_name.values():
        assert "patient_id" not in t.args
        assert t.description


def test_all_patient_reads_use_session_patient(make, backend):
    _, by_name, _ = make("P0002")
    by_name["get_my_profile"].invoke({})
    by_name["get_my_lab_results"].invoke({"test_name": "HbA1c"})
    by_name["get_my_medications"].invoke({})
    by_name["get_my_appointments"].invoke({})
    scoped = [p for n, p in backend.calls if "p_patient_id" in p]
    assert scoped and all(p["p_patient_id"] == "P0002" for p in scoped)


def test_lab_filter_and_interactions(make):
    _, by_name, _ = make("P0001")
    labs = json.loads(by_name["get_my_lab_results"].invoke({"test_name": "inr"}))
    assert [r["test_name"] for r in labs] == ["INR"]
    res = json.loads(by_name["check_interactions_with_my_medications"].invoke({"new_drugs": ["Ibuprofen"]}))
    assert "warfarin" in res["checked_drugs"] and "ibuprofen" in res["checked_drugs"]
    assert {(i["drug_a"], i["severity"]) for i in res["interactions"]} >= {("warfarin", "major")}


def test_booking_requires_offered_slot(make, backend):
    s, by_name, _ = make("P0003")
    refused = json.loads(by_name["book_appointment"].invoke({"slot_id": "S-PR05-20261214-0900", "reason": "rash"}))
    assert refused["booked"] is False and "not offered" in refused["error"]
    bad = json.loads(by_name["book_appointment"].invoke({"slot_id": "DROP TABLE", "reason": "x"}))
    assert bad["booked"] is False
    slots = json.loads(by_name["find_open_appointment_slots"].invoke({"specialty": "dermatology"}))
    assert slots and all(x["specialty"] == "Dermatology" for x in slots)
    first = slots[0]["slot_id"]
    assert json.loads(by_name["book_appointment"].invoke({"slot_id": first, "reason": "rash"}))["booked"] is True
    again = json.loads(by_name["book_appointment"].invoke({"slot_id": first, "reason": "rash"}))
    assert again["booked"] is False and "no longer available" in again["error"]
    booked = [a for a in backend.data["appointments"] if a["slot_id"] == first][0]
    assert booked["patient_id"] == "P0003"


def test_invalid_specialty_and_date(make):
    s, by_name, _ = make()
    err = json.loads(by_name["find_open_appointment_slots"].invoke({"specialty": "Astrology"}))
    assert "Unknown specialty" in err["error"]
    err2 = json.loads(by_name["find_open_appointment_slots"].invoke({"specialty": "Cardiology", "from_date": "next week"}))
    assert "error" in err2
    assert s.tool_log[-1]["ok"] is False


def test_benefits_use_own_plan_with_fallback(make):
    _, by_name, _ = make("P0002")  # SILVER
    rows = json.loads(by_name["get_my_plan_benefit"].invoke({"service_category": "specialist"}))
    assert rows == [r for r in rows if r["plan_id"] == "SILVER"] and rows[0]["in_network_cost"] == "$60 copay"
    all_rows = json.loads(by_name["get_my_plan_benefit"].invoke({"service_category": "acupuncture"}))
    assert len(all_rows) == 9
    docs = json.loads(by_name["search_my_plan_documents"].invoke({"question": "appeal denied claim"}))
    assert docs and all(d["plan_id"] == "SILVER" for d in docs)


def test_tool_log_records_every_call(make):
    s, by_name, _ = make()
    by_name["get_my_profile"].invoke({})
    by_name["search_drug_information"].invoke({"question": "warfarin missed dose"})
    assert [e["tool"] for e in s.tool_log] == ["get_my_profile", "search_drug_information"]
    assert all(e["ok"] for e in s.tool_log)

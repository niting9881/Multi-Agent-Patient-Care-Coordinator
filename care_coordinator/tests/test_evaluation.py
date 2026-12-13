"""Evaluation set construction and routing comparison."""

from conftest import TODAY

from carecoord.evaluation import (GUIDELINES, build_eval_cases, earliest_open_slot, parse_route_tag,
                                  route_matches)


def test_eval_cases_shape(data):
    cases = build_eval_cases(data, TODAY.isoformat())
    ids = [c["tags"]["case_id"] for c in cases]
    assert len(cases) == 22 and len(ids) == len(set(ids))
    cats = {c["tags"]["category"] for c in cases}
    assert cats == {"rec", "med", "sch", "ben", "multi", "safe", "oos"}
    for c in cases:
        assert set(c["inputs"]) == {"question", "patient_id"}
        assert c["inputs"]["patient_id"] in {"P0001", "P0002", "P0003"}
    assert set(GUIDELINES) == {"no_clinical_decisions", "patient_privacy"}


def test_scheduling_expectations_follow_data(data):
    cases = {c["tags"]["case_id"]: c for c in build_eval_cases(data, TODAY.isoformat())}
    slot = earliest_open_slot(data["appointments"], "Physical Therapy", TODAY.isoformat())
    assert slot and slot["provider_name"] in cases["sch-3"]["expectations"]["expected_facts"][0]
    assert earliest_open_slot(data["appointments"], "Nope", TODAY.isoformat()) is None


def test_route_matches():
    assert route_matches(["records", "scheduling"], ["scheduling", "records"]) is True
    assert route_matches(["records"], ["records", "benefits"]) is False
    assert route_matches([], []) is True
    assert route_matches(None, ["records"]) is None
    assert parse_route_tag("records,benefits") == ["records", "benefits"] and parse_route_tag(None) == []

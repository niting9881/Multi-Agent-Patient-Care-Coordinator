"""Shared fixtures: generated data, an in-memory backend that emulates the UC functions, and a
scripted fake chat model. No Spark, network or LLM is needed to run the suite."""

import copy
import os
import sys
from datetime import date

import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from carecoord import data_generator as dg  # noqa: E402
from carecoord.backends import Backend  # noqa: E402
from carecoord.documents import build_chunks  # noqa: E402

TODAY = date(2026, 12, 12)


class FakeBackend(Backend):
    """Python re-implementation of the UC table functions over the generated data."""

    def __init__(self, data):
        super().__init__("cat", "sch")
        self.data = copy.deepcopy(data)
        self.calls = []

    def call_function(self, name, params, types=None):
        self.calls.append((name, dict(params)))
        d = self.data
        if name == "get_patient_profile":
            plans = {p["plan_id"]: p["plan_name"] for p in d["plans"]}
            provs = {p["provider_id"]: p["provider_name"] for p in d["providers"]}
            return [{"patient_id": p["patient_id"], "full_name": f"{p['first_name']} {p['last_name']}", "dob": p["dob"],
                     "conditions": p["conditions"], "plan_id": p["plan_id"], "plan_name": plans[p["plan_id"]],
                     "pcp_name": provs[p["pcp_provider_id"]]} for p in d["patients"] if p["patient_id"] == params["p_patient_id"]]
        if name == "get_recent_labs":
            rows = [r for r in d["lab_results"] if r["patient_id"] == params["p_patient_id"]]
            return sorted([{k: v for k, v in r.items() if k != "patient_id"} for r in rows], key=lambda r: r["collected_date"], reverse=True)[:20]
        if name == "get_active_medications":
            return [{"drug_name": r["drug_name"], "dose": r["dose"], "frequency": r["frequency"]}
                    for r in d["medications"] if r["patient_id"] == params["p_patient_id"] and r["status"] == "active"]
        if name == "check_drug_interactions":
            drugs = {x.strip() for x in params["p_drugs"].lower().split(",")}
            return [dict(i) for i in d["drug_interactions"] if i["drug_a"] in drugs and i["drug_b"] in drugs]
        if name == "get_upcoming_appointments":
            return sorted([{k: a[k] for k in ("slot_id", "provider_name", "specialty", "start_time", "reason")}
                           for a in d["appointments"] if a["patient_id"] == params["p_patient_id"] and a["status"] == "booked"],
                          key=lambda a: a["start_time"])
        if name == "find_open_slots":
            rows = [a for a in d["appointments"] if a["specialty"].lower() == params["p_specialty"].lower()
                    and a["status"] == "open" and a["start_time"] >= params["p_from_date"]]
            return [{k: a[k] for k in ("slot_id", "provider_name", "specialty", "start_time")} for a in sorted(rows, key=lambda a: a["start_time"])[:6]]
        if name == "get_plan_benefits":
            cat = (params["p_service_category"] or "").lower()
            return [dict(b) for b in d["benefits"] if b["plan_id"] == params["p_plan_id"] and cat in b["service_category"].lower()]
        raise KeyError(name)

    def book_slot(self, slot_id, patient_id, reason):
        self.calls.append(("book_slot", {"slot_id": slot_id, "patient_id": patient_id}))
        for a in self.data["appointments"]:
            if a["slot_id"] == slot_id and a["status"] == "open":
                a.update(status="booked", patient_id=patient_id, reason=reason)
                return True
        return False


@pytest.fixture(scope="session")
def data():
    return dg.generate(n_patients=40, seed=11)


@pytest.fixture
def backend(data):
    return FakeBackend(data)


@pytest.fixture(scope="session")
def chunks(data):
    return build_chunks(data["documents"])

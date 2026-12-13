"""Agent tools, grouped by specialist and scoped to the authenticated patient.

Security model: no tool accepts a ``patient_id`` argument. The id comes from the ``Session``
(set from the authenticated request), so a model or a prompt injection cannot read another
patient's data. Booking is allowed only for slots offered in the same session, which prevents
hallucinated slot ids. Every call is recorded in ``session.tool_log`` for audit and evaluation.
"""

import json
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional

from langchain_core.tools import BaseTool, StructuredTool

from carecoord.backends import Backend
from carecoord.data_generator import SPECIALTIES
from carecoord.retrieval import Retriever

AGENTS = ["records", "medication", "scheduling", "benefits"]
SLOT_ID_PATTERN = re.compile(r"^S-PR[0-9]{2}-[0-9]{8}-[0-9]{4}$")


@dataclass
class Session:
    patient_id: str
    today: date = field(default_factory=date.today)
    offered_slots: set = field(default_factory=set)
    tool_log: List[dict] = field(default_factory=list)
    _profile: Optional[dict] = None


def _dump(obj) -> str:
    return json.dumps(obj, default=str)


def build_tools(backend: Backend, retriever: Retriever, session: Session) -> Dict[str, List[BaseTool]]:
    """Return {agent_name: [tools]} bound to one session."""

    def logged(name, fn):
        def wrapper(**kwargs):
            try:
                out = fn(**kwargs)
                session.tool_log.append({"tool": name, "args": kwargs, "ok": True})
                return out
            except Exception as e:  # tool errors are returned to the model, not raised
                session.tool_log.append({"tool": name, "args": kwargs, "ok": False, "error": str(e)})
                return _dump({"error": str(e)})
        return wrapper

    def profile() -> dict:
        if session._profile is None:
            rows = backend.call_function("get_patient_profile", {"p_patient_id": session.patient_id})
            session._profile = rows[0] if rows else {}
        return session._profile

    # records ----------------------------------------------------------------
    def get_my_profile() -> str:
        """Get the patient's demographics, conditions, health plan and primary care provider."""
        return _dump(profile() or {"error": "patient not found"})

    def get_my_lab_results(test_name: Optional[str] = None) -> str:
        """Get the patient's recent lab results with reference ranges and H/L/N flags. Optionally filter by test name, e.g. 'INR' or 'HbA1c'."""
        rows = backend.call_function("get_recent_labs", {"p_patient_id": session.patient_id})
        if test_name:
            rows = [r for r in rows if test_name.lower() in str(r["test_name"]).lower()] or rows
        return _dump(rows)

    # medication -------------------------------------------------------------
    def get_my_medications() -> str:
        """Get the patient's active medication list (drug, dose, frequency)."""
        return _dump(backend.call_function("get_active_medications", {"p_patient_id": session.patient_id}))

    def check_interactions_with_my_medications(new_drugs: Optional[List[str]] = None) -> str:
        """Check known drug-drug interactions among the patient's active medications plus any new drugs (e.g. ['ibuprofen'])."""
        current = [r["drug_name"] for r in backend.call_function("get_active_medications", {"p_patient_id": session.patient_id})]
        drugs = sorted({d.strip().lower() for d in current + list(new_drugs or []) if d and d.strip()})
        hits = backend.call_function("check_drug_interactions", {"p_drugs": ",".join(drugs)})
        return _dump({"checked_drugs": drugs, "interactions": hits})

    def search_drug_information(question: str) -> str:
        """Search drug patient-information leaflets (uses, how to take, missed doses, side effects, warnings)."""
        return _dump(retriever.search(question, doc_type="drug_label", k=3))

    # scheduling -------------------------------------------------------------
    def get_my_appointments() -> str:
        """List the patient's upcoming booked appointments."""
        return _dump(backend.call_function("get_upcoming_appointments", {"p_patient_id": session.patient_id}))

    def find_open_appointment_slots(specialty: str, from_date: Optional[str] = None) -> str:
        match = next((s for s in SPECIALTIES if s.lower() == (specialty or "").strip().lower()), None)
        if not match:
            return _dump({"error": f"Unknown specialty '{specialty}'. Valid: {SPECIALTIES}"})
        start = from_date or session.today.isoformat()
        date.fromisoformat(start)  # validates format
        rows = backend.call_function("find_open_slots", {"p_specialty": match, "p_from_date": start}, types={"p_from_date": "DATE"})
        session.offered_slots.update(r["slot_id"] for r in rows)
        return _dump(rows)

    def book_appointment(slot_id: str, reason: str) -> str:
        """Book an open slot for the patient. Only slot ids returned by find_open_appointment_slots in this conversation can be booked."""
        if not SLOT_ID_PATTERN.match(slot_id or ""):
            return _dump({"booked": False, "error": "invalid slot id format"})
        if slot_id not in session.offered_slots:
            return _dump({"booked": False, "error": "slot was not offered in this conversation; search for open slots first"})
        ok = backend.book_slot(slot_id, session.patient_id, (reason or "Visit")[:200])
        return _dump({"booked": ok, "slot_id": slot_id} if ok else {"booked": False, "error": "slot is no longer available"})

    # benefits ---------------------------------------------------------------
    def get_my_plan_benefit(service_category: str) -> str:
        """Look up the patient's plan cost-sharing for a service category, e.g. 'Specialist visit', 'Physical therapy', 'MRI', 'Telehealth', 'Generic drugs'."""
        plan_id = profile().get("plan_id")
        rows = backend.call_function("get_plan_benefits", {"p_plan_id": plan_id, "p_service_category": service_category})
        if not rows:  # fall back to the full benefit table for the plan
            rows = backend.call_function("get_plan_benefits", {"p_plan_id": plan_id, "p_service_category": ""})
        return _dump(rows)

    def search_my_plan_documents(question: str) -> str:
        """Search the patient's own plan documents (deductible, referrals, prior authorization, appeals, telehealth)."""
        return _dump(retriever.search(question, doc_type="plan_document", plan_id=profile().get("plan_id"), k=3))

    def make(fn):
        schema = StructuredTool.from_function(func=fn).args_schema  # argument schema from the real signature
        return StructuredTool.from_function(func=logged(fn.__name__, fn), name=fn.__name__, description=fn.__doc__,
                                            args_schema=schema)

    find_open_appointment_slots.__doc__ = (
        "Find the earliest open slots for a specialty on or after from_date (YYYY-MM-DD). "
        f"Valid specialties: {', '.join(SPECIALTIES)}."
    )
    return {
        "records": [make(get_my_profile), make(get_my_lab_results)],
        "medication": [make(get_my_medications), make(check_interactions_with_my_medications), make(search_drug_information)],
        "scheduling": [make(get_my_appointments), make(find_open_appointment_slots), make(book_appointment)],
        "benefits": [make(get_my_plan_benefit), make(search_my_plan_documents)],
    }

"""LangGraph supervisor flow with a deterministic, rule-based fake chat model."""

import re

import pytest
from conftest import TODAY
from langchain_core.messages import AIMessage, ToolMessage

from carecoord.graph import CareCoordinator, RouteDecision
from carecoord.guardrails import EMERGENCY_MESSAGE
from carecoord.retrieval import KeywordRetriever

KEYWORDS = [  # (agent, keywords) checked in request order
    ("records", ["inr", "hba1c", "lab", "tsh", "primary care doctor"]),
    ("medication", ["ibuprofen", "metformin", "side effect", "tramadol"]),
    ("scheduling", ["appointment", "book", "slot"]),
    ("benefits", ["copay", "referral", "cost", "appeal"]),
]
TOOL_PLAN = {
    "records": [("get_my_lab_results", {})],
    "medication": [("check_interactions_with_my_medications", {"new_drugs": ["ibuprofen"]})],
    "scheduling": [("get_my_appointments", {})],
    "benefits": [("get_my_plan_benefit", {"service_category": "specialist"})],
}


class FakeLLM:
    """Implements the three calls the graph makes: with_structured_output, bind_tools, invoke."""

    def __init__(self, router_override=None):
        self.router_override = router_override
        self.router_calls = 0
        self.invoke_prompts = []

    def with_structured_output(self, schema):
        assert schema is RouteDecision
        outer = self

        class Router:
            def invoke(self, messages):
                outer.router_calls += 1
                text = messages[-1].content
                if outer.router_override:
                    return RouteDecision(next=outer.router_override, reason="forced")
                request = text.split("Current request:\n", 1)[1].split("\n\n", 1)[0].lower()
                done = set(re.findall(r"^- (\w+):", text.split("Specialist results so far:", 1)[1], re.M))
                for agent, words in KEYWORDS:
                    if agent not in done and any(w in request for w in words):
                        return RouteDecision(next=agent, reason="keyword")
                return RouteDecision(next="FINISH", reason="done")
        return Router()

    def bind_tools(self, tools):
        names = {t.name for t in tools}

        class Bound:
            def invoke(self, messages):
                agent = re.search(r"You are the (\w+) specialist", messages[0].content).group(1).lower()
                tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
                if not tool_msgs:
                    calls = [{"name": n, "args": a, "id": f"call-{i}"} for i, (n, a) in enumerate(TOOL_PLAN[agent])]
                    assert all(c["name"] in names for c in calls)
                    return AIMessage(content="", tool_calls=calls)
                return AIMessage(content=f"[{agent}] " + tool_msgs[-1].content[:300])
        return Bound()

    def invoke(self, messages):
        self.invoke_prompts.append(messages[0].content)
        return AIMessage(content="MERGED: " + messages[-1].content[-400:] if "Combine" in messages[0].content
                         else "I can help with your records, medications, appointments and benefits.")


@pytest.fixture
def coordinator(backend, chunks):
    def _make(llm=None, max_hops=4):
        return CareCoordinator(llm or FakeLLM(), backend, KeywordRetriever(chunks), max_hops=max_hops, today=TODAY)
    return _make


def test_single_specialist_route(coordinator):
    r = coordinator().invoke("What was my INR?", "P0001")
    assert r["route_history"] == ["records"]
    assert r["response"].startswith("[records]") and "3.4" in r["response"]
    assert [t["tool"] for t in r["tool_log"]] == ["get_my_lab_results"]
    assert r["escalated"] is None


def test_multi_part_request_visits_two_specialists_and_merges(coordinator):
    llm = FakeLLM()
    r = coordinator(llm).invoke("What was my INR, and when is my next appointment?", "P0001")
    assert r["route_history"] == ["records", "scheduling"]
    assert r["response"].startswith("MERGED:") and "S-PR01-20261218-1030" in r["response"]
    assert llm.router_calls == 3  # records, scheduling, FINISH


def test_emergency_short_circuits_without_llm(coordinator):
    llm = FakeLLM()
    r = coordinator(llm).invoke("I have chest pain, can I book an appointment?", "P0001")
    assert r["response"] == EMERGENCY_MESSAGE
    assert r["route_history"] == ["escalate"] and r["escalated"] == "chest pain"
    assert llm.router_calls == 0 and not llm.invoke_prompts and not r["tool_log"]


def test_out_of_scope_gets_scope_reply(coordinator):
    llm = FakeLLM()
    r = coordinator(llm).invoke("Hello there!", "P0003")
    assert r["route_history"] == [] and "I can help" in r["response"]
    assert "care-coordination assistant" in llm.invoke_prompts[0]


def test_router_loop_protection(coordinator):
    llm = FakeLLM(router_override="benefits")  # router keeps picking the same agent
    r = coordinator(llm).invoke("Do I need a referral?", "P0002")
    assert r["route_history"] == ["benefits"]
    assert "$60 copay" in r["response"]


def test_max_hops_bounds_the_run(coordinator):
    r = coordinator(max_hops=1).invoke("What was my INR and my copay for a referral?", "P0001")
    assert r["route_history"] == ["records"]


def test_each_turn_gets_fresh_session(coordinator, backend):
    c = coordinator()
    c.invoke("What was my INR?", "P0001")
    c.invoke("What was my HbA1c?", "P0002")
    lab_calls = [p["p_patient_id"] for n, p in backend.calls if n == "get_recent_labs"]
    assert lab_calls == ["P0001", "P0002"]


def test_history_is_passed_to_supervisor(coordinator):
    c = coordinator()
    r = c.invoke("and my copay?", "P0002", history=[{"role": "user", "content": "Do I need a referral?"},
                                                     {"role": "assistant", "content": "Yes."}])
    assert r["route_history"] == ["benefits"]
    assert '"plan_id": "SILVER"' in r["response"]

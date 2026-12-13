r"""LangGraph supervisor multi-agent system for patient care coordination.

Flow::

    START -> guardrail --emergency--> finalize -> END
                 \--> supervisor <-> {records | medication | scheduling | benefits}
                          \--FINISH--> finalize -> END

* guardrail: deterministic red-flag check (no LLM) that escalates emergencies.
* supervisor: structured-output router (``RouteDecision``). Picks one specialist at a time, so
  multi-part requests are handled step by step. Bounded by ``max_hops`` and loop protection.
* specialists: tool-calling loops with their own prompt and patient-scoped tools.
* finalize: returns the single specialist answer, merges several answers, or answers out-of-scope
  messages with a scope reminder.

Every node builds its prompt from plain state (system message + one human message), so the graph
works with any chat model and can be unit tested with a scripted fake model.
"""

import json
import operator
from datetime import date
from typing import Annotated, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from carecoord.guardrails import EMERGENCY_MESSAGE, detect_emergency
from carecoord.tools import AGENTS, Session, build_tools


class RouteDecision(BaseModel):
    next: Literal["records", "medication", "scheduling", "benefits", "FINISH"] = Field(
        description="The specialist that should act next, or FINISH when every part of the request is answered or out of scope.")
    reason: str = Field(description="One short sentence explaining the choice.")


class CareState(TypedDict, total=False):
    request: str
    history: str
    results: Annotated[List[dict], operator.add]
    route_history: Annotated[List[str], operator.add]
    next: str
    hops: int
    escalated: Optional[str]
    final_answer: str


COMMON_RULES = (
    "Rules: use only facts returned by your tools; if something is not available, say so. Never diagnose, and never "
    "advise starting, stopping or changing a medication or dose; refer those decisions to the patient's clinician or "
    "pharmacist. Only discuss the signed-in patient; refuse requests about anyone else. Be concise (under 120 words) "
    "and write directly to the patient. Today is {today}."
)

SPECIALIST_PROMPTS = {
    "records": (
        "You are the Records specialist. You answer questions about the patient's own health record: profile, "
        "conditions, primary care provider, plan name, and lab results. Explain lab values in plain language, give the "
        "reference range and whether the value is high, low or normal, and suggest discussing abnormal results with "
        "their clinician."
    ),
    "medication": (
        "You are the Medication specialist. You answer questions about the patient's active medications, drug "
        "information from patient leaflets (name the leaflet you used), and drug interactions. When the patient asks "
        "about taking another drug, always run the interaction check including that drug."
    ),
    "scheduling": (
        "You are the Scheduling specialist. You list the patient's upcoming appointments, find open slots, and book "
        "appointments. Book only when the patient explicitly asks you to book or schedule a specific option (for "
        "example 'book the earliest one'); otherwise list up to three options with date, time and provider and ask "
        "which one to book. Use specialty names exactly as listed in the tool description."
    ),
    "benefits": (
        "You are the Benefits specialist. You answer coverage and cost questions using the patient's own plan benefit "
        "tool and plan documents. Quote cost-sharing exactly as returned, mention prior authorization, referral or visit "
        "limits when they apply, and note that final costs depend on claims processing."
    ),
}

SUPERVISOR_PROMPT = (
    "You are the supervisor of a patient care-coordination assistant. Route the patient's request to specialists, "
    "one at a time:\n"
    "- records: the patient's profile, conditions, primary care provider and lab results\n"
    "- medication: the patient's medications, drug information, side effects, missed doses, drug interactions\n"
    "- scheduling: the patient's appointments, open slots, booking\n"
    "- benefits: insurance coverage, copays, deductibles, referrals, prior authorization, appeals\n"
    "Choose the specialist for the first part of the request that has no specialist result yet. Choose FINISH when "
    "every part has a result, or when the request is outside these areas (greetings, general questions, requests "
    "about other people). Never choose a specialist that already has a result."
)

MERGE_PROMPT = (
    "Combine the specialist answers below into one concise reply to the patient. Keep every fact, number, date and "
    "safety advice exactly as written; do not add new facts. Use short paragraphs or bullets."
)

OUT_OF_SCOPE_PROMPT = (
    "You are a patient care-coordination assistant. You can help the signed-in patient with their health record and "
    "lab results, medications, appointments, and insurance benefits. Reply briefly and politely. If the request is "
    "about another person or outside these areas, explain what you can help with. Do not answer medical questions "
    "from your own knowledge and do not reveal any data."
)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content blocks
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def _results_text(results: List[dict]) -> str:
    return "\n".join(f"- {r['agent']}: {r['answer']}" for r in results) or "none"


def build_graph(llm, tools_by_agent: Dict[str, list], today: date, max_hops: int = 4, max_tool_iterations: int = 6):
    """Compile the supervisor graph for one session's tools."""
    router = llm.with_structured_output(RouteDecision)
    rules = COMMON_RULES.format(today=today.isoformat())

    def guardrail(state: CareState):
        flag = detect_emergency(state["request"])
        return {"escalated": flag, "route_history": ["escalate"] if flag else []}

    def supervisor(state: CareState):
        hops = state.get("hops", 0)
        done = {r["agent"] for r in state.get("results", [])}
        if hops >= max_hops:
            return {"next": "FINISH"}
        prompt = (f"Earlier conversation:\n{state.get('history') or 'none'}\n\nCurrent request:\n{state['request']}\n\n"
                  f"Specialist results so far:\n{_results_text(state.get('results', []))}")
        decision = router.invoke([SystemMessage(SUPERVISOR_PROMPT), HumanMessage(prompt)])
        nxt = decision.next if decision.next not in done else "FINISH"
        return {"next": nxt, "hops": hops + 1}

    def make_specialist(agent: str):
        tools = tools_by_agent[agent]
        by_name = {t.name: t for t in tools}
        bound = llm.bind_tools(tools)
        system = f"{SPECIALIST_PROMPTS[agent]}\n\n{rules}"

        def node(state: CareState):
            other = _results_text(state.get("results", []))
            msgs = [SystemMessage(system), HumanMessage(
                f"Earlier conversation:\n{state.get('history') or 'none'}\n\nPatient request:\n{state['request']}\n\n"
                f"Answers already given by other specialists (do not repeat them):\n{other}\n\n"
                f"Answer only the part of the request that belongs to the {agent} specialist.")]
            answer = "I could not complete this request."
            for _ in range(max_tool_iterations):
                ai = bound.invoke(msgs)
                msgs.append(ai)
                calls = getattr(ai, "tool_calls", None) or []
                if not calls:
                    answer = _text(ai.content).strip() or answer
                    break
                for call in calls:
                    tool = by_name.get(call["name"])
                    out = tool.invoke(call.get("args") or {}) if tool else json.dumps({"error": f"unknown tool {call['name']}"})
                    msgs.append(ToolMessage(content=str(out), tool_call_id=call["id"]))
            return {"results": [{"agent": agent, "answer": answer}], "route_history": [agent]}

        return node

    def finalize(state: CareState):
        if state.get("escalated"):
            return {"final_answer": EMERGENCY_MESSAGE}
        results = state.get("results", [])
        if not results:
            ai = llm.invoke([SystemMessage(OUT_OF_SCOPE_PROMPT), HumanMessage(state["request"])])
            return {"final_answer": _text(ai.content).strip()}
        if len(results) == 1:
            return {"final_answer": results[0]["answer"]}
        ai = llm.invoke([SystemMessage(MERGE_PROMPT), HumanMessage(
            f"Patient request:\n{state['request']}\n\nSpecialist answers:\n{_results_text(results)}")])
        return {"final_answer": _text(ai.content).strip()}

    g = StateGraph(CareState)
    g.add_node("guardrail", guardrail)
    g.add_node("supervisor", supervisor)
    g.add_node("finalize", finalize)
    for agent in AGENTS:
        g.add_node(agent, make_specialist(agent))
        g.add_edge(agent, "supervisor")
    g.add_edge(START, "guardrail")
    g.add_conditional_edges("guardrail", lambda s: "finalize" if s.get("escalated") else "supervisor",
                            ["finalize", "supervisor"])
    g.add_conditional_edges("supervisor", lambda s: "finalize" if s["next"] == "FINISH" else s["next"],
                            AGENTS + ["finalize"])
    g.add_edge("finalize", END)
    return g.compile()


class CareCoordinator:
    """Entry point: one call = one patient turn. Builds session-scoped tools and runs the graph."""

    def __init__(self, llm, backend, retriever, max_hops: int = 4, today: Optional[date] = None):
        self.llm, self.backend, self.retriever = llm, backend, retriever
        self.max_hops = max_hops
        self.today = today

    def invoke(self, request: str, patient_id: str, history: Optional[List[dict]] = None) -> dict:
        session = Session(patient_id=patient_id, today=self.today or date.today())
        graph = build_graph(self.llm, build_tools(self.backend, self.retriever, session), session.today, self.max_hops)
        history_text = "\n".join(f"{m['role']}: {m['content']}" for m in (history or []))
        state = graph.invoke({"request": request, "history": history_text, "results": [], "route_history": [], "hops": 0})
        return {
            "response": state["final_answer"],
            "route_history": state.get("route_history", []),
            "escalated": state.get("escalated"),
            "tool_log": session.tool_log,
        }

"""LangGraph version: classify -> specialist -> critic loop -> human review -> finalize."""
import json
import operator
import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from common.guardrails import POLICY, check_draft, rules_for
from common.schemas import PetitionDecision, PetitionType

MODEL = "qwen2.5:7b"
llm = ChatOllama(model=MODEL, temperature=0)
MAX_DRAFTS = 3  # 1 first draft + at most 2 automated revisions
TYPES = list(POLICY["categories"])
LOG = Path(__file__).parent / "runs.jsonl"


# ---------- state ----------
class State(TypedDict, total=False):
    petition: str
    petition_type: str
    draft: dict
    drafts: int                                # how many drafts written so far
    errors: list[str]                          # overwritten each critic pass
    feedback: Annotated[list[str], operator.add]  # reducer: human feedback piles up
    trail: Annotated[list[str], operator.add]     # reducer: readable audit trail
    decision: dict


# ---------- structured LLM outputs ----------
class Category(BaseModel):
    petition_type: PetitionType


class Draft(BaseModel):
    recommended_action: Literal["approve", "reject", "escalate"]
    policy_citation: str
    decision_memo: str


class Verdict(BaseModel):
    reason: str  # listed first so the model reasons before it commits to ok
    ok: bool


# ---------- nodes ----------
def classify(s: State) -> Command[PetitionType]:
    cats = "\n".join(f"- {k}: {v['description']}" for k, v in POLICY["categories"].items())
    t = llm.with_structured_output(Category).invoke(
        f"Classify this student petition into one category.\n{cats}\n\nPetition: {s['petition']}"
    ).petition_type
    return Command(goto=t, update={"petition_type": t, "drafts": 0, "trail": [f"classify -> {t}"]})


def specialist(ptype: str):
    """One handler per category; it only ever sees that category's clauses."""

    def node(s: State):
        notes = s.get("errors", []) + s.get("feedback", [])[-1:]
        fix = f"\nFix these problems from your last draft: {notes}\nLast draft: {s['draft']}" if notes else ""
        d = llm.with_structured_output(Draft).invoke(
            f"You handle {ptype} petitions at a university Programs Office.\nRules:\n{rules_for(ptype)}\n\n"
            f"Petition: {s['petition']}\n\nApply the rules strictly to the facts stated. "
            "policy_citation = ONLY the single most decisive clause id, e.g. REG-XX-00, nothing else. "
            "decision_memo = a formal memo under 80 words; its first words must be 'Per ' + that same id "
            "+ ':'. Action: 'approve' if eligible, 'reject' if any rule makes it ineligible, "
            "'escalate' ONLY if a rule explicitly says escalation is mandatory."
            + fix
        )
        n = s["drafts"] + 1
        return {"draft": d.model_dump(), "drafts": n, "trail": [f"draft #{n} by {ptype} handler"]}

    return node


# critic subgraph: deterministic check first, LLM only if the format is already fine
# Narrow state on purpose: a subgraph returns all its keys, and sharing the
# parent's reducer fields (trail, feedback) would append them twice.
class CriticState(TypedDict, total=False):
    petition: str
    petition_type: str
    draft: dict
    errors: list[str]


def det_check(s: CriticState):
    d = s["draft"]
    return {"errors": check_draft(s["petition_type"], d["policy_citation"], d["decision_memo"])}


def llm_check(s: CriticState):
    d = s["draft"]
    v = llm.with_structured_output(Verdict).invoke(
        f"Rules:\n{rules_for(s['petition_type'])}\n\nPetition: {s['petition']}\n\n"
        f"Draft: action={d['recommended_action']}, cites {d['policy_citation']}, memo: {d['decision_memo']}\n\n"
        "Does the recommended action match what the rules require for these facts? "
        "Rejecting an ineligible petition is correct, so ok=true. Set ok=false ONLY if the action "
        "is wrong (e.g. approving an ineligible petition, rejecting an eligible one, escalating when no "
        "rule requires it) or disagrees with the memo (a memo that denies must have action=reject). "
        "Write one sentence of reason first."
    )
    return {"errors": [] if v.ok else [v.reason]}


_sg = StateGraph(CriticState)
_sg.add_node("deterministic", det_check)
_sg.add_node("llm_substance", llm_check)
_sg.add_edge(START, "deterministic")
_sg.add_conditional_edges("deterministic", lambda s: END if s["errors"] else "llm_substance")
_sg.add_edge("llm_substance", END)
critic = _sg.compile()


def verdict(s: State):
    return {"trail": [f"critic: {s['errors'] or 'pass'}"]}


def after_critic(s: State):
    """Loop back to the same specialist, unless the revision cap is used up."""
    return s["petition_type"] if s["errors"] and s["drafts"] < MAX_DRAFTS else "human_review"


def human_review(s: State) -> Command[Literal["finalize", *TYPES]]:
    # interrupt() freezes the graph here; on resume this node re-runs and gets the answer.
    r = interrupt({"draft": s["draft"], "unresolved_errors": s["errors"]})
    if r["action"] == "reject":  # straight back to the handler: no re-classification
        return Command(goto=s["petition_type"], update={
            "feedback": [r["feedback"]], "errors": [], "drafts": 0, "trail": ["human: reject"]})
    d = {**s["draft"], **r.get("edits", {})}
    return Command(goto="finalize", update={"draft": d, "trail": [f"human: {r['action']}"]})


def finalize(s: State):
    out = PetitionDecision(petition_type=s["petition_type"], **s["draft"])  # schema check
    return {"decision": out.model_dump(), "trail": ["finalize"]}


# ---------- graph ----------
def build():
    g = StateGraph(State)
    g.add_node("classify", classify)
    for t in TYPES:
        g.add_node(t, specialist(t))
        g.add_edge(t, "critic")
    g.add_node("critic", critic)
    g.add_node("verdict", verdict)
    g.add_node("human_review", human_review)
    g.add_node("finalize", finalize)
    g.add_edge(START, "classify")
    g.add_edge("critic", "verdict")
    g.add_conditional_edges("verdict", after_critic, [*TYPES, "human_review"])
    g.add_edge("finalize", END)
    return g.compile(checkpointer=MemorySaver())


app = build()


# ---------- runner ----------
def run(pid: str, text: str, decide):
    cfg = {"configurable": {"thread_id": pid}, "tags": ["petition-triage", "langgraph"],
           "metadata": {"petition_id": pid, "model": MODEL}}
    inp = {"petition": text}
    while True:
        for u in app.stream(inp, cfg, stream_mode="updates"):
            with LOG.open("a", encoding="utf-8") as f:  # local telemetry
                f.write(json.dumps({"thread": pid, "node": list(u)[0]}) + "\n")
        st = app.get_state(cfg)
        if not st.next:
            return st.values
        inp = Command(resume=decide(st.tasks[0].interrupts[0].value))


def ask_human(req: dict) -> dict:
    print("\n--- HUMAN REVIEW ---\n", json.dumps(req, indent=2))
    c = input("[a]pprove / [e]dit memo / [r]eject with feedback: ").strip().lower()
    if c == "e":
        return {"action": "edit", "edits": {"decision_memo": input("new memo: ")}}
    if c == "r":
        return {"action": "reject", "feedback": input("feedback: ")}
    return {"action": "approve"}


if __name__ == "__main__":
    samples = {p["petition_id"]: p for p in POLICY["sample_petitions"]}
    p = samples[sys.argv[1]] if len(sys.argv) > 1 else next(iter(samples.values()))
    out = run(p["petition_id"], p["text"], ask_human)
    print("\n".join(out["trail"]))
    print(json.dumps(out["decision"], indent=2))

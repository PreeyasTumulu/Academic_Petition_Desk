"""CrewAI version: Flow on the outside (routing, HITL, state), Crews on the inside (LLM work)."""
import json
import os
import sys
from pathlib import Path
from typing import Literal

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")  # keep petition text local
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
sys.stdout.reconfigure(encoding="utf-8")  # CrewAI prints emoji; Windows default is cp1252
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from crewai import LLM, Agent, Crew, Task
from crewai.flow.flow import Flow, listen, or_, persist, router, start
from pydantic import BaseModel

from common.guardrails import POLICY, check_draft, rules_for
from common.review import ask_human
from common.schemas import PetitionDecision, PetitionType

CFG = Path(__file__).parent / "config"
AGENTS = yaml.safe_load((CFG / "agents.yaml").read_text(encoding="utf-8"))
TASKS = yaml.safe_load((CFG / "tasks.yaml").read_text(encoding="utf-8"))
llm = LLM(model="ollama/qwen2.5:7b", base_url="http://localhost:11434", temperature=0)
TYPES = list(POLICY["categories"])
CATEGORIES = "\n".join(f"- {k}: {v['description']}" for k, v in POLICY["categories"].items())


class Category(BaseModel):
    petition_type: PetitionType


class Verdict(BaseModel):
    reason: str  # first, so the model reasons before committing to ok
    ok: bool


class Draft(BaseModel):
    recommended_action: Literal["approve", "reject", "escalate"]
    policy_citation: str
    decision_memo: str


def guardrails(ptype: str, petition: str, seen: dict):
    """Two Task guardrails sharing one retry budget (guardrail_max_retries=2)."""

    def deterministic(out):
        d = out.pydantic
        seen["draft"] = d.model_dump()
        seen["errors"] = check_draft(ptype, d.policy_citation, d.decision_memo)
        return (False, "; ".join(seen["errors"])) if seen["errors"] else (True, out)

    def substance(out):
        d = out.pydantic
        critic = Agent(config=AGENTS["policy_critic"], llm=llm)
        v = critic.kickoff(
            f"Rules:\n{rules_for(ptype)}\n\nPetition: {petition}\n\nDraft: action={d.recommended_action}, "
            f"cites {d.policy_citation}, memo: {d.decision_memo}\n\nDoes the recommended action match what "
            "the rules require for these facts? Rejecting an ineligible petition is correct, so ok=true. "
            "Set ok=false ONLY if the action is wrong (approving an ineligible petition, rejecting an "
            "eligible one, escalating when no rule requires it) or disagrees with the memo. "
            "Write one sentence of reason first.",
            response_format=Verdict,
        ).pydantic
        seen["errors"] = [] if v.ok else [v.reason]
        return (False, v.reason) if seen["errors"] else (True, out)

    return [deterministic, substance]


class State(BaseModel):
    petition: str = ""
    petition_type: str = ""
    draft: dict = {}
    errors: list[str] = []
    feedback: str = ""
    decision: dict = {}


@persist()  # state is saved to SQLite after every step
class TriageFlow(Flow[State]):
    reviewer = staticmethod(ask_human)

    @start()
    def classify(self):
        agent = Agent(config=AGENTS["classifier"], llm=llm)
        task = Task(config=TASKS["classify"], agent=agent, output_pydantic=Category)
        out = Crew(agents=[agent], tasks=[task]).kickoff(
            inputs={"petition": self.state.petition, "categories": CATEGORIES})
        self.state.petition_type = out.pydantic.petition_type

    @router(classify)
    def route(self) -> Literal["exam_deferral", "credit_transfer", "late_course_drop"]:
        return self.state.petition_type  # the label picks the branch

    @listen(or_(*TYPES, "revise"))  # "revise" = human rejected; we do NOT go back to classify
    def draft(self):
        ptype, seen = self.state.petition_type, {}
        agent = Agent(config=AGENTS["handler"], llm=llm)
        task = Task(config=TASKS["draft"], agent=agent, output_pydantic=Draft,
                    guardrails=guardrails(ptype, self.state.petition, seen), guardrail_max_retries=2)
        fb = f"Reviewer feedback to address: {self.state.feedback}" if self.state.feedback else ""
        try:
            out = Crew(agents=[agent], tasks=[task]).kickoff(inputs={
                "category": ptype, "rules": rules_for(ptype), "petition": self.state.petition, "feedback": fb})
            self.state.draft, self.state.errors = out.pydantic.model_dump(), []
        except Exception:  # retries used up: pass the last draft and its problems to the human
            self.state.draft, self.state.errors = seen["draft"], seen["errors"]

    @router(draft)
    def human_review(self) -> Literal["revise", "approved"]:
        r = self.reviewer({"draft": self.state.draft, "unresolved_errors": self.state.errors})
        if r["action"] == "reject":
            self.state.feedback, self.state.errors = r["feedback"], []
            return "revise"
        self.state.draft = {**self.state.draft, **r.get("edits", {})}
        return "approved"

    @listen("approved")
    def finalize(self):
        out = PetitionDecision(petition_type=self.state.petition_type, **self.state.draft)
        self.state.decision = out.model_dump()
        return self.state.decision


if __name__ == "__main__":
    samples = {p["petition_id"]: p for p in POLICY["sample_petitions"]}
    p = samples[sys.argv[1]] if len(sys.argv) > 1 else next(iter(samples.values()))
    flow = TriageFlow()
    print(json.dumps(flow.kickoff(inputs={"petition": p["text"]}), indent=2))

"""Output schema shared by the LangGraph and CrewAI versions."""
from typing import Literal
from pydantic import BaseModel

PetitionType = Literal["exam_deferral", "credit_transfer", "late_course_drop"]


class PetitionDecision(BaseModel):
    petition_type: PetitionType
    recommended_action: Literal["approve", "reject", "escalate"]
    policy_citation: str   # a clause id such as REG-ED-01
    decision_memo: str     # formal memo, max 90 words

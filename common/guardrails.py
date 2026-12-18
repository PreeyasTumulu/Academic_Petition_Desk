"""Deterministic checks (no LLM). Both frameworks call check_draft()."""
import json
import re
from pathlib import Path

POLICY = json.loads((Path(__file__).parent.parent / "policies" / "PO_policies.json").read_text(encoding="utf-8"))
MAX_WORDS = POLICY["metadata"]["max_decision_memo_words"]
CLAUSE_RE = re.compile(POLICY["metadata"]["clause_id_pattern"])


def rules_for(petition_type: str) -> str:
    """Only this category's clauses go into the specialist prompt."""
    return "\n".join(f"{c['id']}: {c['rule']}" for c in POLICY["categories"][petition_type]["clauses"])


def check_draft(petition_type: str, citation: str, memo: str) -> list[str]:
    """Return a list of problems; an empty list means the draft passes."""
    errors = []
    valid_ids = {c["id"] for c in POLICY["categories"][petition_type]["clauses"]}
    words = len(memo.split())
    if words > MAX_WORDS:
        errors.append(f"memo has {words} words, limit is {MAX_WORDS}")
    if not CLAUSE_RE.fullmatch(citation):
        errors.append(f"'{citation}' is not a clause id like REG-XX-00")
    elif citation not in valid_ids:
        errors.append(f"{citation} does not belong to {petition_type}")
    elif citation not in memo:
        errors.append(f"the memo text must contain the exact string {citation}")
    return errors

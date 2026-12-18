"""Console reviewer shared by both versions: returns approve / edit / reject."""
import json


def ask_human(req: dict) -> dict:
    print("\n--- HUMAN REVIEW ---\n", json.dumps(req, indent=2))
    c = input("[a]pprove / [e]dit memo / [r]eject with feedback: ").strip().lower()
    if c == "e":
        return {"action": "edit", "edits": {"decision_memo": input("new memo: ")}}
    if c == "r":
        return {"action": "reject", "feedback": input("feedback: ")}
    return {"action": "approve"}

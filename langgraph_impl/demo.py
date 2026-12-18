"""Scripted run of the sample petitions (no typing needed). Writes runs.jsonl."""
from graph import LOG, POLICY, run

LOG.write_text("", encoding="utf-8")  # start a fresh log
samples = {p["petition_id"]: p for p in POLICY["sample_petitions"]}

# the reviewer's answers: approve the three samples, then one reject-then-approve run
for pid, p in samples.items():
    out = run(pid, p["text"], lambda req: {"action": "approve"})
    print(pid, out["decision"]["recommended_action"], out["decision"]["policy_citation"])

answers = iter([{"action": "reject", "feedback": "State the 48-hour certificate timing."}, {"action": "approve"}])
p = samples["PET-2026-101"]
out = run("PET-2026-101-reject-path", p["text"], lambda req: next(answers))
print("\n".join(out["trail"]))

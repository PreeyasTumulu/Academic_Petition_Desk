# Academic Petition Desk

Triage for student petitions (exam deferral, credit transfer, late course drop). The system classifies a
petition, drafts a decision recommendation using that category's rules, checks the draft, and pauses so a
faculty reviewer can approve, edit or reject it before it is final.

Built twice, on the same shared checks:

- `langgraph_impl/`: LangGraph version (primary)
- `crewai_impl/`: CrewAI version (Flow outside, Crew inside)

## Setup

Needs Python 3.12 and [Ollama](https://ollama.com).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5:7b
```

## Run

Pick a sample petition (`PET-2026-101`, `PET-2026-102` or `PET-2026-103`). The program shows the draft and
waits for the reviewer: `a` approve, `e` edit the memo, `r` reject with feedback.

```powershell
python langgraph_impl\graph.py PET-2026-101
python crewai_impl\flow.py PET-2026-101
```

Scripted run of all three samples plus a reject-then-approve path (writes `langgraph_impl/runs.jsonl`):

```powershell
cd langgraph_impl
python demo.py
```

## How it works

1. **Classify** the petition into one of three categories.
2. **Route** to the handler for that category. It only sees that category's clauses from `policies/PO_policies.json`.
3. **Draft** a recommendation (action, clause citation, memo).
4. **Check** it. First plain Python (memo at most 90 words, a valid clause id of the right category that
   appears in the memo), then an LLM check on whether the action matches the rules and facts.
   A failed draft is revised, at most 2 times.
5. **Human review.** The run freezes. Approve and Edit finish. Reject sends the draft back to the handler with
   the reviewer's feedback, without classifying again.
6. **Finalize** into a `PetitionDecision` (`petition_type`, `recommended_action`, `policy_citation`, `decision_memo`).

Expected results for the samples: 101 approve (REG-ED-01), 102 reject (REG-CT-02), 103 reject (REG-LD-02).
A 7B local model is not fully deterministic, so a run may differ, and the LLM check can occasionally flag a
correct draft. In that case the reviewer sees the note and decides.

## Layout

```
common/            schema, deterministic checks, console reviewer (used by both versions)
policies/          PO_policies.json (rules and sample petitions)
langgraph_impl/    graph.py, demo.py, runs.jsonl (step log)
crewai_impl/       flow.py, config/agents.yaml, config/tasks.yaml
docs/              architecture.md (diagrams), decisions.md, comparison.md
```

## Notes

- Model: `qwen2.5:7b` through Ollama, temperature 0. Change `MODEL` in `graph.py` and the `LLM(...)` line in `flow.py` to use another.
- LangGraph's checkpointer is `MemorySaver`, so a paused run lasts as long as the process.
- CrewAI's `@persist()` state is stored in SQLite under your user profile, not in this folder. CrewAI telemetry is turned off.

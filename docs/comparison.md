# Comparative architecture defense

Same problem, two frameworks. This note explains where I put deterministic Python versus LLM calls,
and what changed when I ported the LangGraph workflow to CrewAI. Row numbers like (D5) point to
`docs/decisions.md`.

## 1. Where the deterministic checks and the LLM calls sit

| Step | Deterministic Python | LLM | Reason |
|------|---------------------|-----|--------|
| Classify the petition | none | yes | Free text; the label depends on meaning |
| Pick the specialist | `Command(goto=type)` / `@router` returns the label | none | Once the label exists, routing is a lookup |
| Load the category's rules | `rules_for(type)` | none | Pure data from `PO_policies.json` |
| Draft the recommendation | none | yes | Needs to read the facts and write a memo |
| Memo at most 90 words | `check_draft` | none | One right answer; a 7B model miscounts |
| Clause id valid, right category, in the memo | `check_draft` (regex plus set lookup) | none | Same |
| Is the action right for the facts | none | yes (critic) | Needs reasoning over the petition (D2) |
| Revision cap | counter in state / `guardrail_max_retries` | none | A limit must never depend on a model |
| Approve, edit or reject | reviewer input | none | The human decides; no interpretation |
| Final schema | Pydantic `PetitionDecision` | none | Fails loudly on a bad value |

The rule I used: if a check has a single correct answer, it is code. If it needs judgment about the
petition's meaning, it is an LLM call, and a human reviews the result anyway. The deterministic check
runs first (D3), so the LLM is only asked about drafts that are already well-formed.

The tests showed why. The 7B model left the clause id out of the memo three drafts in a row, and
later wrote "Per REG-ED-01:" into the citation field. The Python check caught both every time. The LLM critic, on the
other hand, twice failed a correct draft. The Python checks never made a mistake, the LLM check did,
and that is the argument for the split.

## 2. Primitive-by-primitive mapping

| Need | LangGraph | CrewAI |
|------|-----------|--------|
| Shared state | `State` TypedDict, reducers on `feedback` and `trail` | `State` Pydantic model on `Flow[State]` |
| Branch by category | `Command(goto=...)` in `classify` | `@router` method `route` |
| Specialist per category | three nodes from `specialist(ptype)` | one agent, with `{category}` and `{rules}` filled into the YAML |
| Critic | subgraph with its own `CriticState` | two Task guardrails: Python function, then LLM agent |
| Revision cap | `drafts` counter plus `after_critic` | `guardrail_max_retries=2` |
| Human pause | `interrupt()` plus `MemorySaver`; resume with `Command(resume=...)` | `human_review` router method calling a reviewer function |
| Reject loop | `Command(goto=petition_type)` | router returns `"revise"`, `draft` listens for it |
| Save state | checkpointer, keyed by `thread_id` | `@persist()` to SQLite |
| Structured output | `with_structured_output(...)` | `output_pydantic=` on the Task |
| Config outside code | prompts live in the Python file | `agents.yaml` and `tasks.yaml` |
| Trace | tags and metadata, `runs.jsonl` | `@persist` rows; CrewAI telemetry turned off |

## 3. The tradeoff I hit when porting: who owns the revision cap

This was the clearest difference.

In **LangGraph** the cap is mine. `drafts` is a field in state, `after_critic` reads it, and the loop
stops at 3 drafts. I can print it, test it and change it. The cost is that I had to write and
explain that logic.

In **CrewAI** the cap is a parameter, `guardrail_max_retries=2`. It's one line and it covers
both guardrails together, so the "max 2 automated revisions" rule holds with no counter of my own.
The cost: the count is hidden inside the framework. When the retries run out, the Task raises
an exception, and the draft that failed is not part of the exception. I had to keep the last draft
and its errors in a dict that the guardrails fill in (`seen`), then catch the exception in
`draft` to hand that draft to the human. LangGraph needed none of that, because the failed draft was
already in state.

So: LangGraph gave me visibility and control at the price of more code. CrewAI gave me brevity at
the price of a worse failure path. For a workflow whose whole point is that a human sees what went
wrong, I would choose LangGraph, which is why it is the primary version.

## 4. Smaller porting differences

- **Pausing.** `interrupt()` freezes the graph and the checkpointer holds it, so a durable checkpointer
  (SQLite, Postgres) would let the resume happen in a different process. My CrewAI version waits on a
  prompt in the running process. The same sample gives the same decision either way, but only LangGraph's
  pause is built to survive a restart. (CrewAI also has `@human_feedback`; I did not use it, see D19.)
- **Router label names.** CrewAI rejected a router label called `"finalize"` because a method with that name
  would end up listening to itself. I renamed the label `"approved"`. LangGraph routes by node name
  and never had the clash.
- **Subgraph state.** In LangGraph a subgraph returns every key it shares with the parent, so a shared
  reducer field was appended twice. The fix was a narrow `CriticState` (D6). CrewAI has no subgraph, so
  nothing like this could happen, but nothing was drawn as a separate boundary either.
- **Diagrams.** LangGraph's auto diagram draws the critic as one box. CrewAI's `plot()` needs `Literal`
  return types on routers to show their edges. I hand-drew both in `docs/architecture.md`.
- **Windows.** CrewAI prints emoji, which crashed under the default console encoding, so the
  script forces UTF-8.

## 5. Likely questions, short answers

**Why is the word count not in the critic prompt?** Because a model can't count reliably and a
function can. Python is free and always right on this.

**Why not let the LLM decide everything?** One wrong clause id would reach the reviewer with no
warning. The deterministic layer makes that class of error impossible to miss.

**What stops an infinite revision loop?** In LangGraph, `drafts < MAX_DRAFTS` in `after_critic`. In
CrewAI, `guardrail_max_retries=2`. After that the draft goes to the human with the unresolved errors.

**What does reject do, and what does it not do?** It sends the draft back to the same specialist with
the reviewer's feedback and resets the automated-check budget. It does not run `classify` again (D11).

**What would you change for production?** A durable checkpointer, `check_draft` re-run on edited memos,
a critic for the classifier, and a larger judge model.

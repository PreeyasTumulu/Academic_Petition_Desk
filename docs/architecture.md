# Architecture

Petition triage for the Programs Office: classify, draft, check, human review, final decision.
Both implementations share `common/schemas.py` (output model), `common/guardrails.py` (deterministic
checks, policy loading) and `common/review.py` (console reviewer).

## 1. LangGraph (primary)

Solid arrows are fixed edges. Dotted arrows are conditional (`Command(goto=...)` or a conditional edge).
The red node is the human-in-the-loop pause: `interrupt()` freezes the graph and the checkpointer holds the state.

```mermaid
flowchart TD
    START([START]) --> classify

    classify -. "Command(goto=petition_type)" .-> exam_deferral
    classify -. "Command(goto=petition_type)" .-> credit_transfer
    classify -. "Command(goto=petition_type)" .-> late_course_drop

    subgraph handlers["Specialist handlers (each loaded with one category's clauses)"]
        exam_deferral["exam_deferral<br/>REG-ED-01..04"]
        credit_transfer["credit_transfer<br/>REG-CT-01..04"]
        late_course_drop["late_course_drop<br/>REG-LD-01..04"]
    end

    exam_deferral --> det
    credit_transfer --> det
    late_course_drop --> det

    subgraph critic["Policy Critic (subgraph, own CriticState)"]
        det{"deterministic check<br/>memo at most 90 words<br/>valid clause id, right category,<br/>id appears in memo"}
        llm["LLM substance check<br/>(reason first, then ok)"]
        det -- "format ok" --> llm
    end

    det -- "format errors" --> verdict
    llm --> verdict

    verdict["verdict<br/>writes trail entry"]
    verdict -. "errors and fewer than 3 drafts<br/>(max 2 automated revisions)" .-> handlers
    verdict -- "pass, or cap reached" --> human_review

    human_review{{"human_review<br/>HITL PAUSE: interrupt()"}}:::pause
    human_review -. "approve / edit" .-> finalize
    human_review -. "reject + feedback<br/>(back to handler, no re-classify)" .-> handlers

    finalize["finalize<br/>validate PetitionDecision"] --> END([END])

    classDef pause fill:#fde2e2,stroke:#c0392b,stroke-width:3px;
```

State (`State` TypedDict): `petition`, `petition_type`, `draft`, `drafts`, `errors`,
`feedback` (reducer `operator.add`), `trail` (reducer `operator.add`), `decision`.
Checkpointer: `MemorySaver`, keyed by `thread_id` (the petition id).

## 2. CrewAI (Flow outside, Crew inside)

Methods of `TriageFlow` are the outer boxes. The Crew is created inside `draft` and holds one agent and one
task. The two guardrails run in order on that task and share `guardrail_max_retries=2`.
`@persist()` saves the flow state to SQLite after each method.

```mermaid
flowchart TD
    S([kickoff]) --> classify

    subgraph c1["Classifier Crew"]
        classify["classify<br/>@start<br/>agent: classifier<br/>output_pydantic=Category"]
    end

    classify --> route
    route{"route<br/>@router<br/>returns petition_type"}
    route -. exam_deferral .-> draft
    route -. credit_transfer .-> draft
    route -. late_course_drop .-> draft

    subgraph c2["Draft Crew (agents.yaml + tasks.yaml)"]
        draft["draft<br/>@listen(types or 'revise')<br/>agent: handler<br/>output_pydantic=Draft"]
        g1{"guardrail 1<br/>deterministic<br/>check_draft()"}
        g2{"guardrail 2<br/>LLM: policy_critic agent"}
        draft --> g1
        g1 -- "pass" --> g2
        g1 -- "fail: retry (max 2 total)" --> draft
        g2 -- "fail: retry (max 2 total)" --> draft
    end

    g2 -- "pass, or retries used up" --> human_review

    human_review{{"human_review<br/>@router<br/>HITL PAUSE: reviewer prompt"}}:::pause
    human_review -. "reject + feedback" .-> revise(["'revise'"])
    revise -.-> draft
    human_review -. "approve / edit" .-> approved(["'approved'"])
    approved -.-> finalize["finalize<br/>@listen('approved')<br/>PetitionDecision"]
    finalize --> E([END])

    P[("@persist()<br/>SQLite state")] -.- human_review

    classDef pause fill:#fde2e2,stroke:#c0392b,stroke-width:3px;
```

`flow.plot()` also produces CrewAI's own HTML view of the flow (`docs/crewai_flow/`).

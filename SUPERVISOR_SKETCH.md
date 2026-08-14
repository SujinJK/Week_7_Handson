# Sketch: how this would grow into a supervisor / multi-agent system

This is a sketch, not a build — the checkpoint asks for a topology and an explanation of handoffs, not a working implementation.

## Why not build it for real

The expense agent is one self-contained job. A supervisor pattern only earns its complexity when there are multiple genuinely independent specialists a router needs to choose between. Building one here would mean inventing fake second and third agents purely to have something to route to — that teaches the mechanics without a real reason to reach for them. The sketch below names what those specialists would plausibly be if this became a real "finance operations" system, not just this one workflow.

## Topology

```
   Employee/manager request (plain text, could be about anything finance-related)
                              │
                              ▼
                  ┌───────────────────────┐
                  │      Supervisor         │
                  │  (a small graph/node      │
                  │   of its own)               │
                  │                                │
                  │  1. Read the request             │
                  │  2. Decide which specialist         │
                  │     can handle it (LLM                │
                  │     classification, or                  │
                  │     explicit routing rules)               │
                  └───────────┬────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
"I want to expense    "Book me a flight     "When will I actually
 something"            for the conference"   get reimbursed?"
        │                     │                     │
        ▼                     ▼                     ▼
┌───────────────┐   ┌───────────────────┐   ┌─────────────────────┐
│ Expense Agent  │   │ Travel-Booking      │   │ Reimbursement /       │
│ (THIS project,  │   │ Agent                │   │ Payment Agent           │
│  unchanged --     │   │ (not built --         │   │ (not built --            │
│  its own compiled   │   │  a plausible sibling)  │   │  a plausible sibling)      │
│  graph, called as     │   └──────────┬────────────┘   └────────────┬───────────────┘
│  one step)               │              │                              │
└──────────┬────────────────┘              │                              │
           │  result handed back            │  result handed back           │  result handed back
           │  (e.g. "submitted,              │                              │
           │   needs_review")                │                              │
           └──────────────────┬───────────────┴──────────────────────────────┘
                              ▼
                        back to Supervisor
                              │
                              ▼
              Final response to the user, or another
              handoff if the first specialist's answer
                        implies one is needed
```

## What a "handoff" actually is, in LangGraph terms

Each specialist (the expense agent, and the two hypothetical siblings) is its own independently compiled graph — exactly like `assessment` or `notify` are in this project. The difference from what we already built:

- A **subgraph** (like `assessment` or `notify`) is wired in at *compile time* and always runs as part of one fixed path. The parent graph never "decides" whether to run `assessment` — it always does, every single time.
- A supervisor's **handoff** is *dynamic*. A routing step (an LLM call, or explicit logic) decides *which* specialist graph to invoke *this time*, based on the actual content of the request, and could pick a different one on the very next call.

The mechanism is the same conditional-edge idea this project already uses in `route_after_assessment()` and `route_after_duplicate_check()` — a function that inspects state and returns a name — just pointed at "which whole agent runs next" instead of "which node runs next," and potentially handing only a relevant slice of state across the boundary rather than the specialist's full internal state.

## What would have to change here for this to be real, not a sketch

The expense agent's `ExpenseState` would need to shrink to just the fields a supervisor should reasonably pass in (`raw_input`, `employee`) and read back out (`decision`, `expense_id`). Right now every node freely reads/writes the *entire* shared state, which is fine for a single-purpose graph but would leak internal details (like `duplicate_of` or `employee_note`) across an agent boundary that should probably stay opaque to a supervisor that only needs to know "was it approved."

## What we already have that's directly reusable

Both `assessment` and `notify` are already compiled independently and only exposed to their parent as a single opaque step with a shared-schema boundary — that's the exact same composition primitive a supervisor would use to call the expense agent as a whole. The difference is purely *when* the routing decision gets made: fixed at compile time (subgraph) vs. decided fresh on every request (supervisor handoff). We didn't need to learn a new mechanism to sketch this — only a new way of using the one we already have.

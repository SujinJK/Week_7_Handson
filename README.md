# Week 7 — LangGraph Advanced & Memory: Extending the Expense Agent

Phase 3, continued: Week 6 built the expense-approval agent as an explicit graph with one subgraph and persistence for a single paused run. This week extends that same project (not a rebuild) with the three things Week 6's own README named as left out on purpose: **long-term memory that survives across completely separate expenses**, a **second subgraph** composed alongside the first, and a **written sketch** of how this would grow into a multi-agent system (see [`SUPERVISOR_SKETCH.md`](SUPERVISOR_SKETCH.md)).

Still built with a "basic" model on purpose (Claude Haiku 4.5) for every LLM call in this project, including the new memory-summarizing steps — none of this week's additions need a frontier model either, and extraction now runs on every expense (plus, for receipts, reads an image/PDF directly), so keeping it cheap matters even more than it did in Week 6.

## Core concepts, defined

New terms this project introduces, in the order you'd meet them reading the code. Everything from [Week 6's own concept table](../Week_6_Handson/README.md#core-concepts-defined) (state, node, edge, conditional edge, checkpointer, `thread_id`, `interrupt()`, `Command(resume=...)`, subgraph, streaming) still applies unchanged.

| Term | Plain-English definition | Where it appears here |
|---|---|---|
| **Long-term / cross-thread memory** | Memory that isn't tied to one expense's paused-and-resumed run, but accumulates across every expense a given employee has ever submitted, even in totally separate program runs, days apart. | `long_term_memory.py`, `episodic_memory.py`, `procedural_memory.py` |
| **LangMem** | A library, separate from core LangGraph, whose job is specifically managing memories: turning a short event into a distilled fact, and updating an existing one instead of blindly appending. | `from langmem import create_memory_manager` |
| **Semantic memory** | ONE evolving, plain-English note per employee — rewritten in place every time, never appended. Confirmed empirically: calling the manager twice for the same employee, passing the first result back as `existing`, returns exactly one memory with the same id, its content genuinely consolidating both events. | `EmployeeNote` in `long_term_memory.py`, `enable_inserts=False, enable_updates=True` |
| **Episodic memory** | Specific remembered events, not a summary. Most expenses are routine and produce none at all — confirmed empirically (a routine "$10 coffee, auto-approved" event returns `[]`; a "flagged as a possible duplicate" event returns one). | `ExpenseEpisode` in `episodic_memory.py`, `enable_inserts=True, enable_updates=False` — the mirror-image config of semantic memory |
| **Procedural memory** | A standing instruction a human writes directly (e.g. "always double-check this employee's software purchases") — the only one of the three never written by the AI, and plain SQLite, no LangMem at all. Can only push a decision toward `needs_review`, never away from it. | `procedural_memory.py`, applied by `check_standing_instructions` |
| **Memory manager** (`create_memory_manager`) | A callable you hand a short conversation to; it uses an LLM to decide what's worth remembering and hands back a structured object. Storage-agnostic — it never saves anything itself. | `_memory_manager`, `_episode_manager` |
| **Composed subgraphs (plural)** | Week 6 had one subgraph (`assessment`). This project adds a second, independent one (`notify`), so the parent graph now composes two, each with its own internal nodes the parent never sees. | `graph.py`'s `build_graph()` |
| **Multi-mode streaming** | `graph.stream()` can report more than one kind of live event at once — e.g. `"updates"` and `"messages"` — by passing a list instead of one mode name. Confirmed empirically: with `subgraphs=True`, each yielded item becomes a 3-tuple `(namespace, mode, data)`, not the 2-tuple used for single-mode streaming. | `stream_mode=["updates", "messages"]` in `--stream-tokens` |
| **Multimodal extraction** | Claude reading a receipt image/PDF directly as part of a structured-output call, no OCR library involved. Confirmed empirically against a real synthetic PDF, including combined with `with_structured_output()`. | `receipt.py`, `extract_fields()` |

## Workflow diagram

```mermaid
flowchart TD
    START(["START"]) --> ASSESS

    subgraph ASSESS["assessment (SUBGRAPH 1)"]
        direction TB
        SSTART(["START"]) --> RECALL["recall_employee_context\n(plain SQLite read of the semantic note)"]
        RECALL --> EX["extract\n(LLM: text or receipt -> amount/category/description;\nskipped entirely if a human already confirmed the fields)"]
        EX --> CD["check_duplicate\n(same day/amount/category, OR same receipt file hash, ever)"]
        CD --> DUP{"duplicate found?"}
        DUP -- "yes" --> FLAG["flag_duplicate"]
        DUP -- "no" --> POL["policy_check"]
        FLAG --> INSTR["check_standing_instructions\n(procedural memory -- can force needs_review)"]
        POL --> INSTR
        INSTR --> SEND(["END"])
    end

    ASSESS --> ROUTE{"decision == needs_review?"}
    ROUTE -- "yes" --> GATE["approval_gate\ninterrupt() -- shows the reviewer the semantic note\nand any standing-instruction reason"]
    ROUTE -- "no" --> REC["record"]
    GATE -- "Command(resume=...)" --> REC

    REC --> MEM["update_employee_memory\n(LLM: updates the semantic note,\nrecords an episode if notable)"]
    MEM --> NOTIFY

    subgraph NOTIFY["notify (SUBGRAPH 2)"]
        direction TB
        NSTART(["START"]) --> COMPOSE["compose_message"]
        COMPOSE --> DELIVER["deliver_message\n(prints, in this learning project)"]
        DELIVER --> LOG["log_delivery"]
        LOG --> NEND(["END"])
    end

    NOTIFY --> DONE(["END"])
```

Verify or regenerate this against the real compiled graph objects:

```bash
python -m expense_agent.print_graph
```

Prints four views: both subgraphs standalone, and the parent graph collapsed / expanded.

## What changed vs. Week 6

| | Week 6 | Week 7 |
|---|---|---|
| Subgraphs in the parent graph | 1 (`assessment`) | 2 (`assessment` and `notify`) |
| Memory | Thread-scoped only (checkpointer) | Thread-scoped (unchanged) **plus** three long-term memory types |
| `assessment`'s first step | `extract` | `recall_employee_context` runs first |
| `approval_gate`'s interrupt payload | Expense details only | Also the employee's note and any standing-instruction reason |
| After `record` | Straight to `END` | `update_employee_memory` → `notify` subgraph → `END` |
| Extraction input | Free text only | Free text OR an uploaded receipt image/PDF, read by Claude directly |
| Duplicate detection | Same day/amount/category | Same, **plus** exact-same-receipt-file (hash-based, independent of employee) |
| Streaming | Node-level only | Node-level (unchanged) **plus** opt-in token-level (`--stream-tokens`) |
| CLI commands | `submit`, `review`, `list` | Same three, **plus** `status` and `list --pending` |
| SQLite files | `checkpoints.sqlite`, `expenses.db` | Same two, **plus** `memory.sqlite` (3 tables) and a `notifications`/`pending_reviews` table in `expenses.db` |
| Front-end | CLI only | CLI **plus** a Streamlit dashboard (`dashboard.py`) |
| Tests | None | 53, covering every piece of new logic that doesn't need a live LLM call |

## Project structure

```
Week_7_Handson/
├── expense_agent/
│   ├── agent.py               # CLI: submit / status / review / list
│   ├── dashboard.py           # Streamlit web dashboard
│   ├── actions.py             # preview/submit/resolve logic shared by agent.py AND dashboard.py
│   ├── graph.py                # parent graph: assessment -> [approval_gate] -> record -> update_employee_memory -> notify
│   ├── assessment_graph.py      # subgraph 1: recall_employee_context -> extract -> check_duplicate -> policy_check/flag_duplicate -> check_standing_instructions
│   ├── notify_graph.py           # subgraph 2: compose_message -> deliver_message -> log_delivery
│   ├── long_term_memory.py        # semantic memory: one evolving per-employee note
│   ├── episodic_memory.py          # episodic memory: specific per-employee event memories
│   ├── procedural_memory.py         # procedural memory: manager-authored standing instructions (no LLM)
│   ├── receipt.py                    # save/hash an uploaded receipt; build the multimodal block sent to Claude
│   ├── db.py                          # SQLite policy rules + ledger + notifications + pending-review tracking
│   ├── print_graph.py                  # regenerate/verify the diagram above
│   ├── expenses.db, memory.sqlite, checkpoints.sqlite, receipts/   # generated, gitignored
│   └── tests/                          # 53 tests, see "Testing" below
├── sample_receipts/            # two fake but realistic receipts (restaurant, rideshare) for trying the upload flow
├── SUPERVISOR_SKETCH.md        # the checkpoint's supervisor/handoff sketch
├── requirements.txt, requirements-dev.txt, pytest.ini
├── .env.example
└── .gitignore
```

Three separate SQLite files, three separate concerns, extending Week 6's "two files, two concerns" reasoning: `checkpoints.sqlite` is *graph run state* for one expense; `expenses.db` is *business data* (ledger, notifications, pending-review tracking); `memory.sqlite` is *cross-employee, cross-session knowledge* that outlives any single expense — three tables (semantic notes, episodic memories, standing instructions), one file per concern-group.

## Setup

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt   # for pytest
cp .env.example .env                  # then add your real ANTHROPIC_API_KEY
```

`.env.example` also documents the dashboard's login credentials (`MANAGER_USERNAME`/`PASSWORD`, `EMPLOYEE_USERNAME`/`PASSWORD`).

## Running it

```bash
python -m expense_agent.agent submit 'Coffee with the team, $12, meals' --employee alex
python -m expense_agent.agent submit 'Taxi to the airport, $60, travel' --employee alex --stream-tokens
python -m expense_agent.agent submit "" --employee sam --receipt sample_receipts/restaurant_receipt.pdf
python -m expense_agent.agent status <expense_id>
python -m expense_agent.agent review <expense_id> --approve --comment "..."
python -m expense_agent.agent list --pending
```

`submit` and `review` are still meant to run as genuinely separate process invocations, same as Week 6 — every test of this while building it ran that way for real, not simulated in one script.

To see long-term memory do something, submit **two or more** expenses for the **same** `--employee` — the second submission's `recall_employee_context` step reads back what the first submission's `update_employee_memory` step wrote, in a completely separate process.

**Quoting dollar amounts:** in Bash, use single quotes (`'...'`) around the expense text, not double quotes — `"$12"` in double quotes gets partially expanded by the shell as a positional parameter before Python ever sees it (same issue Week 6 documented). If you hit this anyway, `extract()` now fails with a clean, readable error instead of a raw traceback.

## Web dashboard

```bash
python -m streamlit run expense_agent/dashboard.py
```

Run it with `python -m`, not the bare `streamlit` command — Streamlit's bootstrap only puts the script's own folder on `sys.path`, not the repo root, so a bare `streamlit run expense_agent/dashboard.py` can fail to find the `expense_agent` package.

Opens at `http://localhost:8501`. An **employee** login only sees Submit Expense; a **manager** login sees all six tabs:

| Tab | What it shows |
|---|---|
| ➕ Submit Expense | Two-step "preview, then confirm" — see the AI's extraction first (from text or an uploaded receipt), correct it if needed, then submit. Confirmed fields skip re-extraction entirely. |
| 🔔 Pending Approvals | Every expense currently paused at `approval_gate`, with Approve/Reject buttons right there. |
| 📒 Ledger | Every fully-decided expense. |
| 🧠 Employee Notes | Each employee's semantic note plus their episodic memories underneath it. |
| 🧭 Instructions | Manager-only: add or remove standing instructions. |
| 📬 Notification Log | Everything the `notify` subgraph has ever "sent." |

**Why `actions.py` instead of the dashboard calling `agent.py` directly:** `agent.py`'s `cmd_submit` is built around streaming a live trace to a terminal, which isn't a return value a button click can use. `actions.py` extracts the underlying submit/preview/resolve logic (using `graph.invoke()` — run until done or paused, then return — instead of `graph.stream()`) into plain functions both front-ends call, instead of risking two hand-maintained copies drifting apart. `agent.py`'s `cmd_review` and `cmd_status` were refactored to call `actions.py` too, for the same reason; `cmd_submit` deliberately still uses `graph.stream()` directly, since a live node-by-node trace genuinely isn't something `actions.py`'s single-return-value functions can express.

## Policy rules (`db.py`, unchanged from Week 6)

| Category | Auto-approve under | Always needs review |
|---|---|---|
| meals | $50 | no |
| travel | $500 | no |
| software | $200 | no |
| office_supplies | $100 | no |
| client_entertainment | — | **yes, always** |
| other (fallback) | $25 | no |

Semantic and episodic memory are context, not authority — shown to the extraction model and to the human reviewer, but `policy_check`'s dollar-amount rules are completely unaffected by either. Procedural memory (standing instructions) is the one deliberate exception, and even then only in one direction: it can force `needs_review`, never an auto-approve or a silently raised limit — verified: an instruction for one employee doesn't affect a different employee submitting the identical expense, and removing an instruction genuinely stops enforcement (confirmed by resubmitting after deletion), not just hides it from a UI.

## Testing

```bash
python -m pytest expense_agent/tests/ -v
```

**53 tests, all passing**, covering `db.py`, `procedural_memory.py`, `receipt.py`, and the pure routing/decision functions in both graphs — everything that doesn't require a live LLM call. `extract()`, the memory managers, and the full graph runs are instead verified by the real end-to-end CLI/dashboard runs described throughout this README, not mocked — mocking an LLM call convincingly enough to test something like "does the memory manager actually consolidate two events" would test the mock, not the real behavior that mattered here.

## Sketch: supervisor / multi-agent topology

See [`SUPERVISOR_SKETCH.md`](SUPERVISOR_SKETCH.md) — a topology diagram, an explanation of what a "handoff" means in LangGraph terms versus the fixed-at-compile-time subgraphs this project already uses, and what would need to change in `ExpenseState` for this to be a real implementation rather than a sketch. Deliberately not built for real: this project is one self-contained agent, and a supervisor only earns its complexity with genuine specialists to route to.

## What's done vs. what's not, and why

**Done, and verified by actually running it** — a real `ANTHROPIC_API_KEY`, real `submit`/`status`/`review`/`list` invocations as separate process calls, and real dashboard actions through `actions.py` directly:

- Long-term semantic memory, verified to genuinely *consolidate* two separate expenses (a $12 meal and a $60 travel expense) into one coherent updated note across two completely separate process runs, not just append.
- Episodic memory, verified to produce zero episodes for routine auto-approved expenses and exactly one for a distinctive event (a standing-instruction override), in the real pipeline, not just in isolation.
- Procedural memory, verified end-to-end: an instruction forced review on an expense that would otherwise auto-approve, was correctly shown to the reviewer, didn't leak to a different employee, and stopped applying once removed.
- Two independent composed subgraphs (`assessment`, `notify`), matching `print_graph.py`'s output against the hand-drawn diagram above exactly.
- Receipt parsing, verified against two realistic fake receipts (an itemized restaurant bill with tax/tip/masked-card payment, and a rideshare trip receipt) — correctly picked the actual TOTAL out of a busy document with multiple line items and a subtotal, not just read the first dollar amount on the page, with zero text input given at all.
- Dashboard login, verified through Streamlit's own headless test harness (`streamlit.testing.v1.AppTest`), not just by reading the code: manager credentials produce exactly 6 tabs, employee credentials produce exactly 1, and wrong credentials are rejected with no role granted.
- Hash-based duplicate detection, verified to catch the same receipt file re-uploaded under a **different employee** — proof it's independent of the amount/category/employee check.
- Preview-before-submit, verified: a human-corrected amount ($25 instead of the AI's original $18 read) was the value actually recorded, not silently re-extracted.
- Token-by-token streaming (`--stream-tokens`), verified showing live JSON fragments for both `extract` and the memory managers' internal calls — including confirming, from a real error traceback and from `subgraphs=True` streaming output, that `create_memory_manager` is itself implemented as its own compiled LangGraph graph.
- The web dashboard: confirmed serving a real page, and its `actions.py` backbone confirmed via direct calls covering preview, confirmed-submit, needs-review, resolve, and the double-resolve guard.
- 53 tests, all passing.

**Not done here, and why:**
- A guided conversational "chat" submission tab in the dashboard — the preview-then-confirm form already covers the same underlying capability; a chat UI on top would be interface polish, not new backend capability, and was cut given everything else in scope this round.
- Editing or deleting an individual episodic memory once recorded — only standing instructions (procedural memory) can be removed.
- LangMem's built-in Store integration (`create_memory_store_manager`) — its supported persistent backends are either non-persistent (`InMemoryStore`) or require Postgres, neither fitting a single-file SQLite learning project, so this uses LangMem's storage-agnostic memory manager plus this project's own SQLite persistence instead (see `long_term_memory.py`'s docstring).
- The supervisor pattern itself, actually built — deliberately a sketch only, per the checkpoint's own wording.
- Real notification delivery (email/Slack) — `deliver_message` already isolates where that would slot in.
- Authentication on the dashboard beyond shared role passwords — fine for a local learning project, not for a real deployment.
- Everything Week 6 already listed as out of scope and still true here: a production checkpointer backend, full async execution, `get_state_history()`/time-travel, static breakpoints.

## Bugs we actually hit while building this

One real bug hit live, not a fabricated list to look thorough:

- **Schema migration**: `CREATE TABLE IF NOT EXISTS` only creates a table on a brand-new database file — it does nothing to a `ledger` table that already existed (from Week 6-era testing) before `receipt_hash` was added to the schema. First receipt submission failed with `sqlite3.OperationalError: no such column: receipt_hash`. Fixed with an `ALTER TABLE ledger ADD COLUMN receipt_hash TEXT`, guarded against re-running on an already-migrated database (SQLite has no `ADD COLUMN IF NOT EXISTS`, so the standard idiom is try-and-ignore-the-specific-error).

Worth being explicit about why this list is short: most of the risky assumptions in this project (LangMem's `existing` payload shape, the semantic-vs-episodic config difference, multi-mode streaming's tuple shape, structured output combined with a multimodal message, whether routine events produce zero episodes) were verified with small, targeted, throwaway scripts *before* being written into real code — not discovered by shipping something broken and debugging it afterward. That's a deliberate practice, not luck: LangGraph and LangMem's exact runtime shapes aren't always obvious from their type signatures alone, and confirming them empirically first is cheaper than debugging a wrong assumption buried inside a five-node graph later.

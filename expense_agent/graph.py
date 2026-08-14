"""The top-level expense-approval graph.

    assessment (SUBGRAPH 1) ──┬─(auto_approve/auto_reject)──▶ record
                               └─(needs_review)──▶ approval_gate ──▶ record
                                                                        │
                                                                        ▼
                                                          update_employee_memory
                                                                        │
                                                                        ▼
                                                            notify (SUBGRAPH 2) ──▶ END

`assessment` is a compiled subgraph (see assessment_graph.py) that decides
*what* should happen to a submission -- extracting its fields, checking for
duplicates, applying policy. This graph only cares about *acting* on
whatever `decision` comes out of it.

`approval_gate` is the one node that can freeze a run entirely: it calls
`interrupt()`, which pauses execution and hands control back to whoever
called `graph.invoke()`/`graph.stream()` -- the process can exit
completely. Resuming later (a new process, hours or days afterward) means
reopening the same SQLite checkpoint file and calling
`graph.invoke(Command(resume=...), config)` with the same thread_id;
LangGraph reloads the frozen state (including whatever the assessment
subgraph already produced) and continues from exactly where `interrupt()`
paused, without re-running any earlier node.

New this project: after `record`, `update_employee_memory` folds this
expense's outcome into the employee's long-term note (see
long_term_memory.py) -- an LLM call, unlike every other node here except
`extract` inside `assessment`. Then `notify` (see notify_graph.py), the
SECOND independent subgraph composed into this parent graph, alongside
`assessment`.
"""
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from expense_agent import db, episodic_memory, long_term_memory
from expense_agent.assessment_graph import ExpenseState, build_assessment_graph
from expense_agent.notify_graph import build_notify_graph


def route_after_assessment(state: ExpenseState) -> Literal["approval_gate", "record"]:
    return "approval_gate" if state["decision"] == "needs_review" else "record"


def approval_gate(state: ExpenseState) -> dict:
    """Pause here until a human resumes the run with a decision. The dict
    passed to `interrupt()` is what a caller sees while the run is paused
    (e.g. via `graph.get_state(config).tasks[0].interrupts`) -- everything
    it needs to make the call, without re-deriving it from raw_input.
    Includes the employee's long-term note, so a human reviewer gets the
    same context `extract` already had when it read the submission."""
    db.mark_pending(
        state["expense_id"], state["employee"], state["amount"],
        state["category"], state["description"],
    )
    verdict = interrupt({
        "expense_id": state["expense_id"],
        "employee": state["employee"],
        "amount": state["amount"],
        "category": state["category"],
        "description": state["description"],
        "duplicate_of": state.get("duplicate_of", ""),
        "employee_note": state.get("employee_note", ""),
        "standing_instruction": state.get("standing_instruction", ""),
        "question": "Approve this expense?",
    })
    approved = bool(verdict.get("approved"))
    return {
        "decision": "approved" if approved else "rejected",
        "reviewer_comment": verdict.get("comment", ""),
    }


def record(state: ExpenseState) -> dict:
    db.record_expense(
        expense_id=state["expense_id"],
        employee=state["employee"],
        amount=state["amount"],
        category=state["category"],
        description=state["description"],
        decision=state["decision"],
        reviewer_comment=state.get("reviewer_comment", ""),
        receipt_hash=state.get("receipt_hash", ""),
    )
    db.clear_pending(state["expense_id"])
    return {}


def update_employee_memory(state: ExpenseState) -> dict:
    """Two LLM calls: folds this expense's outcome into the employee's
    evolving semantic note (long_term_memory.py), AND separately asks
    episodic memory whether this specific event is distinctive enough to
    remember on its own (episodic_memory.py) -- most expenses aren't, and
    produce no episode at all. Runs after `record`, so both memories only
    ever reflect *decided* outcomes, never a still-pending one. Uses the
    expense's own database id as the episode's identity, not a guessed
    date -- see episodic_memory.py's own note on why."""
    event = (
        f"{state['employee']} submitted a ${state['amount']:.2f} {state['category']} "
        f"expense ({state['description']}, id {state['expense_id']}), which was {state['decision']}."
    )
    if state.get("duplicate_of"):
        event += f" It was flagged as a possible duplicate of expense {state['duplicate_of']}."
    if state.get("standing_instruction"):
        event += f" It was flagged by a standing instruction: {state['standing_instruction']}"

    new_note = long_term_memory.update_note(state["employee"], event)
    episodic_memory.record_episode_if_notable(state["employee"], event)
    return {"employee_note": new_note}


def build_graph() -> StateGraph:
    builder = StateGraph(ExpenseState)
    builder.add_node("assessment", build_assessment_graph().compile())
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("record", record)
    builder.add_node("update_employee_memory", update_employee_memory)
    builder.add_node("notify", build_notify_graph().compile())

    builder.add_edge(START, "assessment")
    builder.add_conditional_edges("assessment", route_after_assessment, ["approval_gate", "record"])
    builder.add_edge("approval_gate", "record")
    builder.add_edge("record", "update_employee_memory")
    builder.add_edge("update_employee_memory", "notify")
    builder.add_edge("notify", END)
    return builder

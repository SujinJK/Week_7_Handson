"""Submit/preview/resolve logic shared by agent.py (CLI) and dashboard.py
(Streamlit) -- so both call the exact same implementation for anything
that doesn't need a live terminal trace, instead of risking two
hand-maintained copies quietly drifting apart.

Worth being honest about the one thing that ISN'T shared: `agent.py`'s
`cmd_submit` still uses `graph.stream()` directly rather than calling
`submit_expense()` below, because a live node-by-node trace is the right
UX for someone watching a terminal and simply isn't something a single
return value can express -- that's a real, deliberate divergence, not an
oversight. Everything else (`cmd_review`, and every dashboard action)
goes through this file.
"""
import uuid
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from expense_agent import db, long_term_memory, receipt
from expense_agent.assessment_graph import extract_fields
from expense_agent.graph import build_graph

CHECKPOINT_DB = str(Path(__file__).parent / "checkpoints.sqlite")


def preview_expense(employee: str, raw_input: str, receipt_path: str = "") -> dict:
    """Runs ONLY the extraction step -- no expense_id, no graph run, no
    write anywhere yet -- so a human can see (and correct) the AI's
    extraction before anything is actually submitted. This is what the
    dashboard's Submit Expense tab calls for its "preview" step."""
    employee_note = long_term_memory.recall_note(employee)
    parsed = extract_fields(employee, raw_input, employee_note, receipt_path,
                             receipt_for_extraction=bool(receipt_path))
    return {"amount": parsed.amount, "category": parsed.category, "description": parsed.description}


def submit_expense(employee: str, raw_input: str, receipt_path: str = "",
                    amount: float | None = None, category: str | None = None,
                    description: str | None = None) -> dict:
    """Submits a new expense and runs it to completion (or a pause).

    If amount/category/description are given, they're trusted as-is and
    extraction is skipped entirely -- the dashboard's preview-then-confirm
    flow uses this so a human's corrections in `preview_expense()`'s
    output actually take effect, instead of the graph silently
    re-extracting (and potentially re-deriving something different) on
    submit. Leave them as None to behave like the CLI's plain submit,
    where extraction runs as part of the graph."""
    expense_id = uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": expense_id}}

    fields_confirmed = amount is not None
    initial_state = {
        "raw_input": raw_input, "employee": employee, "expense_id": expense_id,
        "receipt_path": "", "receipt_hash": "", "receipt_for_extraction": not fields_confirmed,
        "fields_confirmed": fields_confirmed,
        "amount": amount or 0.0, "category": category or "", "description": description or "",
    }
    if receipt_path:
        saved_path = receipt.save_receipt(expense_id, receipt_path)
        initial_state["receipt_path"] = str(saved_path)
        initial_state["receipt_hash"] = receipt.compute_hash(saved_path)

    with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        graph = build_graph().compile(checkpointer=checkpointer)
        result = graph.invoke(initial_state, config)

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        return {"status": "needs_review", "expense_id": expense_id, **payload}
    return {
        "status": result["decision"], "expense_id": expense_id,
        "amount": result["amount"], "category": result["category"], "description": result["description"],
    }


def resolve_expense(expense_id: str, approved: bool, comment: str = "") -> dict:
    """Approve or reject a pending expense. Returns a dict with an
    `"error"` status (not an exception) if the expense isn't actually
    pending -- already resolved, or never existed -- callers (CLI and
    dashboard alike) branch on `status` rather than catching exceptions
    for what's an entirely expected, non-exceptional case."""
    config = {"configurable": {"thread_id": expense_id}}
    with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        graph = build_graph().compile(checkpointer=checkpointer)
        snapshot = graph.get_state(config)
        if not snapshot.next:
            return {"status": "error", "message": "Not currently pending review "
                                                    "(already resolved, or does not exist)."}
        result = graph.invoke(Command(resume={"approved": approved, "comment": comment}), config)
    return {"status": result["decision"], "expense_id": expense_id}


def get_pending_details(expense_id: str) -> dict | None:
    """Full context for one pending expense -- same data `status` (CLI)
    and the dashboard's Pending Approvals tab both need. Returns None if
    the expense isn't pending."""
    config = {"configurable": {"thread_id": expense_id}}
    with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        graph = build_graph().compile(checkpointer=checkpointer)
        snapshot = graph.get_state(config)
    if not snapshot.next:
        return None
    return dict(snapshot.values)

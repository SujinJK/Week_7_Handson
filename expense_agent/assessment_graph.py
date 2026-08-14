"""The assessment subgraph: figures out *what should happen* to a newly
submitted expense. It does not act on that decision -- no approval pause,
no ledger write -- that's the parent graph's job (see graph.py).

    recall_employee_context ──▶ extract ──▶ check_duplicate ──┬─(duplicate)──▶ flag_duplicate ──┐
                                                                └─(not a duplicate)──▶ policy_check ┴──▶ check_standing_instructions ──▶ END

This is compiled on its own (`build_assessment_graph().compile()`) and then
embedded as a single node inside the parent graph. From the parent's point
of view "assessment" is one opaque step -- it has no idea (and doesn't need
to know) that five nodes and a conditional branch actually ran underneath
it. That's the whole point of a LangGraph subgraph: any compiled graph can
be used as a node in a bigger graph, as long as their state schemas share
the keys that matter. Here they share the *entire* schema (`ExpenseState`)
for simplicity, which is the easiest form of subgraph composition; the more
advanced form uses a different schema in the subgraph and an explicit
adapter at the boundary, which isn't needed for a case this simple.

New this week: `recall_employee_context` reads the employee's long-term
note (see long_term_memory.py) *before* extraction runs, so `extract`'s LLM
call can use it as context -- plain SQLite read, no LLM call itself. The
note is also carried in state so `approval_gate` (in the parent graph) can
show it to a human reviewer, and `agent.py`'s new `status` command can
show it from a completely fresh process without deciding anything.
"""
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from expense_agent import db, long_term_memory, procedural_memory, receipt

# Loaded here, not just in agent.py -- ChatAnthropic() below is instantiated
# at import time, which happens before agent.py's own load_dotenv() call
# runs if this module is imported first. Idempotent, so calling it again
# from agent.py or graph.py is harmless.
load_dotenv()

# A "basic" model on purpose -- this is a learning project, not production,
# and expense-field extraction is an easy task that doesn't need a frontier
# model. Swap this constant if you ever want to compare quality/cost.
MODEL = "claude-haiku-4-5-20251001"

CATEGORIES = ("meals", "travel", "software", "office_supplies", "client_entertainment", "other")


class ExpenseState(TypedDict):
    raw_input: str
    employee: str
    expense_id: str
    amount: float
    category: str
    description: str
    decision: str             # auto_approve | auto_reject | needs_review | approved | rejected
    reviewer_comment: str
    duplicate_of: str         # expense_id of an earlier matching submission, or ""
    employee_note: str        # this employee's long-term semantic note, or "" if none yet
    notification_text: str    # built by the notify subgraph's compose_message node
    standing_instruction: str # a manager's procedural-memory rule that forced review, or ""
    receipt_path: str         # local path to a saved receipt file, or "" if none was attached
    receipt_hash: str         # sha-256 of the receipt file, or "" if none was attached
    receipt_for_extraction: bool  # True: Claude reads the receipt itself. False: proof only, extract from raw_input as usual
    fields_confirmed: bool    # True: a human already confirmed amount/category/description -- skip re-extracting


class ParsedExpense(BaseModel):
    amount: float = Field(description="The dollar amount of the expense")
    category: Literal[CATEGORIES]
    description: str = Field(description="A short (under 10 words) description of what this was for")


_llm = ChatAnthropic(model=MODEL, max_tokens=300)
_parser_llm = _llm.with_structured_output(ParsedExpense)


def recall_employee_context(state: ExpenseState) -> dict:
    """Plain SQLite read, no LLM call -- runs first so `extract` (and later,
    the human at `approval_gate`) has this employee's history available."""
    return {"employee_note": long_term_memory.recall_note(state["employee"])}


def extract_fields(employee: str, raw_input: str, employee_note: str = "",
                    receipt_path: str = "", receipt_for_extraction: bool = True) -> ParsedExpense:
    """The actual extraction logic -- turns either free-text input OR an
    uploaded receipt image/PDF into structured fields. Claude reads the
    receipt directly (verified empirically against a real multimodal call,
    no OCR library involved) when `receipt_path` is set and
    `receipt_for_extraction` is True; a receipt can also be attached purely
    as proof without driving extraction, in which case this falls back to
    reading `raw_input` as text, same as before receipts existed.

    Standalone (not a node) so the dashboard's preview-before-submit step
    can call it directly to show a human the AI's extraction *before* any
    expense_id or graph run even exists -- `extract()` below is a thin
    node wrapper around this for the normal (non-preview) path.

    If the model can't find an amount/category/description at all (e.g. a
    dollar amount got stripped out before this even ran -- see the
    shell-quoting warning in README.md), `with_structured_output` raises a
    raw Pydantic `ValidationError`, which is a multi-screen traceback, not
    something a non-technical user could act on. Caught here and re-raised
    as a plain, readable message instead."""
    context = f"\nWhat's known about this employee: {employee_note}\n" if employee_note else ""
    category_line = f"Pick the closest category from: {', '.join(CATEGORIES)}.{context}"

    use_receipt = bool(receipt_path) and receipt_for_extraction
    try:
        if use_receipt:
            block = receipt.build_content_block(Path(receipt_path))
            message = HumanMessage(content=[
                block,
                {"type": "text", "text": f"Extract the expense details from this receipt, "
                                          f"submitted by {employee}. {category_line}"},
            ])
            return _parser_llm.invoke([message])
        return _parser_llm.invoke(
            f"Extract the expense details from this submission by {employee}:\n"
            f"\"{raw_input}\"\n"
            f"{category_line}"
        )
    except Exception as exc:
        source = "the uploaded receipt" if use_receipt else f"\"{raw_input}\""
        raise ValueError(
            f"Could not extract an amount/category/description from {source} -- "
            f"check it actually includes a clear dollar amount (a common text-input cause: a "
            f"shell mangling a '$' before Python ever saw it -- see README.md)."
        ) from exc


def extract(state: ExpenseState) -> dict:
    """Node wrapper around extract_fields() -- skipped entirely if a human
    already confirmed the fields via the dashboard's preview-before-submit
    flow (`fields_confirmed=True`), so the graph doesn't spend a second LLM
    call re-deriving what a person already reviewed and corrected."""
    if state.get("fields_confirmed"):
        return {}
    parsed = extract_fields(
        state["employee"], state["raw_input"], state.get("employee_note", ""),
        state.get("receipt_path", ""), state.get("receipt_for_extraction", True),
    )
    return {"amount": parsed.amount, "category": parsed.category, "description": parsed.description}


def check_duplicate(state: ExpenseState) -> dict:
    """Two independent checks, either one is enough to flag: same employee/
    amount/category already recorded today (classic accidental double
    submission), OR the exact same receipt FILE already used before,
    regardless of amount/category/day (classic accidental re-upload)."""
    match = db.find_recent_duplicate(state["employee"], state["amount"], state["category"], state["expense_id"])
    if not match and state.get("receipt_hash"):
        match = db.find_duplicate_receipt(state["receipt_hash"], state["expense_id"])
    return {"duplicate_of": match or ""}


def route_after_duplicate_check(state: ExpenseState) -> Literal["flag_duplicate", "policy_check"]:
    return "flag_duplicate" if state["duplicate_of"] else "policy_check"


def flag_duplicate(state: ExpenseState) -> dict:
    """A likely duplicate always needs a human look, regardless of what the
    amount/category policy alone would have decided."""
    return {"decision": "needs_review"}


def policy_check(state: ExpenseState) -> dict:
    """Look up the rule for this category/amount and decide how to route."""
    decision = db.policy_decision(state["category"], state["amount"])
    return {"decision": decision}


def check_standing_instructions(state: ExpenseState) -> dict:
    """Procedural memory: a manager-authored rule for this employee+category
    can also force review -- plain SQLite lookup, no LLM call. This is the
    ONE deliberate way memory influences policy, and only in one direction:
    it can push decision toward "needs_review", never toward "auto_approve"
    or silently raise a dollar limit -- see procedural_memory.py's own
    docstring for the full reasoning. Leaves an already-forced decision
    (from flag_duplicate) alone if there's nothing new to add."""
    instruction = procedural_memory.get_instruction(state["employee"], state["category"])
    if not instruction:
        return {"standing_instruction": ""}
    return {"decision": "needs_review", "standing_instruction": instruction}


def build_assessment_graph() -> StateGraph:
    builder = StateGraph(ExpenseState)
    builder.add_node("recall_employee_context", recall_employee_context)
    builder.add_node("extract", extract)
    builder.add_node("check_duplicate", check_duplicate)
    builder.add_node("flag_duplicate", flag_duplicate)
    builder.add_node("policy_check", policy_check)
    builder.add_node("check_standing_instructions", check_standing_instructions)

    builder.add_edge(START, "recall_employee_context")
    builder.add_edge("recall_employee_context", "extract")
    builder.add_edge("extract", "check_duplicate")
    builder.add_conditional_edges("check_duplicate", route_after_duplicate_check, ["flag_duplicate", "policy_check"])
    builder.add_edge("flag_duplicate", "check_standing_instructions")
    builder.add_edge("policy_check", "check_standing_instructions")
    builder.add_edge("check_standing_instructions", END)
    return builder

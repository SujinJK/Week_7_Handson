"""The assessment subgraph: figures out *what should happen* to a newly
submitted expense. It does not act on that decision -- no approval pause,
no ledger write -- that's the parent graph's job (see graph.py).

    recall_employee_context ──▶ extract ──▶ check_duplicate ──┬─(duplicate)──▶ flag_duplicate ──▶ END
                                                                └─(not a duplicate)──▶ policy_check ──▶ END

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
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from expense_agent import db, long_term_memory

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


def extract(state: ExpenseState) -> dict:
    """Turn free-text expense input into structured fields."""
    context = f"\nWhat's known about this employee: {state['employee_note']}\n" if state.get("employee_note") else ""
    parsed: ParsedExpense = _parser_llm.invoke(
        f"Extract the expense details from this submission by {state['employee']}:\n"
        f"\"{state['raw_input']}\"\n"
        f"Pick the closest category from: {', '.join(CATEGORIES)}."
        f"{context}"
    )
    return {"amount": parsed.amount, "category": parsed.category, "description": parsed.description}


def check_duplicate(state: ExpenseState) -> dict:
    """Same employee, same amount, same category, already recorded today --
    a classic accidental-double-submission pattern worth a human glance."""
    match = db.find_recent_duplicate(state["employee"], state["amount"], state["category"], state["expense_id"])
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


def build_assessment_graph() -> StateGraph:
    builder = StateGraph(ExpenseState)
    builder.add_node("recall_employee_context", recall_employee_context)
    builder.add_node("extract", extract)
    builder.add_node("check_duplicate", check_duplicate)
    builder.add_node("flag_duplicate", flag_duplicate)
    builder.add_node("policy_check", policy_check)

    builder.add_edge(START, "recall_employee_context")
    builder.add_edge("recall_employee_context", "extract")
    builder.add_edge("extract", "check_duplicate")
    builder.add_conditional_edges("check_duplicate", route_after_duplicate_check, ["flag_duplicate", "policy_check"])
    builder.add_edge("flag_duplicate", END)
    builder.add_edge("policy_check", END)
    return builder

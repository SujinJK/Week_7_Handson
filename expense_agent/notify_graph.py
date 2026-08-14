"""The notify subgraph: the SECOND independent subgraph composed into the
parent graph (see graph.py), alongside `assessment`. Runs once an expense's
final outcome is already recorded -- its only job is telling someone about
it and keeping a record that it was told.

    compose_message ──▶ deliver_message ──▶ log_delivery ──▶ END

Compiled independently, exactly like `assessment` -- from the parent
graph's point of view this is one opaque "notify" step, unaware that three
nodes ran underneath it.

`deliver_message` "sends" the notification by printing it -- this is a
learning project, not a production system, so there's no real email/Slack
integration wired up. It's deliberately its own separate node (rather than
folding the print into `compose_message`) so a real integration could
replace just this one node's body later without touching how the message
is built or how delivery gets logged.
"""
from langgraph.graph import END, START, StateGraph

from expense_agent import db
from expense_agent.assessment_graph import ExpenseState


def compose_message(state: ExpenseState) -> dict:
    """Plain string formatting -- no LLM call, the outcome is already
    known by the time this runs, there's nothing left to reason about."""
    decision = state["decision"]
    subject = {
        "auto_approve": "approved automatically",
        "auto_reject": "rejected automatically",
        "approved": "approved by a manager",
        "rejected": "rejected by a manager",
    }.get(decision, decision)

    text = (
        f"Expense {state['expense_id']} for {state['employee']} "
        f"(${state['amount']:.2f}, {state['category']}) was {subject}."
    )
    if state.get("reviewer_comment"):
        text += f" Reviewer note: {state['reviewer_comment']}"
    return {"notification_text": text}


def deliver_message(state: ExpenseState) -> dict:
    """'Sends' the notification -- prints it, in this learning project."""
    print(f"  [notify] {state['notification_text']}", flush=True)
    return {}


def log_delivery(state: ExpenseState) -> dict:
    db.log_notification(state["expense_id"], state["employee"], state["notification_text"])
    return {}


def build_notify_graph() -> StateGraph:
    builder = StateGraph(ExpenseState)
    builder.add_node("compose_message", compose_message)
    builder.add_node("deliver_message", deliver_message)
    builder.add_node("log_delivery", log_delivery)

    builder.add_edge(START, "compose_message")
    builder.add_edge("compose_message", "deliver_message")
    builder.add_edge("deliver_message", "log_delivery")
    builder.add_edge("log_delivery", END)
    return builder

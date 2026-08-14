"""Expense approval agent -- a LangGraph state graph with persistence and a
human-in-the-loop interrupt.

Unlike a normal Python script, `submit` and `review` are meant to run as
two *completely separate* process invocations, possibly hours or days
apart -- that's the whole point. `submit` can pause mid-graph (at
`approval_gate`) and exit; the paused state lives in checkpoints.sqlite,
not in memory, so nothing is lost when the process ends. `review` starts a
brand new process, reopens that same file, and resumes the exact run.

Usage (run from the repo root):
    python -m expense_agent.agent submit "Dinner with client, $145, client entertainment"
    python -m expense_agent.agent review <expense_id> --approve --comment "OK, within Q3 budget"
    python -m expense_agent.agent review <expense_id> --reject --comment "Over policy, resubmit under $50"
    python -m expense_agent.agent list
"""
import argparse
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from expense_agent import db
from expense_agent.graph import build_graph

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()

CHECKPOINT_DB = str(Path(__file__).parent / "checkpoints.sqlite")


def cmd_submit(args: argparse.Namespace) -> None:
    """Uses graph.stream() instead of graph.invoke() -- rather than blocking
    silently until the whole run finishes, each node's output prints as
    soon as it's produced. `subgraphs=True` asks for updates from *inside*
    the assessment subgraph too (extract/check_duplicate/policy_check),
    not just the parent's single collapsed "assessment" step -- otherwise
    you'd see it as one opaque black box the same as invoke() would."""
    expense_id = uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": expense_id}}

    state: dict = {}
    interrupt_payload = None

    with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        graph = build_graph().compile(checkpointer=checkpointer)
        for namespace, update in graph.stream(
            {"raw_input": args.text, "employee": args.employee, "expense_id": expense_id},
            config,
            stream_mode="updates",
            subgraphs=True,
        ):
            for node_name, delta in update.items():
                if node_name == "__interrupt__":
                    interrupt_payload = delta[0].value
                    continue
                if delta is None:
                    delta = {}
                # namespace is non-empty for updates from *inside* a subgraph
                # (assessment or notify); the collapsed top-level update for
                # the subgraph itself (namespace empty) repeats the same
                # fields all over again, so merge it into state silently
                # instead of printing a redundant line.
                if namespace:
                    subgraph_name = namespace[0].split(":")[0]
                    print(f"  -> {subgraph_name}.{node_name}: {delta}")
                elif node_name not in ("assessment", "notify"):
                    print(f"  -> {node_name}: {delta}")
                state.update(delta)

    print()
    if interrupt_payload:
        note = f" (possible duplicate of {interrupt_payload['duplicate_of']})" if interrupt_payload.get("duplicate_of") else ""
        print(f"Expense {expense_id} needs manager review{note}:")
        print(f"  {interrupt_payload['employee']} -- ${interrupt_payload['amount']:.2f} ({interrupt_payload['category']})")
        print(f"  \"{interrupt_payload['description']}\"")
        print(f"\nRun to decide:")
        print(f"  python -m expense_agent.agent review {expense_id} --approve --comment \"...\"")
        print(f"  python -m expense_agent.agent review {expense_id} --reject --comment \"...\"")
    else:
        print(f"Expense {expense_id}: {state['decision']} "
              f"(${state['amount']:.2f}, {state['category']})")


def cmd_review(args: argparse.Namespace) -> None:
    config = {"configurable": {"thread_id": args.expense_id}}

    with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        graph = build_graph().compile(checkpointer=checkpointer)

        state = graph.get_state(config)
        if not state.next:
            print(f"Expense {args.expense_id} is not waiting for review "
                  f"(already resolved, or does not exist).")
            return

        result = graph.invoke(
            Command(resume={"approved": args.approve, "comment": args.comment or ""}),
            config,
        )

    print(f"Expense {args.expense_id}: {result['decision']}")


def cmd_list(_: argparse.Namespace) -> None:
    rows = db.list_ledger()
    if not rows:
        print("No expenses recorded yet.")
        return
    print(f"{'ID':<10} {'Employee':<12} {'Amount':>10} {'Category':<20} {'Decision':<14} Created")
    for expense_id, employee, amount, category, decision, created_at in rows:
        print(f"{expense_id:<10} {employee:<12} {amount:>10.2f} {category:<20} {decision:<14} {created_at}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_submit = sub.add_parser("submit", help="Submit a new expense")
    p_submit.add_argument("text", help="Free-text expense description, e.g. 'Taxi, $32, travel'")
    p_submit.add_argument("--employee", default="alex", help="Employee name (default: alex)")
    p_submit.set_defaults(func=cmd_submit)

    p_review = sub.add_parser("review", help="Approve or reject a pending expense")
    p_review.add_argument("expense_id")
    group = p_review.add_mutually_exclusive_group(required=True)
    group.add_argument("--approve", action="store_true")
    group.add_argument("--reject", action="store_true")
    p_review.add_argument("--comment", default="")
    p_review.set_defaults(func=cmd_review)

    p_list = sub.add_parser("list", help="List all recorded expenses")
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

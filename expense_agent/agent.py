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
    python -m expense_agent.agent submit "" --employee alex --receipt sample_receipts/test_receipt.pdf
    python -m expense_agent.agent status <expense_id>
    python -m expense_agent.agent review <expense_id> --approve --comment "OK, within Q3 budget"
    python -m expense_agent.agent review <expense_id> --reject --comment "Over policy, resubmit under $50"
    python -m expense_agent.agent list
    python -m expense_agent.agent list --pending

Submit two or more expenses for the SAME --employee to see long-term
memory do something -- the second submission's recall_employee_context
step will have something real to read back, written by the first
submission's update_employee_memory step.
"""
import argparse
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from expense_agent import db, receipt
from expense_agent.graph import build_graph

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()

CHECKPOINT_DB = str(Path(__file__).parent / "checkpoints.sqlite")


def print_message_chunk(chunk) -> None:
    """Every LLM call in this project uses structured/tool output (extract,
    and LangMem's own internal calls), never freeform chat -- so a
    streamed chunk's `.content` is never a plain string, it's a LIST of
    content-block dicts, and an `input_json_delta` block's `partial_json`
    is the actual growing fragment of the tool call's JSON arguments.
    Printing the raw list directly (an earlier version of this function)
    just dumped its Python repr -- the same "a response can be a list of
    content blocks" trap Week 5's README already flagged for *final*
    responses, it turns out to apply to *streamed* chunks too, just via a
    different block shape. Worth knowing even after this fix: because
    nothing here is freeform chat, this shows growing JSON being filled
    in, not a sentence being typed out word by word -- genuinely what's
    happening, just less narratively satisfying than "watching it think"
    might imply."""
    content = chunk.content
    if isinstance(content, str):
        print(content, end="", flush=True)
        return
    for block in content:
        if isinstance(block, dict) and block.get("type") == "input_json_delta":
            print(block.get("partial_json", ""), end="", flush=True)
        elif isinstance(block, dict) and block.get("type") == "text":
            print(block.get("text", ""), end="", flush=True)


def cmd_submit(args: argparse.Namespace) -> None:
    """Uses graph.stream() instead of graph.invoke() -- rather than blocking
    silently until the whole run finishes, each node's output prints as
    soon as it's produced. `subgraphs=True` asks for updates from *inside*
    the assessment subgraph too (extract/check_duplicate/policy_check),
    not just the parent's single collapsed "assessment" step -- otherwise
    you'd see it as one opaque black box the same as invoke() would.

    `--stream-tokens` additionally requests `stream_mode=["updates", "messages"]`
    -- LangGraph can report more than one KIND of live event at once, by
    passing a list instead of one mode name. With `subgraphs=True` and
    multiple modes together, each yielded item becomes a 3-tuple
    `(namespace, mode, data)` instead of the 2-tuple `(namespace, update)`
    used above -- confirmed empirically, not assumed, since this shape
    isn't obvious from the parameter names alone."""
    expense_id = uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": expense_id}}

    initial_state = {"raw_input": args.text, "employee": args.employee, "expense_id": expense_id,
                      "receipt_path": "", "receipt_hash": "", "receipt_for_extraction": True}
    if args.receipt:
        saved_path = receipt.save_receipt(expense_id, args.receipt)
        initial_state["receipt_path"] = str(saved_path)
        initial_state["receipt_hash"] = receipt.compute_hash(saved_path)
        initial_state["receipt_for_extraction"] = not args.receipt_proof_only

    state: dict = {}
    interrupt_payload = None

    def handle_update(namespace, update):
        for node_name, delta in update.items():
            if node_name == "__interrupt__":
                nonlocal interrupt_payload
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

    with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        graph = build_graph().compile(checkpointer=checkpointer)

        if args.stream_tokens:
            last_node = None
            for namespace, mode, data in graph.stream(
                initial_state, config, stream_mode=["updates", "messages"], subgraphs=True,
            ):
                if mode == "messages":
                    chunk, metadata = data
                    node_name = metadata.get("langgraph_node")
                    if node_name != last_node:
                        print(f"\n  ~ {node_name} (live): ", end="", flush=True)
                        last_node = node_name
                    print_message_chunk(chunk)
                elif mode == "updates":
                    if last_node is not None:
                        print()
                        last_node = None
                    handle_update(namespace, data)
        else:
            for namespace, update in graph.stream(
                initial_state, config, stream_mode="updates", subgraphs=True,
            ):
                handle_update(namespace, update)

    print()
    if interrupt_payload:
        note = f" (possible duplicate of {interrupt_payload['duplicate_of']})" if interrupt_payload.get("duplicate_of") else ""
        print(f"Expense {expense_id} needs manager review{note}:")
        print(f"  {interrupt_payload['employee']} -- ${interrupt_payload['amount']:.2f} ({interrupt_payload['category']})")
        print(f"  \"{interrupt_payload['description']}\"")
        if interrupt_payload.get("employee_note"):
            print(f"  Employee history: {interrupt_payload['employee_note']}")
        if interrupt_payload.get("standing_instruction"):
            print(f"  \U0001F9ED Flagged by a standing instruction: {interrupt_payload['standing_instruction']}")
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


def cmd_status(args: argparse.Namespace) -> None:
    """Re-checks a pending expense's full details, including its long-term
    memory context, from a fresh process -- without deciding it. Exists
    because that context previously only existed in the `submit` process's
    now-closed terminal output; a manager reviewing it later (possibly a
    different person entirely) had no way to see it again before deciding."""
    config = {"configurable": {"thread_id": args.expense_id}}
    with SqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer:
        graph = build_graph().compile(checkpointer=checkpointer)
        snapshot = graph.get_state(config)

    if not snapshot.next:
        print(f"Expense {args.expense_id} is not currently pending review "
              f"(already resolved, or does not exist).")
        return

    values = snapshot.values
    print(f"Expense {args.expense_id} -- pending review")
    print(f"  {values.get('employee')} -- ${values.get('amount', 0):.2f} ({values.get('category')})")
    print(f"  \"{values.get('description')}\"")
    if values.get("employee_note"):
        print(f"  Employee history: {values['employee_note']}")
    if values.get("duplicate_of"):
        print(f"  Possible duplicate of: {values['duplicate_of']}")
    if values.get("standing_instruction"):
        print(f"  \U0001F9ED Flagged by a standing instruction: {values['standing_instruction']}")


def cmd_list(args: argparse.Namespace) -> None:
    if args.pending:
        rows = db.list_pending()
        if not rows:
            print("No expenses currently pending review.")
            return
        print(f"{'ID':<10} {'Employee':<12} {'Amount':>10} {'Category':<20} Submitted")
        for expense_id, employee, amount, category, description, created_at in rows:
            print(f"{expense_id:<10} {employee:<12} {amount:>10.2f} {category:<20} {created_at}")
        return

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
    p_submit.add_argument("text", nargs="?", default="",
                           help="Free-text expense description, e.g. 'Taxi, $32, travel'. "
                                "Can be empty if --receipt is given and drives extraction.")
    p_submit.add_argument("--employee", default="alex", help="Employee name (default: alex)")
    p_submit.add_argument("--receipt", default="", help="Path to a receipt image/PDF to attach")
    p_submit.add_argument("--receipt-proof-only", action="store_true",
                           help="Attach the receipt as proof only -- extract fields from `text` "
                                "instead of reading the receipt")
    p_submit.add_argument("--stream-tokens", action="store_true",
                           help="Also stream the LLM calls token-by-token, not just node-by-node")
    p_submit.set_defaults(func=cmd_submit)

    p_review = sub.add_parser("review", help="Approve or reject a pending expense")
    p_review.add_argument("expense_id")
    group = p_review.add_mutually_exclusive_group(required=True)
    group.add_argument("--approve", action="store_true")
    group.add_argument("--reject", action="store_true")
    p_review.add_argument("--comment", default="")
    p_review.set_defaults(func=cmd_review)

    p_status = sub.add_parser("status", help="Show a pending expense's details without deciding it")
    p_status.add_argument("expense_id")
    p_status.set_defaults(func=cmd_status)

    p_list = sub.add_parser("list", help="List recorded expenses")
    p_list.add_argument("--pending", action="store_true", help="Show only expenses awaiting review")
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args()
    try:
        args.func(args)
    except ValueError as exc:
        print(f"Error: {exc}")


if __name__ == "__main__":
    main()

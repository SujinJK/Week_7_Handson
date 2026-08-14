"""Streamlit web dashboard -- a clickable alternative to the CLI, built on
top of actions.py (never touches graph.py/agent.py's own CLI-streaming
code directly).

Run with:
    python -m streamlit run expense_agent/dashboard.py

Run it with `python -m`, not the bare `streamlit` command, from the repo
root -- Streamlit's bootstrap only puts the *script's own folder* on
sys.path, not the repo root it was launched from, so a bare
`streamlit run expense_agent/dashboard.py` can fail with
`ModuleNotFoundError: No module named 'expense_agent'` since this file's
own `from expense_agent import ...` needs the repo root importable, not
just its own folder. `-m` puts the current directory on sys.path the same
way it already does for every `python -m expense_agent...` command.

Login is a plain shared username/password per role, read from .env
(MANAGER_USERNAME/PASSWORD, EMPLOYEE_USERNAME/PASSWORD) -- not real
per-person authentication. Fine for a local learning project run by one
person; a real deployment would need this replaced before going anywhere
near a network other than your own machine.
"""
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from expense_agent import actions, db, episodic_memory, long_term_memory, procedural_memory

load_dotenv()

MANAGER_USERNAME = os.environ.get("MANAGER_USERNAME", "manager")
MANAGER_PASSWORD = os.environ.get("MANAGER_PASSWORD", "manager123")
EMPLOYEE_USERNAME = os.environ.get("EMPLOYEE_USERNAME", "employee")
EMPLOYEE_PASSWORD = os.environ.get("EMPLOYEE_PASSWORD", "employee123")

CATEGORIES = ("meals", "travel", "software", "office_supplies", "client_entertainment", "other")

st.set_page_config(page_title="Expense Approval Agent", page_icon="🧾", layout="wide")


def login_screen() -> None:
    st.title("🧾 Expense Approval Agent")
    st.subheader("Log in")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in")
    if submitted:
        if username == MANAGER_USERNAME and password == MANAGER_PASSWORD:
            st.session_state["role"] = "manager"
            st.session_state["employee_name"] = MANAGER_USERNAME
            st.rerun()
        elif username == EMPLOYEE_USERNAME and password == EMPLOYEE_PASSWORD:
            st.session_state["role"] = "employee"
            st.session_state["employee_name"] = EMPLOYEE_USERNAME
            st.rerun()
        else:
            st.error("Incorrect username or password.")


def tab_submit_expense() -> None:
    st.subheader("Submit an expense")
    employee = st.text_input("Employee name", value=st.session_state.get("employee_name", ""))
    raw_input = st.text_area("Describe the expense", placeholder="Coffee with the team, $12, meals")
    uploaded = st.file_uploader("Or attach a receipt (image or PDF)", type=["pdf", "png", "jpg", "jpeg"])

    receipt_path = ""
    if uploaded is not None:
        suffix = Path(uploaded.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            receipt_path = tmp.name

    if st.button("Preview extraction", disabled=not (raw_input or receipt_path)):
        try:
            preview = actions.preview_expense(employee, raw_input, receipt_path)
            st.session_state["preview"] = preview
            st.session_state["preview_receipt_path"] = receipt_path
            st.session_state["preview_raw_input"] = raw_input
            st.session_state["preview_employee"] = employee
        except ValueError as exc:
            st.error(str(exc))

    preview = st.session_state.get("preview")
    if preview:
        st.markdown("**Review and correct before submitting:**")
        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input("Amount ($)", value=float(preview["amount"]), min_value=0.0, step=1.0)
            category = st.selectbox("Category", CATEGORIES, index=CATEGORIES.index(preview["category"])
                                     if preview["category"] in CATEGORIES else 0)
        with col2:
            description = st.text_input("Description", value=preview["description"])

        if st.button("Confirm and submit", type="primary"):
            result = actions.submit_expense(
                st.session_state.get("preview_employee", employee),
                st.session_state.get("preview_raw_input", raw_input),
                receipt_path=st.session_state.get("preview_receipt_path", ""),
                amount=amount, category=category, description=description,
            )
            st.session_state.pop("preview", None)
            if result["status"] == "needs_review":
                st.warning(f"Expense {result['expense_id']} submitted -- needs manager review.")
            else:
                st.success(f"Expense {result['expense_id']}: {result['status']}")


def tab_pending_approvals() -> None:
    st.subheader("Pending approvals")
    rows = db.list_pending()
    if not rows:
        st.info("Nothing pending review.")
        return
    for expense_id, employee, amount, category, description, created_at in rows:
        details = actions.get_pending_details(expense_id) or {}
        with st.expander(f"{expense_id} -- {employee} -- ${amount:.2f} ({category}) -- {created_at}"):
            st.write(f"**Description:** {description}")
            if details.get("employee_note"):
                st.write(f"**Employee history:** {details['employee_note']}")
            if details.get("duplicate_of"):
                st.warning(f"Possible duplicate of expense {details['duplicate_of']}")
            if details.get("standing_instruction"):
                st.warning(f"🧭 Flagged by a standing instruction: {details['standing_instruction']}")
            comment = st.text_input("Comment", key=f"comment_{expense_id}")
            c1, c2 = st.columns(2)
            if c1.button("✅ Approve", key=f"approve_{expense_id}"):
                actions.resolve_expense(expense_id, True, comment)
                st.rerun()
            if c2.button("❌ Reject", key=f"reject_{expense_id}"):
                actions.resolve_expense(expense_id, False, comment)
                st.rerun()


def tab_ledger() -> None:
    st.subheader("Ledger")
    rows = db.list_ledger()
    if not rows:
        st.info("No expenses recorded yet.")
        return
    st.dataframe(
        [{"Expense ID": r[0], "Employee": r[1], "Amount": f"${r[2]:.2f}",
          "Category": r[3], "Decision": r[4], "Created": r[5]} for r in rows],
        use_container_width=True,
    )


def tab_employee_notes() -> None:
    st.subheader("Employee notes")
    employees = sorted({row[1] for row in db.list_ledger()})
    if not employees:
        st.info("No employees have submitted anything yet.")
        return
    for employee in employees:
        note = long_term_memory.recall_note(employee)
        with st.expander(employee):
            st.write(note or "_No note yet._")
            episodes = episodic_memory.recall_episodes(employee)
            if episodes:
                with st.expander(f"📌 {len(episodes)} specific memory(ies) (episodic)"):
                    for summary, created_at in episodes:
                        st.write(f"- {summary} _( {created_at} )_")


def tab_instructions() -> None:
    st.subheader("Standing instructions (procedural memory)")
    st.caption("A rule you write directly -- can only push an expense toward review, never away from it.")
    with st.form("add_instruction"):
        c1, c2 = st.columns(2)
        employee = c1.text_input("Employee")
        category = c2.selectbox("Category", CATEGORIES)
        instruction = st.text_input("Instruction", placeholder="Always double-check this employee's software purchases")
        if st.form_submit_button("Add"):
            if employee and instruction:
                procedural_memory.add_instruction(employee, category, instruction)
                st.rerun()

    rows = procedural_memory.list_instructions()
    if not rows:
        st.info("No standing instructions yet.")
        return
    for employee, category, instruction, created_at in rows:
        c1, c2 = st.columns([5, 1])
        c1.write(f"**{employee} / {category}**: {instruction} _( added {created_at} )_")
        if c2.button("Remove", key=f"remove_{employee}_{category}"):
            procedural_memory.remove_instruction(employee, category)
            st.rerun()


def tab_notification_log() -> None:
    st.subheader("Notification log")
    rows = db.list_notifications()
    if not rows:
        st.info("No notifications sent yet.")
        return
    st.dataframe(
        [{"Expense ID": r[0], "Employee": r[1], "Message": r[2], "Sent": r[3]} for r in rows],
        use_container_width=True,
    )


def main() -> None:
    if "role" not in st.session_state:
        login_screen()
        return

    st.sidebar.write(f"Logged in as **{st.session_state['role']}**")
    if st.sidebar.button("Log out"):
        del st.session_state["role"]
        st.rerun()

    st.title("🧾 Expense Approval Agent")

    if st.session_state["role"] == "manager":
        tabs = st.tabs(["➕ Submit Expense", "🔔 Pending Approvals", "📒 Ledger",
                         "🧠 Employee Notes", "🧭 Instructions", "📬 Notification Log"])
        with tabs[0]:
            tab_submit_expense()
        with tabs[1]:
            tab_pending_approvals()
        with tabs[2]:
            tab_ledger()
        with tabs[3]:
            tab_employee_notes()
        with tabs[4]:
            tab_instructions()
        with tabs[5]:
            tab_notification_log()
    else:
        tabs = st.tabs(["➕ Submit Expense"])
        with tabs[0]:
            tab_submit_expense()


if __name__ == "__main__":
    main()

"""Policy rules and the approved/rejected expense ledger, both plain SQLite.

This is deliberately separate from LangGraph's own checkpoint database
(checkpoints.sqlite, see graph.py) -- that file stores *graph run state*
(so a paused run can resume in a new process), this one stores *business
data* (the actual expense records and the rules used to judge them). Two
different concerns, two different files, even though both happen to be
SQLite.
"""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "expenses.db"

# category -> (auto_approve_limit, always_needs_review)
# amount <= auto_approve_limit -> auto_approve
# always_needs_review=True -> needs_review regardless of amount
# amount above the limit (and not always_needs_review) -> needs_review too
POLICY = {
    "meals": (50.0, False),
    "travel": (500.0, False),
    "software": (200.0, False),
    "office_supplies": (100.0, False),
    "client_entertainment": (0.0, True),
    "other": (25.0, False),
}


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ledger (
            expense_id      TEXT PRIMARY KEY,
            employee        TEXT,
            amount          REAL,
            category        TEXT,
            description     TEXT,
            decision        TEXT,
            reviewer_comment TEXT,
            created_at      TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS notifications (
            expense_id  TEXT,
            employee    TEXT,
            message     TEXT,
            sent_at     TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    return conn


def policy_decision(category: str, amount: float) -> str:
    """Returns 'auto_approve', 'auto_reject', or 'needs_review'."""
    if amount <= 0:
        return "auto_reject"
    limit, always_review = POLICY.get(category, POLICY["other"])
    if always_review:
        return "needs_review"
    if amount <= limit:
        return "auto_approve"
    return "needs_review"


def find_recent_duplicate(employee: str, amount: float, category: str, expense_id: str) -> str | None:
    """Returns the expense_id of a same-employee/same-amount/same-category
    expense already recorded today, or None. Excludes `expense_id` itself
    so re-running the graph for the same submission never flags against
    its own (not-yet-committed-at-this-point-anyway) record."""
    conn = _connect()
    row = conn.execute(
        """SELECT expense_id FROM ledger
           WHERE employee = ? AND category = ? AND ABS(amount - ?) < 0.01
             AND expense_id != ? AND date(created_at) = date('now')
           LIMIT 1""",
        (employee, category, amount, expense_id),
    ).fetchone()
    conn.close()
    return row[0] if row else None


def record_expense(expense_id: str, employee: str, amount: float, category: str,
                    description: str, decision: str, reviewer_comment: str = "") -> None:
    conn = _connect()
    conn.execute(
        """INSERT OR REPLACE INTO ledger
           (expense_id, employee, amount, category, description, decision, reviewer_comment)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (expense_id, employee, amount, category, description, decision, reviewer_comment),
    )
    conn.commit()
    conn.close()


def log_notification(expense_id: str, employee: str, message: str) -> None:
    conn = _connect()
    conn.execute(
        "INSERT INTO notifications (expense_id, employee, message) VALUES (?, ?, ?)",
        (expense_id, employee, message),
    )
    conn.commit()
    conn.close()


def list_notifications() -> list[tuple]:
    """Ordered by ROWID (an always-increasing per-row insertion counter),
    not `sent_at` -- `sent_at` only has second-level precision, and two
    notifications logged within the same second (easy to do -- submitting
    two expenses back-to-back routinely takes well under a second) would
    otherwise tie, making "most recent first" not actually guaranteed."""
    conn = _connect()
    rows = conn.execute(
        """SELECT expense_id, employee, message, sent_at
           FROM notifications ORDER BY ROWID DESC"""
    ).fetchall()
    conn.close()
    return rows


def list_ledger() -> list[tuple]:
    conn = _connect()
    rows = conn.execute(
        """SELECT expense_id, employee, amount, category, decision, created_at
           FROM ledger ORDER BY created_at DESC"""
    ).fetchall()
    conn.close()
    return rows

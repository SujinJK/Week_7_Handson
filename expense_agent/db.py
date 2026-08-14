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
    # `CREATE TABLE IF NOT EXISTS` only creates the table on a brand-new
    # database file -- it does nothing to a `ledger` table that already
    # exists from before `receipt_hash` was added to the schema, so a
    # pre-existing expenses.db needs the column added explicitly. SQLite
    # has no `ADD COLUMN IF NOT EXISTS`, so the standard idiom is: try, and
    # ignore the specific "duplicate column" error if it's already there.
    try:
        conn.execute("ALTER TABLE ledger ADD COLUMN receipt_hash TEXT")
    except sqlite3.OperationalError as exc:
        if "duplicate column" not in str(exc):
            raise
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pending_reviews (
            expense_id  TEXT PRIMARY KEY,
            employee    TEXT,
            amount      REAL,
            category    TEXT,
            description TEXT,
            created_at  TEXT DEFAULT CURRENT_TIMESTAMP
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


def find_duplicate_receipt(receipt_hash: str, expense_id: str) -> str | None:
    """Returns the expense_id of an earlier expense that used the exact
    same receipt FILE (by content hash), regardless of amount/category/day
    -- catches literally re-uploading the same receipt, independent of
    db.find_recent_duplicate's same-day/same-amount/same-category check."""
    if not receipt_hash:
        return None
    conn = _connect()
    row = conn.execute(
        """SELECT expense_id FROM ledger
           WHERE receipt_hash = ? AND expense_id != ?
           LIMIT 1""",
        (receipt_hash, expense_id),
    ).fetchone()
    conn.close()
    return row[0] if row else None


def record_expense(expense_id: str, employee: str, amount: float, category: str,
                    description: str, decision: str, reviewer_comment: str = "",
                    receipt_hash: str = "") -> None:
    conn = _connect()
    conn.execute(
        """INSERT OR REPLACE INTO ledger
           (expense_id, employee, amount, category, description, decision, reviewer_comment, receipt_hash)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (expense_id, employee, amount, category, description, decision, reviewer_comment, receipt_hash),
    )
    conn.commit()
    conn.close()


def mark_pending(expense_id: str, employee: str, amount: float, category: str, description: str) -> None:
    """Records that an expense is currently paused at approval_gate, waiting
    on a human. Safe to call more than once for the same expense_id --
    LangGraph re-runs a node's code from the top when a paused run resumes,
    so the code before `interrupt()` (including this call) genuinely
    executes twice for the same expense in normal operation, not just once
    (confirmed empirically, not assumed)."""
    conn = _connect()
    conn.execute(
        """INSERT OR REPLACE INTO pending_reviews
           (expense_id, employee, amount, category, description)
           VALUES (?, ?, ?, ?, ?)""",
        (expense_id, employee, amount, category, description),
    )
    conn.commit()
    conn.close()


def clear_pending(expense_id: str) -> None:
    """Called by `record()`, which every expense passes through exactly
    once, decided one way or another -- removes it from the pending list
    regardless of whether it got here via auto-decision or human review."""
    conn = _connect()
    conn.execute("DELETE FROM pending_reviews WHERE expense_id = ?", (expense_id,))
    conn.commit()
    conn.close()


def list_pending() -> list[tuple]:
    conn = _connect()
    rows = conn.execute(
        """SELECT expense_id, employee, amount, category, description, created_at
           FROM pending_reviews ORDER BY created_at ASC"""
    ).fetchall()
    conn.close()
    return rows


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

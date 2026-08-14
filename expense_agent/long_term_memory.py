"""Semantic long-term memory: ONE evolving per-employee note that survives
across every expense that employee will ever submit, in completely
separate process runs, days or weeks apart -- unlike the checkpointer
(checkpoints.sqlite), which only remembers one paused-and-resumed run and
stops mattering once that run finishes.

Uses LangMem's `create_memory_manager` to turn a short description of an
expense event into an update to that employee's note, configured as
`enable_inserts=False, enable_updates=True` -- confirmed empirically (not
assumed from docs) that this makes the manager *rewrite the same note in
place* every time rather than accumulate a growing list of separate notes
per employee: calling it twice for the same employee, passing the first
result back in as `existing`, returns exactly one memory with the same id,
its content genuinely consolidating both events into one summary.

Storage: LangMem's memory manager is storage-agnostic -- it decides *what*
the updated note should say, but never saves it anywhere itself. This
module is what actually persists it, in a plain SQLite table
(memory.sqlite, separate from both checkpoints.sqlite and expenses.db --
see db.py's module docstring for why each concern gets its own file).
`create_memory_store_manager` (LangMem's own storage-integrated variant)
was deliberately not used instead: its supported persistent backends are
either non-persistent (`InMemoryStore`, lost on process exit -- exactly
what this whole project exists to avoid) or require Postgres, neither of
which fits a single-file SQLite learning project.
"""
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from langmem import create_memory_manager
from pydantic import BaseModel, Field

load_dotenv()

DB_PATH = Path(__file__).parent / "memory.sqlite"

MODEL = "claude-haiku-4-5-20251001"


class EmployeeNote(BaseModel):
    """An evolving one-paragraph summary of one employee's expense patterns."""
    summary: str = Field(description="Plain-English running note about this employee's expense "
                                      "submission patterns, under 60 words. Never include a "
                                      "specific date -- see episodic_memory.py's own note on why.")


_memory_manager = create_memory_manager(
    f"anthropic:{MODEL}",
    schemas=[EmployeeNote],
    enable_inserts=False,
    enable_updates=True,
    instructions=(
        "Maintain exactly ONE evolving note per employee, summarizing their expense "
        "submission patterns (typical categories, amounts, how often anything needs "
        "review). Always rewrite the existing note to fold in new information rather "
        "than starting a fresh one -- consolidate, don't append a growing log."
    ),
)


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS employee_notes (
            employee    TEXT PRIMARY KEY,
            memory_id   TEXT,
            summary     TEXT,
            updated_at  TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    return conn


def recall_note(employee: str) -> str:
    """Plain SQLite read, no LLM call -- returns "" if this employee has no note yet."""
    conn = _connect()
    row = conn.execute("SELECT summary FROM employee_notes WHERE employee = ?", (employee,)).fetchone()
    conn.close()
    return row[0] if row else ""


def update_note(employee: str, event_description: str) -> str:
    """Fold a new event into this employee's note (creating it on the first
    call), and persist the result. Returns the new note text."""
    conn = _connect()
    row = conn.execute(
        "SELECT memory_id, summary FROM employee_notes WHERE employee = ?", (employee,)
    ).fetchone()
    conn.close()

    existing = None
    if row:
        memory_id, summary = row
        existing = [(memory_id, EmployeeNote.__name__, {"summary": summary})]

    result = _memory_manager.invoke({
        "messages": [{"role": "user", "content": event_description}],
        "existing": existing,
    })
    # enable_inserts=False guarantees exactly one memory back, whether this
    # was the first note ever created for this employee or an update to
    # their existing one.
    memory = result[0]
    new_summary = memory.content.summary

    conn = _connect()
    conn.execute(
        """INSERT INTO employee_notes (employee, memory_id, summary, updated_at)
           VALUES (?, ?, ?, CURRENT_TIMESTAMP)
           ON CONFLICT(employee) DO UPDATE SET
               memory_id = excluded.memory_id,
               summary = excluded.summary,
               updated_at = CURRENT_TIMESTAMP""",
        (employee, memory.id, new_summary),
    )
    conn.commit()
    conn.close()
    return new_summary

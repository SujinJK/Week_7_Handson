"""Procedural memory: a standing instruction a HUMAN teaches the agent
directly (e.g. "always double-check this employee's software expenses") --
the only one of the three memory types never written by the AI. No LangMem
here at all, and deliberately so: this isn't something to be inferred or
summarized from events, it's a rule a manager states outright, so plain
SQLite CRUD is the whole implementation.

Changes future behavior deterministically: `check_standing_instructions`
(assessment_graph.py) looks one up and, if present, forces `needs_review` --
the same override `flag_duplicate` and client_entertainment's always-review
rule already use. It can only ever push *toward* review, never away from
it -- there's no code path anywhere that lets a standing instruction
auto-approve something or silently raise a dollar limit. A human still
makes the final call either way; the instruction only decides whether a
human sees it.
"""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "memory.sqlite"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS standing_instructions (
            employee    TEXT,
            category    TEXT,
            instruction TEXT,
            created_at  TEXT DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (employee, category)
        )
    """)
    return conn


def add_instruction(employee: str, category: str, instruction: str) -> None:
    conn = _connect()
    conn.execute(
        """INSERT INTO standing_instructions (employee, category, instruction)
           VALUES (?, ?, ?)
           ON CONFLICT(employee, category) DO UPDATE SET
               instruction = excluded.instruction, created_at = CURRENT_TIMESTAMP""",
        (employee, category, instruction),
    )
    conn.commit()
    conn.close()


def remove_instruction(employee: str, category: str) -> None:
    conn = _connect()
    conn.execute(
        "DELETE FROM standing_instructions WHERE employee = ? AND category = ?",
        (employee, category),
    )
    conn.commit()
    conn.close()


def get_instruction(employee: str, category: str) -> str | None:
    """Plain SQLite read, no LLM call."""
    conn = _connect()
    row = conn.execute(
        "SELECT instruction FROM standing_instructions WHERE employee = ? AND category = ?",
        (employee, category),
    ).fetchone()
    conn.close()
    return row[0] if row else None


def list_instructions() -> list[tuple]:
    conn = _connect()
    rows = conn.execute(
        "SELECT employee, category, instruction, created_at FROM standing_instructions "
        "ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return rows

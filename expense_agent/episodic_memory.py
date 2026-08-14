"""Episodic memory: SPECIFIC remembered events, not an evolving summary --
the counterpart to long_term_memory.py's one-note-per-employee semantic
memory. Most expenses are routine and produce no episode at all; only
distinctive ones do, and the memory manager itself decides which,
confirmed empirically: calling it on a routine "$10 coffee, auto-approved"
event returns an empty list, while a "$10 coffee flagged as a possible
duplicate" event returns one.

The config flip that produces this, vs. long_term_memory.py's semantic
note, IS the distinction in LangMem's own terms:
    semantic (long_term_memory.py):  enable_updates=True,  enable_inserts=False
    episodic (this file):            enable_updates=False, enable_inserts=True
Semantic memory rewrites one thing in place forever; episodic memory only
ever adds distinct new entries, never rewrites an old one.

The *when* of each episode is deliberately left to its own `created_at`
column, not asked of the model in the summary text -- an earlier version
of the schema's field description showed the model a dated example
("...on 2026-08-14 that needed review...") without ever passing in the
real date, and the model latched onto "include a date" as part of the
expected shape, inventing one with nothing real to reference. The
instruction below is explicit about this for exactly that reason.
"""
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from langmem import create_memory_manager
from pydantic import BaseModel, Field

load_dotenv()

DB_PATH = Path(__file__).parent / "memory.sqlite"

MODEL = "claude-haiku-4-5-20251001"


class ExpenseEpisode(BaseModel):
    """One specific, memorable event about an employee's expense history."""
    summary: str = Field(description="What made this expense notable, in one sentence. Never "
                                      "include a specific date or guess one -- the row's own "
                                      "timestamp is recorded separately, the summary doesn't need to.")


_episode_manager = create_memory_manager(
    f"anthropic:{MODEL}",
    schemas=[ExpenseEpisode],
    enable_inserts=True,
    enable_updates=False,
    instructions=(
        "Only record an episodic memory for genuinely distinctive or unusual events -- "
        "flagged as a possible duplicate, needed manager review, was rejected, or anything "
        "else that broke from routine. Do NOT record anything for routine, unremarkable "
        "auto-approved expenses -- return no memories for those. Never mention or guess a "
        "specific date in the summary."
    ),
)


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS episodes (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            employee    TEXT,
            summary     TEXT,
            created_at  TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    return conn


def recall_episodes(employee: str, limit: int = 5) -> list[tuple]:
    """Plain SQLite read, no LLM call. Most recent first."""
    conn = _connect()
    rows = conn.execute(
        "SELECT summary, created_at FROM episodes WHERE employee = ? ORDER BY id DESC LIMIT ?",
        (employee, limit),
    ).fetchall()
    conn.close()
    return rows


def record_episode_if_notable(employee: str, event_description: str) -> str | None:
    """Asks the memory manager whether this event is worth remembering as a
    distinct episode; if so, persists it and returns the summary text. If
    the event was routine, returns None and nothing is written."""
    result = _episode_manager.invoke({"messages": [{"role": "user", "content": event_description}]})
    if not result:
        return None

    summary = result[0].content.summary
    conn = _connect()
    conn.execute(
        "INSERT INTO episodes (employee, summary) VALUES (?, ?)",
        (employee, summary),
    )
    conn.commit()
    conn.close()
    return summary

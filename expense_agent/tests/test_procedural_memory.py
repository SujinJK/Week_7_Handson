"""Tests for procedural_memory.py -- plain SQLite CRUD, no LangMem, no LLM
call anywhere in this file, so no reason for these to be anything but
fast and deterministic.
"""
import pytest

from expense_agent import procedural_memory


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "test_memory.sqlite"
    monkeypatch.setattr(procedural_memory, "DB_PATH", path)
    return path


def test_get_instruction_returns_none_when_absent(db_path):
    assert procedural_memory.get_instruction("alex", "software") is None


def test_add_then_get(db_path):
    procedural_memory.add_instruction("alex", "software", "Always double-check")
    assert procedural_memory.get_instruction("alex", "software") == "Always double-check"


def test_instruction_is_scoped_to_employee_and_category(db_path):
    procedural_memory.add_instruction("alex", "software", "Always double-check")
    assert procedural_memory.get_instruction("jordan", "software") is None
    assert procedural_memory.get_instruction("alex", "travel") is None


def test_add_instruction_twice_overwrites_not_duplicates(db_path):
    procedural_memory.add_instruction("alex", "software", "First version")
    procedural_memory.add_instruction("alex", "software", "Second version")
    assert procedural_memory.get_instruction("alex", "software") == "Second version"
    assert len(procedural_memory.list_instructions()) == 1


def test_remove_instruction_stops_enforcement(db_path):
    procedural_memory.add_instruction("alex", "software", "Always double-check")
    procedural_memory.remove_instruction("alex", "software")
    assert procedural_memory.get_instruction("alex", "software") is None


def test_remove_nonexistent_instruction_does_not_raise(db_path):
    procedural_memory.remove_instruction("nobody", "nothing")  # should not raise


def test_list_instructions_returns_all(db_path):
    procedural_memory.add_instruction("alex", "software", "rule A")
    procedural_memory.add_instruction("jordan", "travel", "rule B")
    rows = procedural_memory.list_instructions()
    assert len(rows) == 2
    employees = {row[0] for row in rows}
    assert employees == {"alex", "jordan"}

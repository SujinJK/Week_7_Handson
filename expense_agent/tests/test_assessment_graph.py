"""Tests for the assessment subgraph's non-LLM nodes and routing functions
-- policy_check, check_standing_instructions, and the conditional-edge
functions are all plain logic with no model call, so these run fast and
free. extract() and recall_employee_context() are NOT tested here -- they
call the LLM / long-term memory respectively and are covered by manual
end-to-end runs instead (see README.md).
"""
import pytest

from expense_agent import assessment_graph, db, procedural_memory


@pytest.fixture
def isolated_dbs(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test_expenses.db")
    monkeypatch.setattr(procedural_memory, "DB_PATH", tmp_path / "test_memory.sqlite")


class TestRouteAfterDuplicateCheck:
    def test_routes_to_flag_duplicate_when_found(self, isolated_dbs):
        state = {"duplicate_of": "exp1"}
        assert assessment_graph.route_after_duplicate_check(state) == "flag_duplicate"

    def test_routes_to_policy_check_when_not_found(self, isolated_dbs):
        state = {"duplicate_of": ""}
        assert assessment_graph.route_after_duplicate_check(state) == "policy_check"


class TestFlagDuplicate:
    def test_forces_needs_review(self, isolated_dbs):
        result = assessment_graph.flag_duplicate({})
        assert result == {"decision": "needs_review"}


class TestPolicyCheck:
    def test_delegates_to_db_policy_decision(self, isolated_dbs):
        state = {"category": "meals", "amount": 12.0}
        result = assessment_graph.policy_check(state)
        assert result == {"decision": "auto_approve"}

    def test_over_limit_needs_review(self, isolated_dbs):
        state = {"category": "meals", "amount": 999.0}
        result = assessment_graph.policy_check(state)
        assert result == {"decision": "needs_review"}


class TestCheckStandingInstructions:
    def test_no_instruction_leaves_decision_untouched(self, isolated_dbs):
        state = {"employee": "alex", "category": "software"}
        result = assessment_graph.check_standing_instructions(state)
        assert result == {"standing_instruction": ""}
        assert "decision" not in result  # must not clobber a decision already made upstream

    def test_matching_instruction_forces_needs_review(self, isolated_dbs):
        procedural_memory.add_instruction("alex", "software", "Always double-check")
        state = {"employee": "alex", "category": "software"}
        result = assessment_graph.check_standing_instructions(state)
        assert result["decision"] == "needs_review"
        assert result["standing_instruction"] == "Always double-check"

    def test_instruction_for_different_employee_does_not_apply(self, isolated_dbs):
        procedural_memory.add_instruction("alex", "software", "Always double-check")
        state = {"employee": "jordan", "category": "software"}
        result = assessment_graph.check_standing_instructions(state)
        assert result == {"standing_instruction": ""}

    def test_instruction_for_different_category_does_not_apply(self, isolated_dbs):
        procedural_memory.add_instruction("alex", "software", "Always double-check")
        state = {"employee": "alex", "category": "meals"}
        result = assessment_graph.check_standing_instructions(state)
        assert result == {"standing_instruction": ""}


class TestCheckDuplicate:
    def test_falls_back_to_receipt_hash_when_no_recent_duplicate(self, isolated_dbs):
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "auto_approve", receipt_hash="samehash")
        state = {"employee": "jordan", "amount": 99.0, "category": "travel",
                  "expense_id": "exp2", "receipt_hash": "samehash"}
        result = assessment_graph.check_duplicate(state)
        assert result == {"duplicate_of": "exp1"}

    def test_recent_duplicate_takes_priority_and_still_works_without_receipt(self, isolated_dbs):
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "auto_approve")
        state = {"employee": "alex", "amount": 12.0, "category": "meals",
                  "expense_id": "exp2", "receipt_hash": ""}
        result = assessment_graph.check_duplicate(state)
        assert result == {"duplicate_of": "exp1"}

    def test_no_match_at_all(self, isolated_dbs):
        state = {"employee": "alex", "amount": 12.0, "category": "meals",
                  "expense_id": "exp1", "receipt_hash": ""}
        result = assessment_graph.check_duplicate(state)
        assert result == {"duplicate_of": ""}

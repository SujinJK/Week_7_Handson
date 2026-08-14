"""Tests for db.py's pure SQLite logic -- no LLM calls, so these are fast,
free, and deterministic, unlike anything touching extract() or the memory
managers. Each test gets its own temp database file (via the `db_path`
fixture monkeypatching `db.DB_PATH`), so tests never share state or
collide with the real expenses.db this project uses interactively.
"""
import pytest

from expense_agent import db


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "test_expenses.db"
    monkeypatch.setattr(db, "DB_PATH", path)
    return path


class TestPolicyDecision:
    def test_zero_or_negative_amount_auto_rejects(self, db_path):
        assert db.policy_decision("meals", 0) == "auto_reject"
        assert db.policy_decision("meals", -5) == "auto_reject"

    def test_under_limit_auto_approves(self, db_path):
        assert db.policy_decision("meals", 49.99) == "auto_approve"

    def test_over_limit_needs_review(self, db_path):
        assert db.policy_decision("meals", 50.01) == "needs_review"

    def test_at_exact_limit_auto_approves(self, db_path):
        assert db.policy_decision("meals", 50.0) == "auto_approve"

    def test_client_entertainment_always_needs_review(self, db_path):
        assert db.policy_decision("client_entertainment", 0.01) == "needs_review"
        assert db.policy_decision("client_entertainment", 10000) == "needs_review"

    def test_unknown_category_falls_back_to_other(self, db_path):
        assert db.policy_decision("made_up_category", 10) == "auto_approve"
        assert db.policy_decision("made_up_category", 100) == "needs_review"


class TestFindRecentDuplicate:
    def test_no_match_returns_none(self, db_path):
        assert db.find_recent_duplicate("alex", 12.0, "meals", "exp1") is None

    def test_same_employee_amount_category_today_matches(self, db_path):
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "auto_approve")
        assert db.find_recent_duplicate("alex", 12.0, "meals", "exp2") == "exp1"

    def test_different_employee_does_not_match(self, db_path):
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "auto_approve")
        assert db.find_recent_duplicate("jordan", 12.0, "meals", "exp2") is None

    def test_different_amount_does_not_match(self, db_path):
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "auto_approve")
        assert db.find_recent_duplicate("alex", 13.0, "meals", "exp2") is None

    def test_excludes_its_own_expense_id(self, db_path):
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "auto_approve")
        assert db.find_recent_duplicate("alex", 12.0, "meals", "exp1") is None


class TestFindDuplicateReceipt:
    def test_empty_hash_returns_none(self, db_path):
        assert db.find_duplicate_receipt("", "exp1") is None

    def test_matching_hash_returns_earlier_expense_id(self, db_path):
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "auto_approve", receipt_hash="abc123")
        assert db.find_duplicate_receipt("abc123", "exp2") == "exp1"

    def test_matches_across_different_employees(self, db_path):
        """The whole point of hash dedup -- independent of who submitted it."""
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "auto_approve", receipt_hash="abc123")
        assert db.find_duplicate_receipt("abc123", "exp2") == "exp1"

    def test_no_match_for_different_hash(self, db_path):
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "auto_approve", receipt_hash="abc123")
        assert db.find_duplicate_receipt("xyz789", "exp2") is None

    def test_excludes_its_own_expense_id(self, db_path):
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "auto_approve", receipt_hash="abc123")
        assert db.find_duplicate_receipt("abc123", "exp1") is None


class TestPendingReviews:
    def test_mark_pending_then_list(self, db_path):
        db.mark_pending("exp1", "alex", 145.0, "client_entertainment", "dinner")
        rows = db.list_pending()
        assert len(rows) == 1
        assert rows[0][0] == "exp1"

    def test_mark_pending_twice_is_idempotent(self, db_path):
        """LangGraph re-runs a node's code before interrupt() on resume, so
        mark_pending() genuinely gets called twice for the same expense in
        normal operation -- this must not create two rows."""
        db.mark_pending("exp1", "alex", 145.0, "client_entertainment", "dinner")
        db.mark_pending("exp1", "alex", 145.0, "client_entertainment", "dinner")
        assert len(db.list_pending()) == 1

    def test_clear_pending_removes_it(self, db_path):
        db.mark_pending("exp1", "alex", 145.0, "client_entertainment", "dinner")
        db.clear_pending("exp1")
        assert db.list_pending() == []

    def test_clear_pending_on_nonexistent_id_does_not_raise(self, db_path):
        db.clear_pending("never_existed")  # should not raise


class TestNotifications:
    def test_log_and_list(self, db_path):
        db.log_notification("exp1", "alex", "approved automatically")
        rows = db.list_notifications()
        assert len(rows) == 1
        assert rows[0] == ("exp1", "alex", "approved automatically", rows[0][3])

    def test_most_recent_first_even_with_identical_timestamps(self, db_path, monkeypatch):
        """sent_at only has second-level precision -- two notifications
        logged in the same second must still come back in insertion order,
        not tied. Ordered by ROWID, not sent_at, for exactly this reason."""
        db.log_notification("exp1", "alex", "first")
        db.log_notification("exp2", "alex", "second")
        db.log_notification("exp3", "alex", "third")
        rows = db.list_notifications()
        assert [r[0] for r in rows] == ["exp3", "exp2", "exp1"]


class TestLedger:
    def test_record_and_list(self, db_path):
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "auto_approve")
        rows = db.list_ledger()
        assert len(rows) == 1
        assert rows[0][:5] == ("exp1", "alex", 12.0, "meals", "auto_approve")

    def test_record_expense_is_upsert(self, db_path):
        """approval_gate -> record can legitimately be reached once per
        resolved expense, but a re-recorded id (e.g. re-running record())
        should overwrite, not duplicate."""
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "needs_review")
        db.record_expense("exp1", "alex", 12.0, "meals", "coffee", "approved", reviewer_comment="ok")
        rows = db.list_ledger()
        assert len(rows) == 1
        assert rows[0][4] == "approved"

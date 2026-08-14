"""Tests for the parent graph's routing logic -- no LLM call involved."""
from expense_agent import graph


def test_needs_review_routes_to_approval_gate():
    assert graph.route_after_assessment({"decision": "needs_review"}) == "approval_gate"


def test_auto_approve_routes_to_record():
    assert graph.route_after_assessment({"decision": "auto_approve"}) == "record"


def test_auto_reject_routes_to_record():
    assert graph.route_after_assessment({"decision": "auto_reject"}) == "record"

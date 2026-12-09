"""Unit tests for InterviewStateMachine (T-1.4)."""

from __future__ import annotations

import pytest

from ai_interviewer.state_evidence.state import (
    MAX_INTERVIEW_TURNS,
    InterviewState,
    InterviewStateMachine,
    InvalidStateTransitionError,
)


def test_initial_state_and_valid_full_10_turn_lifecycle() -> None:
    """State machine executes start -> 10x(suggest -> asked -> record) -> report."""
    sm = InterviewStateMachine()
    assert sm.state is InterviewState.INIT
    assert sm.turn == 0

    assert sm.on_start() is InterviewState.READY
    sm.assert_notes_allowed()

    for expected_turn in range(1, MAX_INTERVIEW_TURNS + 1):
        assert sm.on_suggest() is InterviewState.SUGGESTED
        sm.assert_notes_allowed()

        assert sm.on_asked() is InterviewState.AWAITING_ANSWER
        assert sm.turn == expected_turn
        with pytest.raises(InvalidStateTransitionError):
            sm.assert_notes_allowed()

        assert sm.on_record() is InterviewState.READY
        sm.assert_notes_allowed()

    # Turn 10 reached: another suggest() must be rejected.
    with pytest.raises(InvalidStateTransitionError, match="max_turns"):
        sm.on_suggest()

    assert sm.on_report() is InterviewState.FINISHED


def test_zero_turn_and_early_report_transitions() -> None:
    """report() is valid from READY (0 turns / ai_only null) and SUGGESTED (/end)."""
    sm_zero = InterviewStateMachine()
    sm_zero.on_start()
    assert sm_zero.on_report() is InterviewState.FINISHED
    assert sm_zero.turn == 0

    sm_early = InterviewStateMachine()
    sm_early.on_start()
    sm_early.on_suggest()
    assert sm_early.on_report() is InterviewState.FINISHED
    assert sm_early.turn == 0


def test_invalid_transitions_from_each_state() -> None:
    """Every disallowed operation in every state raises InvalidStateTransitionError."""
    # From INIT
    sm = InterviewStateMachine()
    for fn in (sm.on_suggest, sm.on_asked, sm.on_record, sm.on_report, sm.assert_notes_allowed):
        with pytest.raises(InvalidStateTransitionError):
            fn()

    # From READY (repeated start, out-of-order asked/record)
    sm.on_start()
    for fn in (sm.on_start, sm.on_asked, sm.on_record):
        with pytest.raises(InvalidStateTransitionError):
            fn()

    # From SUGGESTED (repeated start/suggest, out-of-order record)
    sm.on_suggest()
    for fn in (sm.on_start, sm.on_suggest, sm.on_record):
        with pytest.raises(InvalidStateTransitionError):
            fn()

    # From AWAITING_ANSWER (start, suggest, asked, report, notes all forbidden)
    sm.on_asked()
    for fn in (sm.on_start, sm.on_suggest, sm.on_asked, sm.on_report, sm.assert_notes_allowed):
        with pytest.raises(InvalidStateTransitionError):
            fn()

    # Complete turn then finish -> FINISHED rejects all transitions and notes()
    sm.on_record()
    sm.on_report()
    for fn in (
        sm.on_start,
        sm.on_suggest,
        sm.on_asked,
        sm.on_record,
        sm.on_report,
        sm.assert_notes_allowed,
    ):
        with pytest.raises(InvalidStateTransitionError):
            fn()


def test_reset_from_every_state_restores_init_and_zero_turn() -> None:
    """reset() works cleanly from any state and restores INIT + turn=0."""
    # Reset from INIT
    sm = InterviewStateMachine()
    sm.reset()
    assert sm.state is InterviewState.INIT
    assert sm.turn == 0

    # Reset from READY
    sm.on_start()
    sm.reset()
    assert sm.state is InterviewState.INIT

    # Reset from SUGGESTED
    sm.on_start()
    sm.on_suggest()
    sm.reset()
    assert sm.state is InterviewState.INIT

    # Reset from AWAITING_ANSWER
    sm.on_start()
    sm.on_suggest()
    sm.on_asked()
    assert sm.turn == 1
    sm.reset()
    assert sm.state is InterviewState.INIT
    assert sm.turn == 0

    # Reset from FINISHED allows a fresh interview
    sm.on_start()
    sm.on_suggest()
    sm.on_asked()
    sm.on_record()
    sm.on_report()
    assert sm.state is InterviewState.FINISHED
    sm.reset()
    assert sm.state is InterviewState.INIT
    assert sm.turn == 0
    assert sm.on_start() is InterviewState.READY

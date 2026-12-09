"""Deterministic interview state machine matching ``PROTOCOL.md`` and ``05`` §3.5."""

from __future__ import annotations

from enum import Enum

MAX_INTERVIEW_TURNS = 10


class InterviewState(str, Enum):
    """Documented interview lifecycle states (``05`` §3.5)."""

    INIT = "INIT"
    READY = "READY"
    SUGGESTED = "SUGGESTED"
    AWAITING_ANSWER = "AWAITING_ANSWER"
    FINISHED = "FINISHED"


class InvalidStateTransitionError(RuntimeError):
    """Raised when an operation is attempted in an invalid interview state."""


class InterviewStateMachine:
    """Strict state machine enforcing starter-kit method ordering and turn limits."""

    def __init__(self, max_turns: int = MAX_INTERVIEW_TURNS) -> None:
        if max_turns < 1 or max_turns > MAX_INTERVIEW_TURNS:
            raise ValueError(f"max_turns must be between 1 and {MAX_INTERVIEW_TURNS}")
        self._max_turns = max_turns
        self._state: InterviewState = InterviewState.INIT
        self._turn: int = 0

    @property
    def state(self) -> InterviewState:
        """Current interview lifecycle state."""
        return self._state

    @property
    def turn(self) -> int:
        """Number of ``asked()`` turns recorded so far (``0..10``)."""
        return self._turn

    @property
    def max_turns(self) -> int:
        """Maximum permitted questions in one interview."""
        return self._max_turns

    def reset(self) -> None:
        """Reset state machine back to ``INIT`` with ``turn == 0`` for ``start()``."""
        self._state = InterviewState.INIT
        self._turn = 0

    def on_start(self) -> InterviewState:
        """Transition ``INIT -> READY`` on ``start()``."""
        if self._state is not InterviewState.INIT:
            raise InvalidStateTransitionError(
                f"Cannot call start() from state {self._state.value}; call reset() first"
            )
        self._state = InterviewState.READY
        self._turn = 0
        return self._state

    def on_suggest(self) -> InterviewState:
        """Transition ``READY -> SUGGESTED`` on ``suggest()`` when ``turn < max_turns``."""
        if self._state is not InterviewState.READY:
            raise InvalidStateTransitionError(
                f"Cannot call suggest() from state {self._state.value}"
            )
        if self._turn >= self._max_turns:
            raise InvalidStateTransitionError(
                f"Cannot call suggest() after reaching max_turns={self._max_turns}"
            )
        self._state = InterviewState.SUGGESTED
        return self._state

    def on_asked(self) -> InterviewState:
        """Transition ``SUGGESTED -> AWAITING_ANSWER`` and increment ``turn``."""
        if self._state is not InterviewState.SUGGESTED:
            raise InvalidStateTransitionError(
                f"Cannot call asked() from state {self._state.value}"
            )
        if self._turn >= self._max_turns:
            raise InvalidStateTransitionError(
                f"Cannot call asked() after reaching max_turns={self._max_turns}"
            )
        self._turn += 1
        self._state = InterviewState.AWAITING_ANSWER
        return self._state

    def on_record(self) -> InterviewState:
        """Transition ``AWAITING_ANSWER -> READY`` on ``record()``."""
        if self._state is not InterviewState.AWAITING_ANSWER:
            raise InvalidStateTransitionError(
                f"Cannot call record() from state {self._state.value}"
            )
        self._state = InterviewState.READY
        return self._state

    def on_report(self) -> InterviewState:
        """Transition ``READY | SUGGESTED -> FINISHED`` on ``report()``."""
        if self._state not in (InterviewState.READY, InterviewState.SUGGESTED):
            raise InvalidStateTransitionError(
                f"Cannot call report() from state {self._state.value}"
            )
        self._state = InterviewState.FINISHED
        return self._state

    def assert_notes_allowed(self) -> None:
        """Verify ``notes()`` is allowed (between ``start`` and ``report``, never during ``AWAITING_ANSWER``)."""
        if self._state not in (InterviewState.READY, InterviewState.SUGGESTED):
            raise InvalidStateTransitionError(
                f"Cannot call notes() from state {self._state.value}"
            )


__all__ = [
    "MAX_INTERVIEW_TURNS",
    "InterviewState",
    "InterviewStateMachine",
    "InvalidStateTransitionError",
]

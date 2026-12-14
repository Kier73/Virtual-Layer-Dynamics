"""Regression tests for observer-fiber safe-action analysis."""

from __future__ import annotations

import pytest

from vld.logic import (
    Evidence,
    FiberResolution,
    analyze_observation_fiber,
)


def test_only_actions_safe_in_every_possible_state_are_returned() -> None:
    analysis = analyze_observation_fiber(
        states=("ready_a", "ready_b"),
        candidate_actions=("run_a", "shared"),
        validity={
            ("ready_a", "run_a"): Evidence(True, False),
            ("ready_b", "run_a"): Evidence(False, True),
            ("ready_a", "shared"): Evidence(True, False),
            ("ready_b", "shared"): Evidence(True, False),
        },
    )

    assert analysis.safe_actions == ("shared",)
    assert analysis.resolution is FiberResolution.SAFE_ACTIONS_FOUND
    assert not analysis.observer_refinement_can_help


def test_disjoint_state_actions_require_a_finer_observer() -> None:
    analysis = analyze_observation_fiber(
        states=("state_a", "state_b"),
        candidate_actions=("action_a", "action_b"),
        validity={
            ("state_a", "action_a"): Evidence(True, False),
            ("state_a", "action_b"): Evidence(False, True),
            ("state_b", "action_a"): Evidence(False, True),
            ("state_b", "action_b"): Evidence(True, False),
        },
    )

    assert analysis.safe_actions == ()
    assert analysis.resolution is FiberResolution.NO_COMMON_SAFE_ACTION
    assert analysis.observer_refinement_can_help


def test_missing_evidence_never_counts_as_safe() -> None:
    analysis = analyze_observation_fiber(
        states=("state_a", "state_b"),
        candidate_actions=("action",),
        validity={("state_a", "action"): Evidence(True, False)},
    )

    assert analysis.safe_actions == ()
    assert analysis.resolution is FiberResolution.NEEDS_OBSERVATION
    assert analysis.assessments[0].unknown_states == ("state_b",)


def test_conflict_is_not_collapsed_into_unknown_or_safety() -> None:
    analysis = analyze_observation_fiber(
        states=("state_a",),
        candidate_actions=("action",),
        validity={("state_a", "action"): Evidence.conflict()},
    )

    assert analysis.safe_actions == ()
    assert analysis.resolution is FiberResolution.CONFLICTING_EVIDENCE
    assert analysis.assessments[0].conflicted_states == ("state_a",)
    assert analysis.assessments[0].unknown_states == ()


def test_refutation_in_any_state_blocks_fiber_wide_safety() -> None:
    analysis = analyze_observation_fiber(
        states=("state_a", "state_b", "state_c"),
        candidate_actions=("action",),
        validity={
            ("state_a", "action"): Evidence(True, False),
            ("state_b", "action"): Evidence(True, False),
            ("state_c", "action"): Evidence(False, True),
        },
    )

    assert analysis.safe_actions == ()
    assert analysis.assessments[0].refuted_states == ("state_c",)


def test_empty_inputs_and_duplicate_candidates_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least one possible state"):
        analyze_observation_fiber((), ("action",), {})
    with pytest.raises(ValueError, match="at least one action"):
        analyze_observation_fiber(("state",), (), {})
    with pytest.raises(ValueError, match="states must be unique"):
        analyze_observation_fiber(("state", "state"), ("action",), {})
    with pytest.raises(ValueError, match="candidate_actions must be unique"):
        analyze_observation_fiber(("state",), ("action", "action"), {})


def test_non_evidence_validity_values_are_rejected() -> None:
    with pytest.raises(TypeError, match="must be Evidence"):
        analyze_observation_fiber(
            ("state",),
            ("action",),
            {("state", "action"): True},  # type: ignore[dict-item]
        )

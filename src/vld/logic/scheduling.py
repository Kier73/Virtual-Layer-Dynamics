"""Observer-fiber safe-action analysis for operational scheduling.

This module mirrors the VL-Math action-sufficiency criterion at runtime.
It only analyzes candidate actions over a set of states sharing one
observation. It does not select, execute, or authorize a kernel effect.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

from vld.logic.evidence import Evidence


StateT = TypeVar("StateT", bound=Hashable)
ActionT = TypeVar("ActionT", bound=Hashable)


class FiberResolution(str, Enum):
    """What the current observer fiber permits the planner to conclude."""

    SAFE_ACTIONS_FOUND = "safe_actions_found"
    NEEDS_OBSERVATION = "needs_observation"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    NO_COMMON_SAFE_ACTION = "no_common_safe_action"


@dataclass(frozen=True, slots=True)
class ActionAssessment(Generic[StateT, ActionT]):
    """Evidence-qualified validity of one action across an observer fiber."""

    action: ActionT
    safe_for_all_states: bool
    refuted_states: tuple[StateT, ...]
    unknown_states: tuple[StateT, ...]
    conflicted_states: tuple[StateT, ...]


@dataclass(frozen=True, slots=True)
class ObservationFiberAnalysis(Generic[StateT, ActionT]):
    """Analysis of actions that must be safe in every state matching one view."""

    states: tuple[StateT, ...]
    assessments: tuple[ActionAssessment[StateT, ActionT], ...]
    per_state_safe_actions: tuple[tuple[StateT, tuple[ActionT, ...]], ...]

    @property
    def safe_actions(self) -> tuple[ActionT, ...]:
        """Candidates supported as safe in every state in this observation fiber."""
        return tuple(
            item.action for item in self.assessments if item.safe_for_all_states
        )

    @property
    def resolution(self) -> FiberResolution:
        """Classify the evidence state without collapsing unknown and conflict."""
        if self.safe_actions:
            return FiberResolution.SAFE_ACTIONS_FOUND
        if any(item.unknown_states for item in self.assessments):
            return FiberResolution.NEEDS_OBSERVATION
        if any(item.conflicted_states for item in self.assessments):
            return FiberResolution.CONFLICTING_EVIDENCE
        return FiberResolution.NO_COMMON_SAFE_ACTION

    @property
    def observer_refinement_can_help(self) -> bool:
        """Whether each state has some safe action but the current fiber has none."""
        return not self.safe_actions and all(
            actions for _, actions in self.per_state_safe_actions
        )


def analyze_observation_fiber(
    states: Sequence[StateT],
    candidate_actions: Sequence[ActionT],
    validity: Mapping[tuple[StateT, ActionT], Evidence],
) -> ObservationFiberAnalysis[StateT, ActionT]:
    """Find actions with unopposed positive evidence in every possible state.

    Missing state/action evidence is treated as unknown. Refutation or conflict
    in any state prevents that action from entering safe_actions. Positive
    evidence in one possible state is never enough to establish fiber-wide
    safety.

    The function is deliberately a planner analysis only. A safe action here
    remains subject to authenticated capability, source freshness, operation
    identity, resource/invariant checks, and receiver-owned commit validation.
    """
    state_tuple = tuple(states)
    action_tuple = tuple(candidate_actions)

    if not state_tuple:
        raise ValueError("states must contain at least one possible state")
    if not action_tuple:
        raise ValueError("candidate_actions must contain at least one action")

    try:
        if len(set(state_tuple)) != len(state_tuple):
            raise ValueError("states must be unique")
        if len(set(action_tuple)) != len(action_tuple):
            raise ValueError("candidate_actions must be unique")
    except TypeError as exc:
        raise TypeError("states and actions must be hashable") from exc

    for key, evidence in validity.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("validity keys must be (state, action) pairs")
        if key[0] in state_tuple and key[1] in action_tuple:
            if not isinstance(evidence, Evidence):
                raise TypeError("every supplied validity value must be Evidence")

    assessments: list[ActionAssessment[StateT, ActionT]] = []
    per_state_safe: list[tuple[StateT, tuple[ActionT, ...]]] = []

    for state in state_tuple:
        locally_safe: list[ActionT] = []
        for action in action_tuple:
            item = validity.get((state, action), Evidence.unknown())
            if item.supports and not item.refutes:
                locally_safe.append(action)
        per_state_safe.append((state, tuple(locally_safe)))

    for action in action_tuple:
        refuted: list[StateT] = []
        unknown: list[StateT] = []
        conflicted: list[StateT] = []

        for state in state_tuple:
            item = validity.get((state, action), Evidence.unknown())
            if item.supports and item.refutes:
                conflicted.append(state)
            elif item.refutes:
                refuted.append(state)
            elif not item.supports:
                unknown.append(state)

        assessments.append(
            ActionAssessment(
                action=action,
                safe_for_all_states=not (refuted or unknown or conflicted),
                refuted_states=tuple(refuted),
                unknown_states=tuple(unknown),
                conflicted_states=tuple(conflicted),
            )
        )

    return ObservationFiberAnalysis(
        states=state_tuple,
        assessments=tuple(assessments),
        per_state_safe_actions=tuple(per_state_safe),
    )


__all__ = [
    "ActionAssessment",
    "FiberResolution",
    "ObservationFiberAnalysis",
    "analyze_observation_fiber",
]

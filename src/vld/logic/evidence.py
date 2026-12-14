"""Four-valued evidence logic for operational decisions.

This algebra is intentionally separate from vld.triad.TruthDisposition.
Kleene K3 represents uncertainty in one guard evaluation; Evidence keeps
positive and negative support independent when observations are combined.

Evidence is not an authorization token. It records information about a
proposition; effect admission must additionally validate authority, freshness,
operation identity, resources, invariants, and commit ownership.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from vld.triad import TruthDisposition


class EvidenceStatus(str, Enum):
    """The four possible combinations of positive and negative evidence."""

    NEITHER = "neither"
    SUPPORT_ONLY = "support_only"
    REFUTATION_ONLY = "refutation_only"
    CONFLICT = "conflict"


@dataclass(frozen=True, slots=True)
class Evidence:
    """Independent positive and negative support for one proposition.

    The pair (supports, refutes) can represent absence of evidence and
    contradictory evidence without confusing either with a classical value.
    A Boolean is deliberately not implicit: callers must request an explicit
    lossy projection for a legacy Boolean-only interface.
    """

    supports: bool = False
    refutes: bool = False

    def __post_init__(self) -> None:
        if type(self.supports) is not bool or type(self.refutes) is not bool:
            raise TypeError("supports and refutes must be exact bool values")

    def __bool__(self) -> bool:
        raise TypeError(
            "Evidence has no implicit Boolean value; use legacy_projection() "
            "only at an explicit compatibility boundary"
        )

    @classmethod
    def unknown(cls) -> Evidence:
        """Construct neither positive nor negative evidence."""
        return cls(False, False)

    @classmethod
    def conflict(cls) -> Evidence:
        """Construct evidence that both supports and refutes the proposition."""
        return cls(True, True)

    @classmethod
    def from_bool(cls, value: bool) -> Evidence:
        """Embed a classical Boolean without losing its meaning."""
        if type(value) is not bool:
            raise TypeError("value must be an exact bool")
        return cls(value, not value)

    @classmethod
    def from_guard(cls, value: TruthDisposition) -> Evidence:
        """Embed a K3 guard result; indeterminate becomes unknown, not conflict.

        This conversion is intentionally lossy: a K3 result has no separate
        representation for contradictory evidence.
        """
        if value is TruthDisposition.TRUE:
            return cls(True, False)
        if value is TruthDisposition.FALSE:
            return cls(False, True)
        if value is TruthDisposition.INDETERMINATE:
            return cls.unknown()
        raise TypeError("value must be a TruthDisposition")

    @property
    def status(self) -> EvidenceStatus:
        if self.supports and self.refutes:
            return EvidenceStatus.CONFLICT
        if self.supports:
            return EvidenceStatus.SUPPORT_ONLY
        if self.refutes:
            return EvidenceStatus.REFUTATION_ONLY
        return EvidenceStatus.NEITHER

    @property
    def is_unknown(self) -> bool:
        return not self.supports and not self.refutes

    @property
    def is_conflict(self) -> bool:
        return self.supports and self.refutes

    def negate(self) -> Evidence:
        """Swap positive and negative support."""
        return Evidence(self.refutes, self.supports)

    def conjunction(self, other: Evidence) -> Evidence:
        """Belnap conjunction in the truth ordering."""
        if not isinstance(other, Evidence):
            return NotImplemented
        return Evidence(
            self.supports and other.supports,
            self.refutes or other.refutes,
        )

    def disjunction(self, other: Evidence) -> Evidence:
        """Belnap disjunction in the truth ordering."""
        if not isinstance(other, Evidence):
            return NotImplemented
        return Evidence(
            self.supports or other.supports,
            self.refutes and other.refutes,
        )

    def knowledge_join(self, other: Evidence) -> Evidence:
        """Accumulate independent evidence monotonically."""
        if not isinstance(other, Evidence):
            return NotImplemented
        return Evidence(
            self.supports or other.supports,
            self.refutes or other.refutes,
        )

    def knowledge_meet(self, other: Evidence) -> Evidence:
        """Return the common evidence in the information ordering."""
        if not isinstance(other, Evidence):
            return NotImplemented
        return Evidence(
            self.supports and other.supports,
            self.refutes and other.refutes,
        )

    def legacy_projection(self) -> bool:
        """Explicit lossy truth projection for a Boolean-only interface.

        Only support without refutation maps to true. This does not authorize
        an operation or replace capability/policy checks.
        """
        return self.supports and not self.refutes

    def guard_disposition(self) -> TruthDisposition:
        """Conservatively adapt evidence to the existing K3 guard interface."""
        if self.supports and not self.refutes:
            return TruthDisposition.TRUE
        if self.refutes and not self.supports:
            return TruthDisposition.FALSE
        return TruthDisposition.INDETERMINATE

    def __invert__(self) -> Evidence:
        return self.negate()

    def __and__(self, other: object) -> Evidence:
        if not isinstance(other, Evidence):
            return NotImplemented
        return self.conjunction(other)

    def __or__(self, other: object) -> Evidence:
        if not isinstance(other, Evidence):
            return NotImplemented
        return self.disjunction(other)


__all__ = ["Evidence", "EvidenceStatus"]

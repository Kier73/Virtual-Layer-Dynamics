"""Project ChronoVL — Computational Causal Renormalization (`vld.chronovl`).

Unifies exact zero-float dynamical renormalization inside `Virtual-Layer-Dynamics`:
  - `poly_algebra`: Active & read-only passive FileVisor discovery over GF(2), Z (with
    exact Kronecker cyclotomic spectral guard), Z_{2^k} (2-adic Local-PIR), Tropical (max, +)
    (Cuninghame-Green residuation + Karp exact rational eigenvalue), and Non-Abelian cascades.
  - `poincare_smatrix`: Autonomous 1D vacuum quasi-particle & S-Matrix EFT compiler +
    light-cone multi-cluster fallback.
  - `rule110_ether`: Zero-prior Turing-complete Rule 110 14-cell / period-7 Ether Crystal,
    Burgers charge conservation, and inelastic phase-gated reaction time-warp.
  - `bisim_navigator`: Poincaré micro-clock + D(pi)=0 bisimulation quotient tower +
    O(1) conservation unreachability proofs + hierarchical A* control synthesis.
  - `ecpu_monoid_scan`: Two-scale Tropical impulse monoid compiler + Blelloch prefix-scan +
    O(log P) live-edit MonoidSegmentTree.
  - `chrono_rosetta_v2`: Unified 3-tier self-renormalizing bytecode VM (Poly-Algebra +
    statically certified Acyclic-MUL Polynomial Koopman + Recursive Scale-2 RG +
    RAM-streaming Aligned E-CPU Monoid Segment Tree with FileVisor write-barrier).
"""
from .poly_algebra import (
    NEG_INF,
    check_spectral_bit_bound,
    discover_virtual_layers,
    exact_affine_pow,
    exact_z_fit_affine,
    exact_z_nullspace,
    gf2_affine_pow,
    gf2_fit_affine,
    gf2_nullspace,
    passive_discover_virtual_layers,
    prove_reachability_invariants,
    time_warp_state,
    tropical_fit_residuation,
    tropical_karp_eigenvalue,
    z2k_fit_affine_exact,
)
from .poincare_smatrix import PoincareSMatrixEngine
from .rule110_ether import EtherCrystalRenormalizer, rule110_step_ring
from .bisim_navigator import VirtualLayerNavigator
from .ecpu_monoid_scan import ECPUMonoidCompiler, MonoidElement, MonoidSegmentTree
from .chrono_rosetta_v2 import (
    AlignedMonoidSegmentTree,
    ChronoRosettaV2,
    ChronoVMv2,
    RAMStreamingVirtualLayer,
    analyze_acyclic_mul_polynomiality,
    eval_newton_gregory,
    newton_gregory_coeffs,
)

__all__ = [
    "AlignedMonoidSegmentTree",
    "ChronoRosettaV2",
    "ChronoVMv2",
    "ECPUMonoidCompiler",
    "EtherCrystalRenormalizer",
    "MonoidElement",
    "MonoidSegmentTree",
    "NEG_INF",
    "PoincareSMatrixEngine",
    "RAMStreamingVirtualLayer",
    "VirtualLayerNavigator",
    "analyze_acyclic_mul_polynomiality",
    "check_spectral_bit_bound",
    "discover_virtual_layers",
    "eval_newton_gregory",
    "exact_affine_pow",
    "exact_z_fit_affine",
    "exact_z_nullspace",
    "gf2_affine_pow",
    "gf2_fit_affine",
    "gf2_nullspace",
    "newton_gregory_coeffs",
    "passive_discover_virtual_layers",
    "prove_reachability_invariants",
    "rule110_step_ring",
    "time_warp_state",
    "tropical_fit_residuation",
    "tropical_karp_eigenvalue",
    "z2k_fit_affine_exact",
]

# Triangular-batch operator composition: a Virtual Layer research direction

**Date:** 2026-12-31  
**Status:** design note; no VLD runtime behavior is changed.

## Why this is relevant

The optimal exact Fourier construction uses a computation model in which many copies of a transform are computed together. In a suitable basis of the copy index, the complete operator is block lower triangular and every diagonal block is the intended exact transform. Off-diagonal blocks represent one-way cross-copy influence. Composition retains the desired diagonal operator.

This offers a precise algebraic candidate for the Virtual Layer's existing interest in representation changes, operator composition, observer-relative coordinates, and computation through communication.

## Candidate abstraction

A VLD operator-batch capability would need to represent:

- **Carrier:** finite or finitely presented state space and scalar domain.
- **Copy family:** independently addressable instances sharing a common operator.
- **Operator contract:** exact input/output semantics, linearity, domain and codomain.
- **Basis witness:** a copy-index coordinate system in which the batch is block lower triangular.
- **Diagonal invariant:** every diagonal block equals the target operator.
- **Dependency order:** off-diagonal influence flows only from earlier to later blocks.
- **Composition proof:** combined operators preserve the diagonal contract and have a bounded batch length.
- **Cost ledger:** gates, coefficient growth, basis metadata, memory traffic, setup, execution, and evidence verification.

A useful law from the source construction is that triangular computations of lengths \(H_i\) can be combined with length at most \(1+\sum_i(H_i-1)\), when the required compatible block ordering is supplied.

## Exact correction candidate

If an expensive operator \(T\) is replaced on the batch by \(\widetilde T\), and \(\Delta=T-\widetilde T\) is strictly block triangular and commutes with \(T\), then \(\Delta\) is nilpotent and

\[
e^T=e^{\widetilde T}\sum_{j=0}^{H-1}\frac{\Delta^j}{j!}.
\]

This is a potentially reusable exact correction mechanism. It must not be enabled without proof of all three conditions: strict triangularity, commutation, and coefficient-domain admissibility. Factorial denominators make finite-field transfer particularly delicate.

## Candidate VLD placements

1. **Operator composition layer:** retain structured linear operators as composable objects instead of eagerly materializing dense matrices.
2. **Observer-coordinate transport:** attach a basis-change witness and prove which observables are invariant under the coordinate change.
3. **Repeated Ground operations:** batch repeated linear transitions where cross-instance dependencies are one-way and semantically permitted.
4. **Evidence receipts:** record the operator contract, basis witness identity, diagonal checks, coefficient domain, cost model, and independent verification result.

## Hard boundaries

- A circuit-size theorem is not a wall-clock speedup guarantee.
- A proof-only basis change is not necessarily an executable coordinate conversion.
- Copying, indexing, serialization, network communication, and memory movement are not free in an ordinary software runtime.
- Nonlinear, partial, stochastic, stateful, or externally effectful operations do not inherit the theorem automatically.
- A modular implementation must reject coefficients whose denominators are not invertible in the selected modulus.

## Acceptance gate

Keep this as a research-level capability until a real VLD workload is identified, the algebraic contract is satisfied, an exact reference implementation exists, and end-to-end cost is measured. The first practical artifact should be a proof-carrying operator descriptor, not an automatic optimizer.

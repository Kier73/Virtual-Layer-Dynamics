# Fourier operator synthesis: two complementary invariants

**Date:** 2026-12-31  
**Status:** mathematical architecture note; no optimized Fourier runtime is claimed.

The optimal-size Walsh/Fourier construction suggests two distinct structural mechanisms that should remain separate in the Virtual Layer's operator model.

## 1. Shared-basis triangular batching

A batch is represented as a block-lower-triangular operator in a declared copy order, with a common target operator on every diagonal block. If two such batches share the same copy basis, composition preserves the triangular form and composes the diagonal targets:

\[
\operatorname{diag}(AB)=\operatorname{diag}(A)\operatorname{diag}(B).
\]

This gives a compositional invariant: auxiliary dependencies may accumulate below the diagonal without changing the independent operator represented on each diagonal copy.

VL-Math has a Lean formalization of this invariant in `VLMath.Core.TriangularBatch`.

## 2. Oriented low-rank factorization

A separate mechanism uses a matrix \(P\) factored through a smaller intermediate space:

\[
P=UV,
\]

with unit diagonal and an orientation condition: two distinct indices cannot have nonzero entries in both directions. The seed factorization has three states and a two-coordinate intermediate space. Tensor products preserve the diagonal and orientation properties while multiplying the intermediate dimensions.

VL-Math's `VLMath.ExactFourier.OrientedDigit` formalizes the seed and tensor closure. The factorization is an explicit low-rank witness; it is not a generic assertion that every operator has a small rank.

## 3. Why these mechanisms should not be conflated

- Triangular batching reduces repeated computation by sharing a basis and preserving diagonal semantics.
- Oriented factorization reduces the dimension of an intermediate representation.
- Sparse operators reduce the number of nonzero interactions.
- The exact circuit layer records and verifies the actual binary linear operations.

They can be composed, but each has a different proof obligation and cost model. In particular, a smaller intermediate dimension does not automatically imply fewer arithmetic operations, and a triangular batch does not automatically imply a smaller coefficient representation.

## 4. Suggested operator contract

An operator candidate should carry:

1. input and output state spaces;
2. its scalar field or ring;
3. an explicit circuit or factorization witness;
4. the invariant it preserves (diagonal target, orientation, sparsity, or exact matrix identity);
5. construction cost, execution cost, and peak workspace separately;
6. an independent exact oracle or proof receipt.

The runtime should select a representation only when its domain and invariant match the task. Dense transforms, sparse coefficient maps, low-rank restrictions, and finite-field lookup transforms are distinct capabilities.

## 5. Connection to the exact Fourier result

The external \(O(N\sqrt{\log N})\) linear-circuit result uses batching, low-rank/oriented devices, sparse matrix operations, and a uniform finite-abelian reduction. The result is an exact circuit-complexity theorem, not a promise of lower wall-clock time for every implementation.

In-Formation-Space now has:
- an exact rational binary-linear-circuit representation and digest-bound artifacts;
- a bounded-memory finite-field lookup WHT candidate with a conventional-butterfly fallback;
- a prime-length cyclotomic DFT reference circuit over \(\mathbb Q(\zeta_{4p})\);
- an audit of actual FFT/WHT call sites.

The optimized-size DFT/WHT circuit itself has not yet been ported. The existing FFT and butterfly paths remain independent references until exactness, scalar-domain compatibility, and measured performance are established.


## 6. Verified finite-order consequences

The VL-Math formalizations are now merged and Lean-verified:

- The off-diagonal error of a finite triangular batch is nilpotent with explicit exponent bounded by the number of copies.
- The oriented seed factors a three-state matrix through two intermediate coordinates.
- Tensoring preserves the orientation invariant and multiplies relative intermediate dimensions: \(2/3\) for one seed and \(4/9\) for two tensor copies.

This gives a concrete route to recursively shrinking intermediate representation relative to state dimension. The full recursive family and the optimal circuit-size recurrence are still separate proof/build targets.

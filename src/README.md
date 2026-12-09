# Setting Up a Derivation and Proof Library for VQE Excitation Ansätze in Lean 4

## Bottom Line

Lean 4 already has a verified quantum computing stack called **Quantum4Lean** that includes modules for VQE, Ansatz, Jordan-Wigner, and quantum chemistry. However, its `Ansatz.lean` is only 1.9 kB—it does not yet contain a full formalization of electron excitation operators (fermionic creation/annihilation pairs, excitation generators, or UCCSD-style cluster operators) with derivation proofs. You would be building on top of an existing foundation, not from scratch.

The practical path is: use Quantum4Lean's matrix and circuit infrastructure, formalize fermionic operators via existing Jordan-Wigner developments, then define excitation operators and prove their algebraic properties (nilpotency, anti-Hermiticity, etc.) as Lean theorems.

---

## 1. What Already Exists in Lean 4

### Quantum4Lean (most relevant)
- **Version**: v0.8.0, requires Lean 4.31.0
- **NISQ stack**: StateVector, Observables, VQE, QAOA, Density Matrix, Jordan-Wigner, quantum chemistry
- **Relevant modules**: `Quantum4LeanAnsatz.lean` (1.9 kB), `Quantum4LeanVQE.lean` (11.5 kB), `Quantum4LeanTheorems.lean` (8.7 kB)
- **Limitation**: The Ansatz module is minimal. You will need to extend it substantially.

### Jordan-Wigner formalizations (scattered but usable)
Several Lean 4 repositories contain Jordan-Wigner formalizations that you can adapt:
- **`FullOperator` and fermion words**: Defines fermionic creation operators via tensor products of Pauli matrices with Z-strings, and proves anticommutation relations (`fullC_anticomm_of_lt`)
- **Majorana operators and number operator**: Proves `numberOperator_eq_diagonal` and Majorana Clifford relations
- **Single-site ladder operators**: Proves Pauli exclusion (`σ⁺ σ⁺ = 0`) and anticommutation relations explicitly

These give you the fermionic operator foundation upon which excitation operators are built.

### Hilbert space infrastructure
Mathlib has `NormedAddCommGroup`, `CompleteSpace`, and `InnerProductSpace` typeclasses that together constitute a Hilbert space. The Lean community consensus is to use these directly rather than introducing a new `HilbertSpace` class.

---

## 2. Mathematical Definitions You Need to Formalize

### Electron excitation operator (fermionic)
For a single excitation from occupied orbital $`i`$ to virtual orbital $`a`$:
```math
\hat{T}_{ia} = a_a^\dagger a_i
```
where \(a^\dagger\) and \(a\) are fermionic creation and annihilation operators satisfying $`\{a_p, a_q^\dagger\} = \delta_{pq}`$.

For a double excitation:
```math
\hat{T}_{ijab} = a_a^\dagger a_b^\dagger a_j a_i
```

The **anti-Hermitian** generator used in unitary coupled cluster is:
```math
\hat{\tau}_{ia} = \hat{T}_{ia} - \hat{T}_{ia}^\dagger = a_a^\dagger a_i - a_i^\dagger a_a
```

The UCC ansatz is:
```math
|\psi(\boldsymbol{\theta})\rangle = e^{\sum_k \theta_k \hat{\tau}_k} |\psi_{\text{ref}}\rangle
```

### Key algebraic properties to prove
1. **Nilpotency**: $`\hat{\tau}_{ia}^3 = \hat{\tau}_{ia}`$ (for single excitations, due to the two-level structure after projection into the relevant subspace)
2. **Anti-Hermiticity**: $`\hat{\tau}^\dagger = -\hat{\tau}`$
3. **Fermionic anticommutation** of the underlying $`a, a^\dagger`$
4. **Excitation operator action on determinants**: $`\hat{T}_{ia} |\Phi_{\text{ref}}\rangle = |\Phi_i^a\rangle`$ (when $`i`$ is occupied and $`a`$ is virtual)
5. **Commutation relations** between different excitation operators (needed for Trotterization error analysis)

---

## 3. Concrete Lean 4 Formalization Strategy

### Step 1: Define the fermionic operator type
Reuse or adapt the `FullOperator N := Matrix (Assignment N) (Assignment N) ℂ` pattern from existing Jordan-Wigner code. An `Assignment N` is typically a function `Fin N → Bool` representing occupation numbers.

```lean
-- Reuse from existing Jordan-Wigner formalization
abbrev FermionOp (N : ℕ) := Matrix (Assignment N) (Assignment N) ℂ

-- Creation and annihilation operators (already defined in some repos)
def creation (j : Fin N) : FermionOp N := ...
def annihilation (j : Fin N) : FermionOp N := ...
```

### Step 2: Define excitation operators
```lean
-- Single excitation generator (anti-Hermitian)
def singleExcitation (i a : Fin N) : FermionOp N :=
  creation a * annihilation i - creation i * annihilation a

-- Double excitation
def doubleExcitation (i j a b : Fin N) : FermionOp N :=
  creation a * creation b * annihilation j * annihilation i
  - creation i * creation j * annihilation b * annihilation a
```

### Step 3: State and prove the key theorems

**Anti-Hermiticity** (requires proving adjoint properties of creation/annihilation):
```lean
theorem singleExcitation_antiHermitian (i a : Fin N) :
  (singleExcitation i a)ᴴ = - singleExcitation i a := by
  -- follows from (a†)ᴴ = a and (a)ᴴ = a†
  sorry
```

**Action on reference state** (requires defining Slater determinants and occupation predicates):
```lean
-- Reference determinant: occupied orbitals 0..n_occ-1
def referenceState (n_occ : ℕ) (h : n_occ ≤ N) : StateVector N := ...

theorem singleExcitation_action (i a : Fin N) (hi : i.val < n_occ) (ha : n_occ ≤ a.val) :
  singleExcitation i a *ᵥ referenceState n_occ h = 
  excitedDeterminant i a := by
  sorry
```

**Nilpotency on the physical subspace** (the excitation generator acts as a 2-level rotation):
```lean
theorem singleExcitation_cubed (i a : Fin N) :
  (singleExcitation i a)^3 = - singleExcitation i a := by
  -- follows from the anti-Hermitian two-level structure
  sorry
```

### Step 4: Define the UCC ansatz as an exponential
Lean 4 lacks a built-in matrix exponential in Mathlib for general complex matrices. You have two options:

**Option A**: Use `NormedSpace.exp` (the exponential map in a normed algebra). For finite-dimensional complex matrices, this is available via Mathlib. The existing Jordan-Wigner code uses `NormedSpace.exp` for the number parity operator:
```lean
def numberParity (N : ℕ) : FullOperator N :=
  NormedSpace.exp ((Real.pi * Complex.I) • numberOperator N)
```
You can define:
```lean
def uccAnsatz (params : List ℝ) (exciters : List (FermionOp N)) : FermionOp N :=
  NormedSpace.exp (∑ (θ, τ) in params.zip exciters, θ • τ)
```

**Option B**: For verified numerics, use Trotterized approximation and prove error bounds. This is more involved but more realistic for VQE.

### Step 5: Connect to VQE energy evaluation
The VQE objective is:
```math
E(\boldsymbol{\theta}) = \langle \psi_{\text{ref}} | e^{-\sum \theta_k \hat{\tau}_k} H e^{\sum \theta_k \hat{\tau}_k} | \psi_{\text{ref}} \rangle
```

In Lean, you would state this as an inner product and prove properties about its differentiability with respect to $`\boldsymbol{\theta}`$ (needed for gradient-based optimization, though VQE often uses COBYLA).

---

## 4. What You Need to Prove vs. Assume

### Must prove (core library contributions)
| Property | Difficulty | Dependencies |
|----------|-----------|--------------|
| Fermionic CAR: $`\{a_i, a_j^\dagger\} = \delta_{ij}`$ | Medium | Existing JW formalizations |
| Anti-Hermiticity of $`\hat{\tau}`$ | Easy | CAR + adjoint properties |
| Nilpotency of $`\hat{\tau}`$ | Medium | CAR + occupation structure |
| Action on Slater determinants | Medium | Define determinants first |
| Exponential unitarity: $`e^{i\theta \hat{\tau}}`$ is unitary when $`\hat{\tau}`$ is Hermitian (or $`e^{\theta \hat{\tau}}`$ is unitary when $`\hat{\tau}`$ is anti-Hermitian) | Medium | Mathlib's `NormedSpace.exp` properties |

### Can assume / import
- Hilbert space completeness (Mathlib `CompleteSpace`)
- Matrix algebra operations (Mathlib `Matrix`)
- Complex number arithmetic (Mathlib `Complex`)
- State vector normalization (define as a predicate, prove preservation under unitary evolution)

---

## 5. Practical Recommendations

**Start small.** Formalize the single excitation operator for a 2-orbital system (one occupied, one virtual) first. Prove all properties explicitly by `decide` or `native_decide` on the 4-dimensional Fock space. This validates your definitions before generalizing to $`N`$ orbitals.

**Leverage `native_decide` for finite checks.** Quantum4Lean uses `native_decide` extensively for Clifford circuit equivalence and proves 8 theorems with it. For small $`N`$ (e.g., 4–6 spin orbitals), you can verify algebraic identities computationally as a stepping stone before writing general proofs.

**Coordinate with existing repos.** The `trureturing` repository has working Jordan-Wigner code. If its license permits, fork and extend it rather than redefining fermionic operators. Quantum4Lean is on Reservoir and may accept contributions.

**Define a clear interface between "chemistry" and "quantum".** Keep the excitation operator definitions abstract (parameterized by occupied/virtual index sets) so that the same formalization works for UCCSD, UCCGSD, and multireference variants.

---

## 6. Example Skeleton

```lean
import Quantum4Lean
import Mathlib.Analysis.NormedSpace.Exponential
import Mathlib.Data.Matrix.Basic

open Matrix BigOperators

namespace VQE.Excitation

variable {N : ℕ}  -- number of spin orbitals

-- Occupation basis
abbrev Assignment := Fin N → Bool
abbrev Op := Matrix (Assignment N) (Assignment N) ℂ

-- Assume these are imported or defined
variable (create : Fin N → Op)
variable (annihilate : Fin N → Op)

-- Single excitation generator (anti-Hermitian)
noncomputable def τ_single (i a : Fin N) : Op :=
  create a * annihilate i - create i * annihilate a

-- Theorem: τ is anti-Hermitian
theorem τ_single_antiHermitian (i a : Fin N) :
  (τ_single create annihilate i a)ᴴ = - τ_single create annihilate i a := by
  -- uses CAR: {a_i, a_j†} = δ_ij
  sorry

-- Theorem: τ³ = -τ (on the physical subspace)
-- This encodes the two-level rotation structure
theorem τ_single_cubed (i a : Fin N) :
  (τ_single create annihilate i a)^3 = - τ_single create annihilate i a := by
  sorry

-- UCC ansatz with a single excitation
noncomputable def ucc_single (θ : ℝ) (i a : Fin N) : Op :=
  NormedSpace.exp (θ • τ_single create annihilate i a)

-- Theorem: UCC single-excitation operator is unitary
theorem ucc_single_unitary (θ : ℝ) (i a : Fin N) :
  (ucc_single create annihilate θ i a)ᴴ * (ucc_single create annihilate θ i a) = 1 := by
  -- follows from exp of anti-Hermitian is unitary
  sorry

end VQE.Excitation
```

---

## Summary

You are not starting from zero. The Lean 4 ecosystem has:
- **Matrix and Fock space infrastructure** (Mathlib + Quantum4Lean)
- **Fermionic operator formalizations** (Jordan-Wigner in multiple repos)
- **VQE scaffolding** (Quantum4Lean's `Quantum4LeanVQE.lean`)

What is missing—and what your library would contribute—is a **systematic formalization of electron excitation operators as anti-Hermitian generators**, with proofs of their algebraic properties (anti-Hermiticity, nilpotency, action on determinants) and their use in the UCC exponential ansatz. This is a well-scoped contribution that connects existing pieces into a coherent, proof-carrying VQE library.

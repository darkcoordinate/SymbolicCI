Save this as `lean-cheatsheet.md`:

# Lean 4 Cheat Sheet

Examples assume Lean 4 with Mathlib:

```lean
import Mathlib
```

## Definitions and evaluation

```lean
def double (n : Nat) : Nat := 2 * n
def greet (name : String) : String := "Hello, " ++ name

#eval double 5
#eval greet "Lean"
#check Nat
```

## Theorems and proofs

```lean
theorem add_zero_example (n : Nat) : n + 0 = n := by
  simp

theorem add_comm_example (a b : Nat) : a + b = b + a := by
  exact Nat.add_comm a b

theorem rewrite_example (a b : Nat) : a + b = b + a := by
  rw [Nat.add_comm]
```

`by` starts a tactic proof. Common tactics:

- `rfl` — prove an equality that holds by definition.
- `exact h` — use a proof or theorem named `h`.
- `simp` — simplify using Lean’s simplification rules.
- `rw [h]` — rewrite using a theorem or hypothesis.
- `intro h` — introduce a hypothesis.
- `constructor` — split a goal such as `P ∧ Q` into subgoals.
- `cases h` — split into cases.
- `induction n with ...` — prove a statement by induction.

## Logic

```lean
theorem and_swap (P Q : Prop) : P ∧ Q → Q ∧ P := by
  intro h
  exact ⟨h.right, h.left⟩

theorem implication_example (P Q R : Prop)
    (h₁ : P → Q) (h₂ : Q → R) : P → R := by
  intro hp
  exact h₂ (h₁ hp)
```

## Induction

```lean
theorem add_zero_by_induction (n : Nat) : n + 0 = n := by
  induction n with
  | zero =>
      rfl
  | succ n ih =>
      simp [ih]
```

In the successor case, `ih` is the induction hypothesis.

## Numbers and algebra

```lean
example : (37 : Nat) % 5 = 2 := by
  norm_num

example (x y : ℝ) : (x + y)^2 = x^2 + 2*x*y + y^2 := by
  ring
```

The type annotation `(37 : Nat)` tells Lean which number type to use. Other common types include `Int`, `Rat`, and `ℝ`.

## Finite and infinite sums

A finite sum uses `∑`:

```lean
#eval (∑ n ∈ Finset.range 4, n)  -- 6
```

An infinite sum uses `∑'`; it requires a convergence proof, so it generally can’t be evaluated like a finite sum.

## Handy commands

```lean
#check Nat.add_comm  -- show a declaration’s type
#print Nat.add_comm  -- show its definition or proof
#eval 2 + 3           -- evaluate an expression
```

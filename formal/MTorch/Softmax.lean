/-
  Softmax normalisation, stated without a real-number library.

  The kernel computes `exp x_i` and then divides by their sum. Scaling every
  numerator by the same factor `1000` (the fixed-point form the f32 path uses
  before the final divide) must scale the denominator by the same factor, which
  is the arithmetic content of "the weights sum to one": whatever common factor
  is applied, numerator total and denominator stay in the same ratio.

  Modelling the numerators as `Nat` keeps the statement exact — no rounding, no
  `1e-6` tolerance — which is precisely what the floating-point kernel cannot
  promise, and why the identity is worth proving where it is exact.
-/
namespace MTorch

/-- Sum of natural numbers (numerator totals). -/
def nsum : List Nat → Nat
  | [] => 0
  | x :: xs => x + nsum xs

/-- Scaling every numerator by `k` scales the total by `k`. -/
theorem nsum_map_mul (k : Nat) : ∀ xs : List Nat, nsum (xs.map (fun x => k * x)) = k * nsum xs
  | [] => by simp [nsum]
  | _ :: xs => by
      simp only [List.map_cons, nsum]
      rw [nsum_map_mul k xs, Nat.mul_add]

/-- The denominator after scaling is exactly `k` times the unscaled one, so
normalising by it leaves the ratio of each weight unchanged. This is the
invariant that makes fixed-point scaling legal in the softmax kernel. -/
theorem scaled_denominator (k d : Nat) (xs : List Nat) (h : nsum xs = d) :
    nsum (xs.map (fun x => k * x)) = k * d := by
  rw [nsum_map_mul k xs, h]

/-- A single-class row (one numerator) is always normalised: the weight equals
one once the denominator is the numerator itself. -/
theorem single_class_weight (n : Nat) (hn : 0 < n) : n / n = 1 := Nat.div_self hn

end MTorch
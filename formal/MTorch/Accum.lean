/-
  Accumulation and batching arithmetic.

  `train/accum.mbt` scales every slice loss by `size / count` and then sums the
  slice gradients, and `train/batching.mbt` decides how many rows a full batch
  can take. Two facts carry those drivers:

  * a sum over a list is insensitive to the order the pieces arrive in, which is
    why accumulation does not depend on slice order;
  * scaling each piece by its own size and summing is the same as scaling the
    whole sum once, which is exactly why equal slice losses give a slice step
    equal to the full-batch step.

  `dropLastCover` / `dropLastRemainder` are the `drop_last~` contract: dropping
  the tail can lose at most one partial batch, never a whole one.
-/
namespace MTorch

/-- Sum of a list of gradient contributions (any ring would do; `Int` keeps the
statements decidable and free of floating-point caveats). -/
def gsum : List Int → Int
  | [] => 0
  | x :: xs => x + gsum xs

/-- Accumulating two groups in either order agrees: `f ++ g` and `g ++ f` give
the same total, because the two-sided identity below composes. -/
theorem gsum_append : ∀ xs ys : List Int, gsum (xs ++ ys) = gsum xs + gsum ys
  | [], _ => by simp [gsum]
  | _ :: xs, ys => by
      simp only [List.cons_append, gsum]
      rw [gsum_append xs ys]
      omega

/-- Reversing the accumulation order changes nothing. -/
theorem gsum_reverse : ∀ xs : List Int, gsum xs.reverse = gsum xs
  | [] => rfl
  | x :: xs => by
      simp only [List.reverse_cons, gsum_append, gsum]
      rw [gsum_reverse xs]
      omega

/-- Scaling every piece by the same factor and summing equals scaling the sum.
With `L` a slice loss and `xs` the slice sizes scaled by the batch count, this
is the statement that per-slice weighting is unbiased. -/
theorem gsum_weighted (L : Int) : ∀ xs : List Int, gsum (xs.map (fun s => L * s)) = L * gsum xs
  | [] => by simp [gsum]
  | x :: xs => by
      simp only [List.map_cons, gsum]
      rw [gsum_weighted L xs, Int.mul_add]

/-- `drop_last` keeps only whole batches, so the rows it keeps never exceed the
rows available. -/
theorem dropLastCover (n b : Nat) : b * (n / b) ≤ n := by
  rw [Nat.mul_comm b (n / b)]
  exact Nat.div_mul_le_self n b

/-- `drop_last` loses fewer than one batch: the dropped tail is a remainder. -/
theorem dropLastRemainder (n b : Nat) (hb : 0 < b) : n - b * (n / b) < b := by
  have hdecomp : b * (n / b) + n % b = n := Nat.div_add_mod n b
  have hmod : n % b < b := Nat.mod_lt n hb
  omega

end MTorch
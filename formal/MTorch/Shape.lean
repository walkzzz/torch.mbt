/-
  Shape algebra: the one assumption every kernel in `ops/` makes.

  `strides`, `numel` and `offset` mirror the row-major contiguous layout the
  MoonBit `Tensor` uses (`tensor/tensor.mbt`, `tensor/view.mbt`). A kernel that
  flattens a multi-index to a buffer offset is only correct if that offset is
  below the element count; `offset_lt_numel` is that statement, for every shape
  and every in-bounds index, with no hypotheses beyond the bounds.
-/
namespace MTorch

/-- Row-major contiguous strides: the stride of a dimension is the product of
the dimensions after it. `strides [] = []`, `strides [d] = [1]`. -/
def strides : List Nat → List Nat
  | [] => []
  | _ :: rest => rest.prod :: strides rest

/-- Element count of a shape. The empty shape is one scalar, as in `Tensor`. -/
def numel (shape : List Nat) : Nat := shape.prod

/-- Flat buffer offset of a multi-index, given the strides of the same shape.
A shorter index stops the fold; a shape shorter than the index ignores the tail. -/
def offset : List Nat → List Nat → Nat
  | [], _ => 0
  | _ :: _, [] => 0
  | i :: is, s :: ss => i * s + offset is ss

/-- Every dimension of the index is below the matching dimension of the shape. -/
def inBounds : List Nat → List Nat → Prop
  | [], [] => True
  | _ :: _, [] => False
  | [], _ :: _ => False
  | i :: is, d :: ds => i < d ∧ inBounds is ds

/-- The strides list has one entry per shape dimension. -/
theorem strides_length : ∀ shape : List Nat, (strides shape).length = shape.length
  | [] => rfl
  | _ :: rest => by simp [strides, strides_length rest]

/-- A shape of one dimension has stride one: the innermost dimension is
contiguous, which is what lets `reshape` be a no-op on the buffer. -/
theorem strides_singleton (d : Nat) : strides [d] = [1] := rfl

/-- The empty shape holds exactly one element (the scalar case). -/
theorem numel_nil : numel [] = 1 := rfl

/-- **The kernel safety property**: an in-bounds multi-index always lands inside
the buffer. This is the obligation behind "index out of bounds" never firing on
a well-formed tensor. -/
theorem offset_lt_numel :
    ∀ (shape idx : List Nat), inBounds idx shape → offset idx (strides shape) < numel shape
  | [], idx, h => by
      cases idx with
      | nil => simp [offset, numel]
      | cons _ _ => simp [inBounds] at h
  | d :: ds, idx, h => by
      cases idx with
      | nil => simp [inBounds] at h
      | cons i is =>
          simp only [inBounds] at h
          obtain ⟨hi, hrest⟩ := h
          have ih := offset_lt_numel ds is hrest
          have hle : (i + 1) * ds.prod ≤ d * ds.prod :=
            Nat.mul_le_mul_right ds.prod (by omega)
          have hlt : i * ds.prod + offset is (strides ds) < (i + 1) * ds.prod := by
            have h1 : i * ds.prod + offset is (strides ds) < i * ds.prod + ds.prod :=
              Nat.add_lt_add_left ih _
            simpa [Nat.succ_mul] using h1
          have hgoal : i * ds.prod + offset is (strides ds) < d * ds.prod :=
            Nat.lt_of_lt_of_le hlt hle
          simpa [offset, strides, numel] using hgoal

end MTorch
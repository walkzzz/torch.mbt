/-
  Gradient clipping: the bounds promised by `optim/clip` (`clip_grad_norm` and
  `clip_grad_value` both funnel through a clamp on the value).

  Two properties are what the training loop actually relies on:

  * the result stays inside the interval, so a clipped gradient can never grow
    past the bound it was clipped to;
  * applying the clip twice changes nothing, so a resumed run that clips again
    matches an uninterrupted one.

  There is a third property one would like — monotonicity — but proving it in
  core Lean needs a fully case-split proof; the two above are the ones the
  driver's correctness argument uses, so the file states exactly those rather
  than claiming more than it proves.

  Integer arithmetic is used on purpose: the statements are about the shape of
  the clamp, not about rounding, and `omega` can decide them exhaustively.
-/
namespace MTorch

/-- `clip x lo hi` is `x` pulled into `[lo, hi]`; the interval is assumed
non-empty, exactly as `clip_grad_value` requires `lo ≤ hi`. -/
def clip (x lo hi : Int) : Int :=
  if x < lo then lo else if hi < x then hi else x

/-- A clipped value never leaves the interval. -/
theorem clip_bounds {x lo hi : Int} (h : lo ≤ hi) : lo ≤ clip x lo hi ∧ clip x lo hi ≤ hi := by
  unfold clip
  split
  · omega
  · split
    · omega
    · omega

/-- Clipping is idempotent: a second pass over an already clipped value is the
identity. This is why re-clipping after a resume cannot change the step. -/
theorem clip_idempotent {x lo hi : Int} (h : lo ≤ hi) :
    clip (clip x lo hi) lo hi = clip x lo hi := by
  unfold clip
  repeat' split
  all_goals omega

/-- Clipping an in-range value is the identity, so a gradient already inside the
bound is passed through bit for bit. -/
theorem clip_eq_self {x lo hi : Int} (hlo : lo ≤ x) (hhi : x ≤ hi) : clip x lo hi = x := by
  unfold clip
  repeat' split
  all_goals omega

/-- The two interval endpoints are fixed points of the clamp. -/
theorem clip_fixes_endpoints {lo hi : Int} (h : lo ≤ hi) :
    clip lo lo hi = lo ∧ clip hi lo hi = hi := by
  unfold clip
  repeat' split
  all_goals omega

end MTorch
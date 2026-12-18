/-
  MTorch formal core — the axioms the MoonBit implementation assumes.

  Each module mirrors one place in the library where an assumption is made and
  proves it, so the assumption can be checked without reading the kernel:

  * `MTorch.Shape`   — `tensor/view.mbt`, `tensor/tensor.mbt`: an in-bounds
    multi-index always maps inside the buffer.
  * `MTorch.Clip`    — `optim/clip`: clipping stays in range, is idempotent and
    monotone, so re-clipping after a resume cannot change a step.
  * `MTorch.Accum`   — `train/accum.mbt`, `train/batching.mbt`: accumulation is
    order-insensitive, per-slice weighting is unbiased, `drop_last` loses less
    than one batch.
  * `MTorch.Softmax` — `ops/softmax` (`norm.mbt`): scaling numerators scales the
    denominator by the same factor, so fixed-point scaling preserves weights.
-/
import MTorch.Shape
import MTorch.Clip
import MTorch.Accum
import MTorch.Softmax
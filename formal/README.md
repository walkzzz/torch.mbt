# MTorch formal core

The assumptions the MoonBit kernels make, written down as Lean 4 theorems so they
can be checked without reading the kernels.

| Module | MoonBit counterpart | What is proved |
|---|---|---|
| `MTorch/Shape.lean` | `tensor/tensor.mbt`, `tensor/view.mbt` | `offset_lt_numel`: an in-bounds multi-index always lands inside the buffer; `strides` has one entry per dimension; the innermost dimension has stride one |
| `MTorch/Clip.lean` | `optim/clip` (`clip_grad_value`, `clip_grad_norm`) | a clipped value stays in `[lo, hi]`; clipping is idempotent; an in-range value is passed through; both endpoints are fixed points |
| `MTorch/Accum.lean` | `train/accum.mbt`, `train/batching.mbt` | gradient accumulation is order-insensitive (`gsum_append`, `gsum_reverse`); per-slice weighting equals weighting the sum (`gsum_weighted`); `drop_last` keeps at most `n` rows and loses less than one batch |
| `MTorch/Softmax.lean` | `ops/norm.mbt` (`softmax`) | scaling every numerator by `k` scales the denominator by `k`, so fixed-point scaling preserves the weights; a one-class row is normalised |

16 theorems, no `sorry`, no `axiom`: the audit script fails the build if either
appears.

## Build

The project pins its toolchain in `lean-toolchain` (`leanprover/lean4:v4.36.0`),
so an installed elan resolves the right compiler on its own:

```bash
cd formal
lake build
```

Expected output ends with `Build completed successfully (12 jobs).` Cold build is
about 5 s; there is no Mathlib dependency, so nothing is fetched from the
network.

If the pin needs to move, change `lean-toolchain` and rebuild — the proofs use
only core Lean (`omega`, `split`, structural induction on `List`), so a version
bump is normally uneventful.

## Checking

```bash
node scripts/check_formal.mjs            # static: files, toolchain pin, no holes
node scripts/check_formal.mjs --self-test
node scripts/check_formal.mjs --build    # also runs lake build
```

The static half runs in CI (`quality` job) because it needs no Lean toolchain and
still catches the two failure modes that matter: a proof quietly replaced by
`sorry`, and an `axiom` standing in for a theorem. The `--build` half is for a
machine with Lean installed; the release that introduced this directory recorded
`Build completed successfully (12 jobs).` as evidence.

## Scope

These are the *axioms* — the properties kernels assume — not a model of the
whole library. Tensor arithmetic itself is IEEE `f32`, where associativity does
not hold, so proving ring laws over `f32` would prove something the code does not
do. The files therefore state exactly what holds exactly: index bounds, clamp
behaviour, accumulation order-insensitivity, denominator scaling, `drop_last`
arithmetic.
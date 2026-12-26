///|
/// The seed a layer's **bias** is filled from, given the seed its weight used.
///
/// Why this is not just `seed + 1`:
///
/// `-1` means "do not reproduce" (a fresh stream per construction), and every
/// derived seed is checked against the same sentinel. `seed + 1` in `Int32`
/// wraps at the top of the range: `seed = Int32::max` gives
/// `-2147483648`, which is negative, so the bias fell back to the sentinel and
/// was filled from the *unseeded* stream. Measured before the fix (S198):
/// `Linear::new(2, 2, seed=2147483647)` and `Linear::new(2, 2)` had
/// **bit-identical biases**, while their weights differed — a model whose
/// weight followed the seed and whose bias did not.
///
/// The arithmetic is done in `Int64` for the same reason `conv2d` does its
/// padding arithmetic there (S156): a parameter that the caller chose freely
/// should not be able to wrap into a different meaning. On overflow the
/// derivation wraps to `0`, which is reachable only from `seed = -1` — and `-1`
/// never reaches this branch.
fn bias_seed_of(seed : Int32) -> Int32 {
  if seed < 0 {
    return -1
  }
  let next = seed.to_int64() + 1L
  if next > 2147483647L {
    0
  } else {
    next.to_int()
  }
}

///|
/// 复合层（`MultiheadAttention`、`TransformerBlock`）派生各子层种子的起点。
///
/// 显式 seed 直接用它；默认（`seed < 0`）取一条**每个实例都不同**的正起点。
///
/// 为什么默认不能把 `-1` 一路往下传：`@random.Rand::chacha8()` 对**任何**负 seed
/// 都是同一条固定流，于是四个子层、两层 MHA 会逐位相同。S199 实测：
/// 两个默认的 `MultiheadAttention::new(4, 2)` 的 `q_proj.weight` **完全相同**
/// （`q_default_same = true`）。
///
/// 旧代码用一个固定常数绕开这件事（MHA 是 `211`、`TransformerBlock` 是 `307`），
/// 代价是「默认不复现」被悄悄改成了「默认固定」——而且 `seed = 211` 与不传 seed
/// 得到同一个模型，这是一个没人知道的别名。
fn sub_layer_anchor(seed : Int32) -> Int64 {
  if seed < 0 {
    1L + @core.fresh_id().to_int64() * 13L
  } else {
    seed.to_int64()
  }
}

///|
/// 子层种子 = `anchor + offset` 折回 `Int32` 的非负半轴。
///
/// 在 `Int64` 里加，是为了 `seed = Int32::max` 时不再回绕成负数（S198 的同一教训）；
/// 取模落在 `[0, 2147483646]`，所以结果永远非负，也永远不会落进「不复现」哨兵。
/// 代价：`seed = 0` 与 `seed = 2147483647` 的子层会撞（差正好 `2^31 - 1`）。
/// 可以接受——显式种子本来就没有「全局唯一」的承诺，而默认路径由 `fresh_id()` 保证不同。
fn sub_layer_seed(anchor : Int64, offset : Int64) -> Int32 {
  ((anchor + offset) % 2147483647L).to_int()
}

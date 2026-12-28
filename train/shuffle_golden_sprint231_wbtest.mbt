///|
/// S231: 洗牌只被验过「同一个种子给同一个结果」，从没被验过「这个种子给哪个结果」。
///
/// `train/batching.mbt:17` 的 LCG 步进
///
/// ```text
/// (state * 1103515245 + 12345) & 0x7fffffff
/// ```
///
/// 把 `+` 改成 `-` 之后全套用例仍然全绿 —— 因为现有断言全是
/// 「同种子同结果」（可复现）与「结果是 `0 .. n-1` 的一个排列」（是同构），
/// 这两条对**任何**确定性生成器都成立，包括一个换了常数的生成器。
///
/// 但模块自己的文档写的是「同一个种子必须在 native / wasm / js 上产出同一个 epoch，
/// 否则报告过的一次训练跑不出来」。跨后端一致只保证「同一份代码在两个后端上一样」，
/// 它管不了**跨版本**：换掉常数后，上一版报告的 `seed=42` 那一轮批次分配就再也复现不出来。
///
/// 所以这里钉住**具体的排列**，并且期望值不是从当前实现的输出抄下来的 ——
/// 它是按 Fisher-Yates（自 `n-1` 递减，`j = state % (i+1)`）独立算出来的参考值，
/// 两边的 LCG 都按 `mod 2^31` 计算，`Int32` 回绕后取低 31 位与它同值。

///|
test "shuffled_indices matches the published permutation for a given seed" {
  // n = 10, seed = 42 —— 文档与示例里最常出现的组合。
  assert_eq(shuffled_indices(10, seed=42), [4, 3, 0, 5, 2, 6, 9, 1, 8, 7])
  // n = 16, seed = 2026：更长的排列，让「只对短排列碰巧相等」不可能解释这个结果。
  assert_eq(shuffled_indices(16, seed=2026), [
    6, 1, 4, 12, 0, 10, 2, 8, 14, 9, 5, 3, 7, 15, 13, 11,
  ])
  // n = 3, seed = 7：最短的非平凡排列。
  assert_eq(shuffled_indices(3, seed=7), [2, 1, 0])
}

///|
test "seed zero is the documented fallback to 12345, and the fallback is observable" {
  // `lcg_seed` 把 0 换成 12345：这是文档写下的行为，而不是「0 就直接用 0」。
  // 把 `if s == 0 { 12345 }` 删掉或改成别的常数，这条会红；只压「同种子同结果」不会。
  assert_eq(shuffled_indices(7, seed=0), [0, 3, 6, 1, 4, 5, 2])
  assert_eq(shuffled_indices(7, seed=0), shuffled_indices(7, seed=12345))
  // 负种子照 `& 0x7fffffff` 取正：`-1` 与 `0x7fffffff` 是同一个状态。
  assert_eq(shuffled_indices(7, seed=-1), shuffled_indices(7, seed=0x7fffffff))
}

///|
test "epoch_batches walks the published permutation, and drop_last only trims the tail" {
  let batches = epoch_batches(10, batch_size=4, seed=42)
  // 头两批各 4 个，最后一批 2 个：顺序必须与上面的排列逐位相同。
  assert_eq(batches, [[4, 3, 0, 5], [2, 6, 9, 1], [8, 7]])
  let dropped = epoch_batches(10, batch_size=4, seed=42, drop_last=true)
  assert_eq(dropped, [[4, 3, 0, 5], [2, 6, 9, 1]])
  // drop_last 只裁掉尾巴，不能改变前面任何一批的内容。
  assert_eq(dropped[0], batches[0])
  assert_eq(dropped[1], batches[1])
}

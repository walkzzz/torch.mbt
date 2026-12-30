///|
/// N-G14 / issue #8 的验收：预分配 + `slice_assign` 必须与「每步 `concat` 历史」逐位相同。
///
/// 这条用例跑的就是移山（moonmind）解码时的真实形状：`[B, n_kv, S_max, hd]` 预分配、
/// 游标推进、每步只写 `[B, n_kv, T_new, hd]`。`concat` 那一侧是现状路径，`slice_assign`
/// 那一侧是上游这次新加的入口 —— 两边若差一个元素，说明「就地写」把 offset 或块长算错了，
/// 而那正是这条 API 唯一可能错的地方。
test "preallocated cache plus slice_assign equals per-step concat" {
  let batch = 2
  let heads = 4
  let max_seq = 32
  let hd = 8
  let dst = @tensor.zeros([batch, heads, max_seq, hd])
  let mut past : @tensor.Tensor? = None
  let mut cursor = 0
  let mut seed = 7
  for step in [3, 1, 4, 2] {
    let fresh = @tensor.randn([batch, heads, step, hd], seed~)
    let merged = match past {
      None => fresh
      Some(p) => concat(p, fresh, dim=2)
    }
    let _ = dst.slice_assign(fresh, 2, cursor)
    let prefix = narrow(dst, 2, 0, cursor + step)
    assert_eq(prefix.numel(), merged.numel())
    assert_true(prefix.allclose(merged, atol=0.0, rtol=0.0))
    past = Some(merged)
    cursor = cursor + step
    seed = seed + 10
  }
  // 游标之后没被写脏：预分配区仍是 0（下一步会写到这里）
  let tail = narrow(dst, 2, cursor, max_seq - cursor)
  let mut i = 0
  while i < tail.numel() {
    assert_eq(tail.data[i], 0.0)
    i = i + 1
  }
  // 长度口径：写满 10 步，与 concat 侧的历史长度一致
  assert_eq(cursor, 10)
}

///|
/// 连写两步不覆盖前一步：游标只前进、不回头（解码每 token 都要求这一点）。
test "two appends in a row keep both rows" {
  let dst = @tensor.zeros([1, 1, 4, 2])
  let first = @tensor.Tensor::from_data([1.0, 2.0], [1, 1, 1, 2])
  let second = @tensor.Tensor::from_data([3.0, 4.0], [1, 1, 1, 2])
  let _ = dst.slice_assign(first, 2, 0)
  let _ = dst.slice_assign(second, 2, 1)
  assert_eq(dst.at([0, 0, 0, 0]), 1.0)
  assert_eq(dst.at([0, 0, 0, 1]), 2.0)
  assert_eq(dst.at([0, 0, 1, 0]), 3.0)
  assert_eq(dst.at([0, 0, 1, 1]), 4.0)
  // 与 concat 同口径
  assert_true(narrow(dst, 2, 0, 2).allclose(concat(first, second, dim=2)))
}

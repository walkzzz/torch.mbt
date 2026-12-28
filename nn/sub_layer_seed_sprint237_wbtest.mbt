///|
/// S237: 子层种子的派生是一个**闭式**，而既有用例只问「不同 / 非负」。
///
/// `nn/seed.mbt:61`
///
/// ```text
/// ((anchor + offset) % 2147483647L).to_int()
/// ```
///
/// `+` 改成 `-` 之后存活：既有用例问的是「两个默认实例的权重不同」「显式 seed 可复现」
/// 「`Int32::max` 不回绕成负数」。这三条对 `anchor - offset` 同样成立 ——
/// 换成一个减法，子层照样各不相同、照样复现、照样非负，只是**每个子层拿到的权重
/// 换了一条流**。这是「让被测符号消失」的另一面：断言没有落到派生式本身。
///
/// 判据只能写成闭式：给出 (anchor, offset) 就要给出唯一的 Int32。
/// 这条判据也顺便钉住文件头声明的两件事：`Int64` 里加（`Int32::max` 附近不回绕）、
/// 取模落在 `[0, 2147483646]`。

///|
test "a sub-layer seed is anchor + offset, folded into the non-negative half axis" {
  // 普通情形：加法的结果直接就是种子。
  assert_eq(sub_layer_seed(10L, 5L), 15)
  assert_eq(sub_layer_seed(0L, 0L), 0)
  assert_eq(sub_layer_seed(7L, 1L), 8)
  // 低位越过 Int32 上限，但在 Int64 里加：2147483640 + 10 = 2147483650，
  // 折回后是 3。`-` 在这里给 2147483630 —— 两个数都以 `21474836` 开头，形状一样，值不同。
  assert_eq(sub_layer_seed(2147483640L, 10L), 3)
  // 正好是锚点等于 Int32::max 的那一格。
  assert_eq(sub_layer_seed(2147483647L, 1L), 1)
  assert_eq(sub_layer_seed(2147483647L, 0L), 0)
  // 取模的余数永远在 [0, 2147483646]，即永远不为负、永远不落进 -1 哨兵。
  for anchor in [0L, 1L, 2147483646L, 2147483647L, 4294967294L] {
    for offset in [0L, 1L, 2L, 6L] {
      let s = sub_layer_seed(anchor, offset)
      assert_true(
        s >= 0,
        msg="sub-layer seed went negative for \{anchor}+\{offset}",
      )
      assert_true(s < 2147483647, msg="sub-layer seed hit the fold modulus")
    }
  }
}

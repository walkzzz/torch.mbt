///|
/// Sprint 215: `Dropout::new` 的 key 选择是 `if seed >= 0 { seed } else { derived }`。
/// 变异实测把这个 `>=` 改成 `>`（`nn/dropout.mbt:33`）后，`moon test -p walkzzz/torch/nn`
/// 全套仍绿——既有的三条种子用例用的是 `seed=3` / `4` / `9`，没有一条落在 `seed=0`。
///
/// `seed=0` 是合法输入（`seed >= 0` 的闭区间下界，也与 `Linear::new` 的约定一致）：
/// 它必须走「显式种子」那一支，两次构造抽出同一条遮罩序列。改坏之后 `0` 掉进
/// 「`-1 - fresh_id()`」的派生支，每构造一次 key 就不同，可重建模型这件事在
/// `seed=0` 上消失——而全套用例看不出来。
///
/// 这一条只钉边界本身：`seed=0` 两次必须逐位相同。不比较它与「无种子」的差异
/// （那是概率断言，两层遮罩偶然相同就会假红），也不数 0 与 1 的 key
/// （内部表示，不属于对外契约）。
fn s215_equal(a : Array[Double], b : Array[Double]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i in 0..<a.length() {
    if a[i] != b[i] {
      return false
    }
  }
  true
}

///|
test "seed=0 is an explicit seed: it must replay, not derive" {
  // 64 个元素、p=0.5：两层遮罩逐位相同的概率是 2^-64，偶然通过不可能。
  let x = @tensor.ones([64], requires_grad=false)
  let a = Dropout::new(0.5, seed=0).apply(x)
  let b = Dropout::new(0.5, seed=0).apply(x)
  assert_true(
    s215_equal(a.data, b.data),
    msg="seed=0 没有复现：>= 被改成 > 后 0 掉进了派生支（key = -1 - fresh_id()）",
  )
  // 遮罩里必须还有存活元素，否则「相同」可能只是两次都全丢。
  let mut survivors = 0
  for v in a.data {
    if v != 0.0 {
      survivors = survivors + 1
    }
  }
  assert_true(survivors > 0, msg="seed=0 的遮罩把 64 个元素全丢了")
}

///|
/// 同一条边界的另一侧：`seed=0` 与同参数的「无种子」构造不应被当成同一支。
/// 用十次构造里至少出现两个不同的遮罩来判，避免单次偶然。
test "seed=0 and the derived branch are different keys" {
  let x = @tensor.ones([64], requires_grad=false)
  let seeded = Dropout::new(0.5, seed=0).apply(x).data
  let mut differences = 0
  for _ in 0..<10 {
    let derived = Dropout::new(0.5).apply(x).data
    if !s215_equal(seeded, derived) {
      differences = differences + 1
    }
  }
  assert_true(
    differences >= 9,
    msg="seed=0 与派生支十次里有 \{differences} 次相同：0 可能被当成『没给种子』",
  )
}

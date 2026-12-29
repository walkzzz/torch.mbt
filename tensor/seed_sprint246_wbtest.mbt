///|
/// S246 / G30：全局随机种子（`manual_seed` / `seed_state`）。
///
/// 之前 `rand`/`randn`/`uniform` 的 `seed=-1` 走 `new_rand` 的 `seed < 0` 分支，
/// 也就是不带 key 的 `@random.Rand::chacha8()` —— 那**不是熵**，是一条固定流：
/// 同一个进程里两次调用、两个进程之间，都返回同一组数（这正是 `seed_alias_wbtest`
/// 能钉住"两次负种子调用完全一致"的原因）。于是权重初始化、`Dropout`、打乱各自
/// 只见一条流，既换不了也复现不了；想拿到第二条流，只能把种子手工穿进每个调用点。
///
/// 这几条用例钉的是"可复现"的五件事，顺序按坏了之后的危害排：
///
/// 1. 同一个种子重放，逐位相同（否则种子只是装饰）；
/// 2. 同一次种子里连续两次抽样**不同**（否则整个 epoch 只见过一批数据，
///    loss 曲线看着正常、模型其实在过拟合同一批样本）；
/// 3. `seed_state` 能把抽样位置一起搬走（只存种子不存位置，恢复后会重放已经
///    消费过的批次）；
/// 4. 显式 `seed=` 不受全局位置影响（两条入口不能互相污染）；
/// 5. 没有 `manual_seed` 时行为与 0.1.399 逐字节相同（没人调它就被搬动，是回归）。
///
/// 每条用例开头和结尾都 `clear_seed()`：全局状态是进程级的，留下一个种子会把
/// 同包里依赖老契约的用例弄红 —— 那是测试互相踩，不是被测代码错。

///|
test "s246 manual_seed replays the same stream" {
  manual_seed(7)
  let first = rand([6])
  manual_seed(7)
  let again = rand([6])
  clear_seed()
  assert_eq(first.data, again.data)
}

///|
test "s246 two draws under one seed are different" {
  manual_seed(7)
  let a = rand([6])
  let b = rand([6])
  assert_true(a.data != b.data)
  // 这一对必须按"序列"重放，而不是同一批再来一次。
  manual_seed(7)
  let a2 = rand([6])
  let b2 = rand([6])
  clear_seed()
  assert_eq(a.data, a2.data)
  assert_eq(b.data, b2.data)
}

///|
test "s246 different seeds give different streams" {
  manual_seed(7)
  let a = randn([8])
  manual_seed(8)
  let b = randn([8])
  clear_seed()
  assert_true(a.data != b.data)
}

///|
test "s246 seed_state carries the draw position, not just the seed" {
  manual_seed(11)
  ignore(rand([4]))
  let (base, offset) = seed_state()
  let next = rand([4])
  // 恢复这对状态必须重放 `next`；只恢复 base（offset 归零）不能，
  // 因为那个位置已经被消费过了。
  set_seed_state(base, offset)
  let replay = rand([4])
  set_seed_state(base, 0)
  let from_zero = rand([4])
  clear_seed()
  assert_eq(next.data, replay.data)
  assert_true(from_zero.data != next.data)
}

///|
test "s246 without manual_seed the old fixed stream is untouched" {
  clear_seed()
  assert_true(!is_seeded())
  // 有意保留的 0.1.399 契约：没有全局种子时 `seed=-1` 是一条固定流，
  // 两次抽样完全一致。改这条分支会搬动每一个已有调用方的数字。
  let a = rand([6])
  let b = rand([6])
  assert_eq(a.data, b.data)
  // 种上之后，序列才开始前进。
  manual_seed(7)
  let c = rand([6])
  let d = rand([6])
  clear_seed()
  assert_true(c.data != d.data)
  for v in a.data {
    assert_true(v >= 0.0 && v < 1.0)
  }
}

///|
test "s246 an explicit seed still wins over the global one" {
  manual_seed(7)
  let global_first = rand([4], seed=-1)
  let explicit = rand([4], seed=99)
  // 显式种子的答案与全局位置无关：把全局流推两步，同一个显式种子还必须一样。
  manual_seed(7)
  ignore(rand([4], seed=-1))
  ignore(rand([4], seed=-1))
  let explicit_again = rand([4], seed=99)
  clear_seed()
  assert_eq(explicit.data, explicit_again.data)
  assert_true(global_first.data != explicit.data)
}

///|
test "s246 uniform and randn follow the global stream too" {
  manual_seed(3)
  let u1 = uniform([4], -1.0, 1.0)
  let n1 = randn([4])
  manual_seed(3)
  let u2 = uniform([4], -1.0, 1.0)
  let n2 = randn([4])
  // 交错是有序的：`uniform` 吃掉一个位置，法线抽样必须落在第二条流上。
  manual_seed(3)
  let n_only = randn([4])
  clear_seed()
  assert_eq(u1.data, u2.data)
  assert_eq(n1.data, n2.data)
  assert_true(n_only.data != n1.data)
}

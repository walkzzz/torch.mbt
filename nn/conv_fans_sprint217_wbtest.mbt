///|
/// Sprint 217: `Conv2d::new` 把 `fan_in = in_channels * k * k` 与
/// `fan_out = out_channels * k * k` 交给初始化策略。变异实测把第 45 行的
/// `fan_out` 换成整数除（`out_channels / k / k`）后没有任何用例变红——
/// 默认初始化 `Default` 的 `uniform_bound` 只读 `fan_in`，所以**只有显式选了
/// xavier 策略的层才会看见 `fan_out`**，而 Conv2d 的用例从来没传过 `init~`。
///
/// 这条用例不靠分布统计（max/min 只是逼近边界，会抖），而是把「Conv2d 传进去的
/// 两个数」直接钉住：同一个种子、同一个形状，一条用 `Init::xavier_uniform()`
/// 建层，另一条用 `Init::xavier_uniform().tensor(...)` 把 `fan_in = in*k*k`、
/// `fan_out = out*k*k` 显式传进去——两边的权重必须逐位相同。`fan_out` 被改小
/// （或改成 0）时 xavier 的界从 `sqrt(6/(18+54))` 变成别的数，逐位相等立刻破。
fn s217_same(a : @tensor.Tensor, b : @tensor.Tensor) -> Bool {
  if a.numel() != b.numel() {
    return false
  }
  for i in 0..<a.numel() {
    if a.data[i] != b.data[i] {
      return false
    }
  }
  true
}

///|
test "Conv2d hands init the true fan_in / fan_out" {
  let k = 3
  let in_ch = 2
  let out_ch = 6
  let layer = Conv2d::new(
    in_ch,
    out_ch,
    k,
    stride=1,
    padding=0,
    seed=217,
    init=Init::xavier_uniform(),
  )
  let expected = Init::xavier_uniform().tensor(
    [out_ch, in_ch, k, k],
    fan_in=in_ch * k * k,
    fan_out=out_ch * k * k,
    requires_grad=true,
    seed=217,
  )
  assert_eq(layer.weight.shape, [out_ch, in_ch, k, k])
  assert_true(
    s217_same(layer.weight, expected),
    msg="Conv2d 的权重与「fan_in=18 / fan_out=54 的 xavier_uniform」不同：层传进去的两个扇出数不是 in*k*k 与 out*k*k",
  )
  // 非零对照：fan_out 真的参与了界（18+54 vs 18），两条权重不应相同
  let only_in = Init::xavier_uniform().tensor(
    [out_ch, in_ch, k, k],
    fan_in=in_ch * k * k,
    fan_out=0,
    requires_grad=true,
    seed=217,
  )
  assert_false(
    s217_same(layer.weight, only_in),
    msg="fan_out 没有参与 xavier 的界：层权重与 fan_out=0 时逐位相同",
  )
}

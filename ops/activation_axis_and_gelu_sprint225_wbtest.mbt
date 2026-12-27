///|
/// S225：`activation.mbt` 的四个 survivor 分成两组，各自都只在一个坐标被钉死时才成立。
///
/// 第一组（`:206` `:213` `:245`）是 `log_softmax` 的三处 `outer` / `base` 记账：
/// `outer = numel / (dim_size * inner)`、`base = o * dim_size * inner + i`。
/// 既有每一条 `log_softmax` 用例都走 `dim=1` 的二维输入（`inner == 1`），于是
/// `i` 恒为 0、`dim_size * inner` 与 `dim_size / inner` 同值 —— 三处一起存活。
/// 同一文件里的 `softmax` 有 `ops/ops_grad_wbtest.mbt:41` 的 `dim=0` 二维梯度用例，
/// 它的 `i` 会跑到 3，所以 `softmax` 的同一行是被测过的。差的就是 `log_softmax` 这一边。
///
/// 第二组（`:62`）是 `gelu` 的 backward 里重算 `inner = c * (x + 0.044715 x³)`：
/// 把 `+` 改成 `-` 之后，`tanh` 的自变量整条反过来，梯度从 1.08296 变成 1.08699
/// —— **只有 0.37%**。唯一覆盖它的是 `gradcheck/ops_check.mbt` 的 `row_vjp`，
/// 容差 5e-2，于是「梯度等于导数」这件事被容差吸收掉了。
///
/// 两条用例都按仓库的实际存储口径取容差：`Tensor` 只有 f32 系列 dtype
/// （`core.DType` 是 `F32/F16/BF16/I32/I64/BOOL`，没有 F64），所以前向结果带
/// ~1e-7 的量化误差，中心差分的步长不能小到让量化误差占主导。
test "log_softmax 在非末轴上按列记账" {
  // [2, 3] 上沿 dim=0 归约：dim_size = 2、inner = 3，i 会真的跑 0..2，
  // base 里的 `+ i` 才有意义（dim=1 时 inner == 1，i 恒为 0）。
  //
  // 三列的输入差 **互不相同**（3 / 4 / 8）：若 base 丢掉 `+ i`、三列都读第 0 列，
  // 结果依旧「每列相同」，用同差的三列是看不出来的 —— 这一点是这条用例的设计前提。
  let x = @tensor.Tensor::from_data(
    [0.0, 1.0, 2.0, 3.0, 5.0, 10.0],
    [2, 3],
    requires_grad=true,
  )
  let lp = log_softmax(x, dim=0)
  assert_eq(lp.shape, [2, 3])
  let gaps = [3.0, 4.0, 8.0]
  let tops = [-3.048587351573742, -4.0181499279178094, -8.000335406372896]
  let bottoms = [
    -0.04858735157374196, -0.01814992791780978, -0.0003354063728956624,
  ]
  for j in 0..<3 {
    let a = lp.get2(0, j)
    let b = lp.get2(1, j)
    // 差必须等于该列输入的差（shift 在相减时抵消）。
    assert_true(
      (b - a - gaps[j]).abs() < 1.0e-5,
      msg="第 \{j} 列的差是 \{b - a}",
    )
    // 三列的绝对值各不相同，这是 base 里 `+ i` 的判据。
    assert_true((a - tops[j]).abs() < 1.0e-5, msg="第 \{j} 列上格是 \{a}")
    assert_true(
      (b - bottoms[j]).abs() < 1.0e-5,
      msg="第 \{j} 列下格是 \{b}",
    )
  }
  // backward：`sum(log_softmax)` 沿 dim=0 的梯度是 `1 - 2 * softmax`（每列两个元素）。
  sum(lp).backward()
  let grad_top = [0.9051482536448664, 0.9640275800758169, 0.999329299739067]
  let grad_bottom = [
    -0.9051482536448665, -0.9640275800758169, -0.999329299739067,
  ]
  let g = x.grad.unwrap()
  for j in 0..<3 {
    assert_true(
      (g[j] - grad_top[j]).abs() < 1.0e-4,
      msg="列 \{j} 上格梯度是 \{g[j]}",
    )
    assert_true(
      (g[3 + j] - grad_bottom[j]).abs() < 1.0e-4,
      msg="列 \{j} 下格梯度是 \{g[3 + j]}",
    )
  }
}

///|
/// `gelu` 的 tanh 近似里有一个奇次项 `0.044715 x³`。它只影响 `|x| > 0` 的样本，
/// 而 `gradcheck` 的容差 5e-2 把 `|x| ~ 1` 处的符号差放过去了。
///
/// 判据写成「梯度等于导数」这条定义本身，用中心差分复核；不重写
/// `0.5 (1 + th) + 0.5 x (1 - th²) c (1 + 3 * 0.044715 x²)` 这个算式，
/// 免得把实现细节钉成契约。步长取 `1e-3`：f32 存储下 `1e-5` 的差分会只剩
/// 量化噪声（实测 `1e-5` 量出的是 1.08480，真值 1.08296），不能拿来做判据。
test "gelu 的 backward 在奇次项上等于导数" {
  let points = [1.0, -1.5]
  for p in points {
    let x = @tensor.Tensor::from_data([p], [1], requires_grad=true)
    sum(gelu(x)).backward()
    let analytic = x.grad.unwrap()[0]
    let h = 1.0e-3
    let up = gelu(@tensor.Tensor::from_data([p + h], [1])).data[0]
    let down = gelu(@tensor.Tensor::from_data([p - h], [1])).data[0]
    let numeric = (up - down) / (2.0 * h)
    assert_true(
      (analytic - numeric).abs() < 2.0e-4 * (1.0 + numeric.abs()),
      msg="x=\{p} 处 analytic=\{analytic} numeric=\{numeric}",
    )
  }
}

///|
/// S223: `conv.mbt` 的 backward 按「输出通道 × 输入通道」两级偏移记账，而此前
/// 每一条 conv2d 的梯度用例都是 `[1,1,4,4]` 对 `[1,1,3,3]` —— `c == 1` 且
/// `o == 1`。在这个角上，`oo * c * kh * kw` 写成 `oo / c * kh * kw` 结果一样，
/// `+ cc * kh * kw` 写成 `-` 也一样，因为两项分别是 `oo` 与 `0`。于是「权重梯度
/// 落到别的通道上」这种错，形状、元素数、报错文案全都正常，只有数值不对。
///
/// 这里用 `1x1` 核避开窗口几何，只用通道数把两级偏移分开：`out[o] = Σ_c x[c] * w[o][c]`，
/// 所以 `dL/dx[c] = Σ_o w[o][c]`、`dL/dw[o][c] = Σ_positions x[c]`，都是整数，
/// 可以逐元素钉死而不是靠容差。
test "conv2d backward 按输出通道与输入通道分别记账" {
  // c = 2, o = 3, 1x1 核，stride 1，无 padding：每个输出元素就是一个点积。
  let x = @tensor.Tensor::from_data(
    [2.0, 5.0, 3.0, 7.0],
    [1, 2, 1, 2],
    requires_grad=true,
  )
  let w = @tensor.Tensor::from_data(
    [1.0, 10.0, 100.0, 1000.0, 0.5, 0.25],
    [3, 2, 1, 1],
    requires_grad=true,
  )
  let y = conv2d(x, w, None)
  assert_eq(y.shape, [1, 3, 1, 2])
  // o=0: 2*1+3*10, 5*1+7*10 ; o=1: 2*100+3*1000, 5*100+7*1000 ; o=2: 2*0.5+3*0.25, 5*0.5+7*0.25
  assert_eq(y.data, [32.0, 75.0, 3200.0, 7500.0, 1.75, 4.25])

  sum(y).backward()
  // dL/dx[c][pos] = Σ_o w[o][c]，与位置无关。
  assert_eq(x.grad.unwrap(), [101.5, 101.5, 1010.25, 1010.25])
  // dL/dw[o][c] = Σ_pos x[c][pos]，与输出通道无关 —— 三个通道段必须各自拿到
  // 自己的 7.0 / 10.0，而不是把某一段重复三遍或写进相邻通道。
  assert_eq(w.grad.unwrap(), [7.0, 10.0, 7.0, 10.0, 7.0, 10.0])
}

///|
/// 通道记账的第三个乘数：`in_n = nn * c * h * w` 是 batch 段原点。只补 `c >= 2`
/// 还不够 —— `n == 1` 时 `nn / c` 与 `nn * c` 都等于 0，把 `*` 改成 `/` 依然安静。
/// 只有样本数与通道数同时大于 1，样本 1 的输入梯度才会被写到样本 0 的格子上。
test "conv2d backward 在 batch 与通道同时大于 1 时不串位" {
  // n = 2, c = 2, o = 2, 1x1 核。
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2, 1, 1],
    requires_grad=true,
  )
  let w = @tensor.Tensor::from_data(
    [1.0, 10.0, 100.0, 1000.0],
    [2, 2, 1, 1],
    requires_grad=true,
  )
  let y = conv2d(x, w, None)
  assert_eq(y.shape, [2, 2, 1, 1])
  // n0: [1*1+2*10, 1*100+2*1000] ; n1: [3*1+4*10, 3*100+4*1000]
  assert_eq(y.data, [21.0, 2100.0, 43.0, 4300.0])

  sum(y).backward()
  // 每个样本、每个通道都要拿到自己的那一段：c0 → 1+100 = 101，c1 → 10+1000 = 1010。
  assert_eq(x.grad.unwrap(), [101.0, 1010.0, 101.0, 1010.0])
  // 权重看到的是两个样本之和：c0 → 1+3 = 4，c1 → 2+4 = 6。
  assert_eq(w.grad.unwrap(), [4.0, 6.0, 4.0, 6.0])
}

///|
/// 同一处冷路径的第二个前提：`max_pool2d` 的 NaN 兜底扫描要按「当前窗口的原点」
/// 取址，而既有 NaN 用例（`nan_best_wbtest.mbt`）全部是 `2x2` 输入 + 核 2 + stride 2,
/// 只有一个窗口，`oh * s` 与 `ow * s` 恒为 0。把 `+` 改成 `-` 后两个乘数仍然乘的是 0,
/// 于是「多窗口时扫描偏到隔壁窗口」这件事从来没有被看见过。
///
/// 用例把 NaN 放在**通配窗口**内、且放在偏移之后才够得着的那一格：偏移一旦反向，
/// 兜底扫描扫的是另一组元素，看不见 NaN，就会把该窗口池化成某个有限的极大值。
test "max_pool2d 的 NaN 兜底扫描按窗口原点取址" {
  let nan = 0.0 / 0.0
  // 4x4、核 2、stride 2 → 四个窗口，互不重叠。
  let base : Array[Double] = []
  for i in 0..<16 {
    base.push((i + 1).to_double())
  }

  // (a) NaN 在窗口 (1,1) 的最后一格（idx 14）：偏移反向时扫的是 idx 6,7,10,11,
  // 那里没有 NaN，于是该窗口会返回 16.0。
  let a : Array[Double] = []
  for i in 0..<16 {
    a.push(if i == 14 { nan } else { base[i] })
  }
  let ya = max_pool2d(
    @tensor.Tensor::from_data(a, [1, 1, 4, 4], requires_grad=true),
    2,
  )
  assert_eq(ya.shape, [1, 1, 2, 2])
  assert_eq(ya.data[0], 6.0)
  assert_eq(ya.data[1], 8.0)
  assert_eq(ya.data[2], 14.0)
  if !ya.data[3].is_nan() {
    fail("窗口 (1,1) 含 NaN 却池化成 \{ya.data[3]}")
  }
  // 兜底路径同时决定梯度落点：NaN 那格必须拿到梯度，别的格子不能。
  let xa = @tensor.Tensor::from_data(a, [1, 1, 4, 4], requires_grad=true)
  let ya2 = max_pool2d(xa, 2)
  sum(ya2).backward()
  let ga = xa.grad.unwrap()
  // 四个窗口各贡献 1 分：三个有限窗口落在自己的极大值上（5 / 7 / 13），
  // NaN 窗口落在兜底扫描选中的那一格（14）。
  let winners = [5, 7, 13, 14]
  for i in 0..<16 {
    let want = if winners.contains(i) { 1.0 } else { 0.0 }
    if ga[i] != want {
      fail("梯度在 \{i} 是 \{ga[i]}，应为 \{want}")
    }
  }

  // (b) NaN 在窗口 (0,1) 的最后一格（idx 7）：列偏移反向时扫的是列 0..1,
  // 那里没有 NaN，于是该窗口会返回 6.0。
  let b : Array[Double] = []
  for i in 0..<16 {
    b.push(if i == 7 { nan } else { base[i] })
  }
  let yb = max_pool2d(@tensor.Tensor::from_data(b, [1, 1, 4, 4]), 2)
  assert_eq(yb.data[0], 6.0)
  if !yb.data[1].is_nan() {
    fail("窗口 (0,1) 含 NaN 却池化成 \{yb.data[1]}")
  }
  assert_eq(yb.data[2], 14.0)
  assert_eq(yb.data[3], 16.0)
}

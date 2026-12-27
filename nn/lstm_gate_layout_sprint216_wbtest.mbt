///|
/// Sprint 216: `LSTMCell` 把四个门按 `[i; f; g; o]` 摞进同一个 `Linear` 的
/// `4 * hidden` 行里，切片偏移是 `2 * hidden`（g 门）与 `3 * hidden`（o 门）。
///
/// 变异实测把这两处换成 `/`（整数除：`2 * hidden → 2 / hidden`、`3 * hidden →
/// 3 / hidden`）后没有任何用例变红：既有的 LSTM 用例只断言形状、`c` 会动、
/// `h` 的 tanh 上界和梯度存在——**门序本身没有一条数值判据**。门序是模块的对外
/// 契约（权重按 `[i; f; g; o]` 摞），摆错位置时上面四条断言一起通过。
///
/// 这一条用解析值钉住门序，不靠 golden 输出：
/// - 所有投影权重先清零，`g` 门的四行（4、5）固定为 100（`tanh(100) == 1.0`，
///   于是 `i * g` 这一项在探针下不为 0，`i` / `f` / `o` 三个门才互相分得开）；
/// - 再把某一行置 200（`sigmoid(200) == 1.0`），看 `c'` 与 `h'` 是否按公式移动；
/// - `prev_c = 2`、`prev_h = 0`，于是四个分支的 `(c', h')` 两两不同：
///   baseline `(1.5, 0.5·tanh 1.5)`、i 探针 `(2.0, 0.5·tanh 2.0)`、
///   f 探针 `(2.5, 0.5·tanh 2.5)`、o 探针 `(1.5, tanh 1.5)`。
fn s216_zero(t : @tensor.Tensor) -> Unit {
  for i in 0..<t.numel() {
    t.data[i] = 0.0
  }
}

///|
/// 张量按 f32 存（`tanh` 结果实测 0.45257413387298584 而双精度是
/// 0.4525741268224332），所以容差取 1e-6：四个分支之间最小间距是
/// 0.030（baseline 0.4526 vs i 探针 0.4820），差三个数量级。
fn s216_close(got : Double, want : Double) -> Bool {
  (got - want).abs() <= 1.0e-6
}

///|
fn s216_step(
  cell : LSTMCell,
  x : @tensor.Tensor,
  h0 : @tensor.Tensor,
  c0 : @tensor.Tensor,
  row : Int32,
) -> (Double, Double) raise @core.TorchError {
  for i in 0..<cell.x_proj.weight.numel() {
    cell.x_proj.weight.data[i] = 0.0
  }
  // g 门的常数，让 i / f / o 的探针有东西可乘
  s216_set_row(cell.x_proj.weight, 4, 100.0)
  s216_set_row(cell.x_proj.weight, 5, 100.0)
  if row >= 0 {
    s216_set_row(cell.x_proj.weight, row, 200.0)
  }
  let (h, c) = cell.apply(x, state=Some((h0, c0)))
  (c.data[0], h.data[0])
}

///|
/// 权重按 `[4*hidden, in]` 行主序存，所以「第 r 行」的起点是 `r * in`，不是 `r`。
fn s216_set_row(t : @tensor.Tensor, row : Int32, value : Double) -> Unit {
  let stride = t.shape[1]
  for c in 0..<stride {
    t.data[row * stride + c] = value
  }
}

///|
/// 第二条探针走**另一条通路**：`gx` 全零、常数与峰都放进 `h_proj`，`prev_h = 1`。
/// 变异实测里 `gh` 的两处切片（第 104、110 行）在第一条用例下仍能存活——因为那里
/// `prev_h = 0`、`h_proj` 权重全零，`gh` 恒为 0，切哪一段都看不出差别。
fn s216_step_h(
  cell : LSTMCell,
  x : @tensor.Tensor,
  h0 : @tensor.Tensor,
  c0 : @tensor.Tensor,
  row : Int32,
) -> (Double, Double) raise @core.TorchError {
  for i in 0..<cell.h_proj.weight.numel() {
    cell.h_proj.weight.data[i] = 0.0
  }
  s216_set_row(cell.h_proj.weight, 4, 100.0)
  s216_set_row(cell.h_proj.weight, 5, 100.0)
  if row >= 0 {
    s216_set_row(cell.h_proj.weight, row, 200.0)
  }
  let (h, c) = cell.apply(x, state=Some((h0, c0)))
  (c.data[0], h.data[0])
}

///|
test "gate layout, hidden path: the same slices must hold for h_proj" {
  let cell = LSTMCell::new(1, 2, seed=217)
  s216_zero(cell.x_proj.weight)
  s216_zero(cell.h_proj.weight)
  match cell.x_proj.bias {
    Some(b) => s216_zero(b)
    None => ()
  }
  match cell.h_proj.bias {
    Some(b) => s216_zero(b)
    None => ()
  }
  let x = @tensor.zeros([1, 1])
  let h0 = @tensor.ones([1, 2])
  let c0 = @tensor.zeros([1, 2])
  c0.data[0] = 2.0
  c0.data[1] = 2.0
  let (c_base, h_base) = s216_step_h(cell, x, h0, c0, -1)
  assert_true(
    s216_close(c_base, 1.5),
    msg="hidden 通路 baseline c' 期望 1.5，实得 \{c_base}（gh 的 g 段没落在 2*hidden）",
  )
  assert_true(
    s216_close(h_base, 0.4525741268224332),
    msg="hidden 通路 baseline h' 期望 0.5*tanh(1.5)，实得 \{h_base}",
  )
  let (c_i, _) = s216_step_h(cell, x, h0, c0, 0)
  assert_true(
    s216_close(c_i, 2.0),
    msg="hidden 通路 i 探针 c' 期望 2.0，实得 \{c_i}",
  )
  let (c_f, _) = s216_step_h(cell, x, h0, c0, 2)
  assert_true(
    s216_close(c_f, 2.5),
    msg="hidden 通路 f 探针 c' 期望 2.5，实得 \{c_f}",
  )
  let (c_o, h_o) = s216_step_h(cell, x, h0, c0, 6)
  assert_true(
    s216_close(c_o, 1.5),
    msg="hidden 通路 o 探针 c' 期望 1.5，实得 \{c_o}",
  )
  assert_true(
    s216_close(h_o, 0.9051482536448664),
    msg="hidden 通路 o 探针 h' 期望 tanh(1.5)，实得 \{h_o}（gh 的 o 段没落在 3*hidden）",
  )
}

///|
test "gate layout [i; f; g; o]: a spike in one slice moves c/h as the formula says" {
  let cell = LSTMCell::new(1, 2, seed=216)
  assert_eq(
    cell.x_proj.weight.shape,
    [8, 1],
    msg="x_proj 权重应是 [4*hidden, in]",
  )
  s216_zero(cell.x_proj.weight)
  s216_zero(cell.h_proj.weight)
  match cell.x_proj.bias {
    Some(b) => s216_zero(b)
    None => ()
  }
  match cell.h_proj.bias {
    Some(b) => s216_zero(b)
    None => ()
  }
  let x = @tensor.ones([1, 1])
  let h0 = @tensor.zeros([1, 2])
  let c0 = @tensor.zeros([1, 2])
  c0.data[0] = 2.0
  c0.data[1] = 2.0
  // baseline：i = f = o = 0.5、g = 1 → c' = 0.5*2 + 0.5*1
  let (c_base, h_base) = s216_step(cell, x, h0, c0, -1)
  assert_true(
    s216_close(c_base, 1.5),
    msg="baseline c' 期望 1.5，实得 \{c_base}（g 门四行没有被读到 4*hidden 的布局里）",
  )
  assert_true(
    s216_close(h_base, 0.4525741268224332),
    msg="baseline h' 期望 0.5*tanh(1.5)，实得 \{h_base}",
  )
  // i 门（rows 0,1）：i = 1 → c' = 0.5*2 + 1*1
  let (c_i, h_i) = s216_step(cell, x, h0, c0, 0)
  assert_true(
    s216_close(c_i, 2.0),
    msg="i 探针 c' 期望 2.0，实得 \{c_i}",
  )
  assert_true(
    s216_close(h_i, 0.48201379003790845),
    msg="i 探针 h' 期望 0.5*tanh(2.0)，实得 \{h_i}",
  )
  // f 门（rows 2,3）：f = 1 → c' = 1*2 + 0.5*1
  let (c_f, h_f) = s216_step(cell, x, h0, c0, 2)
  assert_true(
    s216_close(c_f, 2.5),
    msg="f 探针 c' 期望 2.5，实得 \{c_f}",
  )
  assert_true(
    s216_close(h_f, 0.49330714907571516),
    msg="f 探针 h' 期望 0.5*tanh(2.5)，实得 \{h_f}",
  )
  // o 门（rows 6,7）：o = 1 → c' 仍 1.5，但 h' = tanh(1.5) 而不是它的一半
  let (c_o, h_o) = s216_step(cell, x, h0, c0, 6)
  assert_true(
    s216_close(c_o, 1.5),
    msg="o 探针 c' 期望 1.5，实得 \{c_o}",
  )
  assert_true(
    s216_close(h_o, 0.9051482536448664),
    msg="o 探针 h' 期望 tanh(1.5)，实得 \{h_o}",
  )
}

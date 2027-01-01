///|
/// `Tensor::copy` 曾经是 `from_data(self.data.copy())`：`data.copy()` 一份缓冲，
/// `from_data` 再 `Array::make` 一份、逐元素 `cast_value` 一遍。12 MiB 的张量上
/// 这多出来的一整份分配 + 全量写是本机最贵的一步（`cmd/f32prefill` 探针：
/// 单次 12 MiB 分配填零 3.8–4.4 ms；`cmd/ltbench` 同进程 A/B：11666 → 4557 µs）。
///
/// 0.1.477（S324）改成直接构造。少了的那遍 `cast_value` 是恒等的，因为本仓的
/// 每条构造路径在写入时都已经 cast 过；但「恒等」这件事必须是测出来的，不是
/// 推出来的 —— 下面四条就是那条等号。
test "copy reproduces every value bit for bit" {
  let rows = 64
  let cols = 96
  let flat = Array::makei(rows * cols, i => {
    ((i * 7 % 23).to_double() - 11.0) / 13.0
  })
  let x = Tensor::from_data(flat, [rows, cols], dtype=@core.F64)
  let c = x.copy()
  assert_eq(c.shape, [rows, cols])
  let mut diff = 0
  for i in 0..<(rows * cols) {
    if c.data[i] != x.data[i] {
      diff = diff + 1
    }
  }
  assert_eq(diff, 0)
}

///|
/// F32 存贮的路径最容易出错：`self.data` 里已经是 cast 到 f32 之后再存回
/// `Double` 的值，直接搬过来必须仍是那个值，而不是原始的 f64。
test "copy keeps an f32 tensor's rounded values" {
  let raw = [0.1, 1.0 / 3.0, 2.5]
  let x = Tensor::from_data(raw, [3], dtype=@core.F32)
  let c = x.copy()
  assert_true(c.dtype == @core.F32)
  let mut diff = 0
  for i in 0..<3 {
    if c.data[i] != x.data[i] {
      diff = diff + 1
    }
  }
  assert_eq(diff, 0)
  // 与「再 cast 一遍」的结果一致：这正是旧路会做的那次多余写入。
  let mut cast_diff = 0
  for i in 0..<3 {
    if c.data[i] != @core.F32.cast_value(raw[i]) {
      cast_diff = cast_diff + 1
    }
  }
  assert_eq(cast_diff, 0)
}

///|
/// 直接构造必须自己把 `strides` 与 `name` 填对 —— 旧路是 `from_data` 里
/// `contiguous_strides(shape)` 的副产物，绕开它就绕开了那次计算。
test "copy keeps contiguous strides and the name" {
  let x = Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    dtype=@core.F64,
  )
  let c = x.copy()
  assert_eq(c.strides, @core.contiguous_strides([2, 3]))
  let named = x.set_name("w")
  let cn = named.copy()
  assert_eq(cn.name, "w")
}

///|
/// 正常的 shape 不该让 `copy` 抛；这条同时把签名里那个 `raise` 守住 ——
/// 校验留在原地，只是从「顺手在 `from_data` 里做」变成「在这里显式做」。
test "copy accepts a consistent shape without raising" {
  let x = Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2], dtype=@core.F64)
  let ok = try {
    let c = x.copy()
    c.numel() == 4
  } catch {
    _ => false
  }
  assert_true(ok)
}

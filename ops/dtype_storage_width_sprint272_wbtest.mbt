///|
/// S272: dtype 是**存贮位宽**，不是内核位宽（收件箱 #3 / N-G11）。
///
/// `Tensor.data` 恒为 `Array[Double]`，所有算子在 f64 上累加，写回时经
/// `DType::cast_value` 舍入一次。于是三件事可以当场断言，而不是只写一句
/// 「文档说 f32 不加速」：
/// ① `f32` 张量里存的是 f32 舍入后的**那个** double（`0.1` →
///    `0.10000000149011612`），`f64` 张量保留原 double；
/// ② `f32` 张量的 matmul 结果等于「按 f64 算完再 `cast_value` 一次」——三条
///    1 + 2⁻²⁴ + 2⁻²⁴ 在 f64 里累加得到 1 + 2⁻²³（f32 可表示），一次舍入保留
///    它；若内核真在 f32 里逐步舍入，第一步 1 + 2⁻²⁴ 就会按半到偶回到 1.0，
///    答案变成 1.0。这一位差把「f32 只是存贮」与「f32 是内核」分开；
/// ③ `f32` 与 `f64` 两份同值输入走同一条 tiled 内核：f32 结果逐元素等于
///    `f64` 结果的 f32 舍入。
test "f32 rounds on storage while f64 keeps the double bit for bit" {
  let t32 = @tensor.Tensor::from_data([0.1], [1], dtype=@core.DType::F32)
  assert_true(
    t32.data[0] == @core.DType::F32.cast_value(0.1),
    msg="f32 storage = \{t32.data[0]}, expected the f32-rounded double",
  )
  assert_true(
    t32.data[0] != 0.1,
    msg="f32 storage kept the double-precision 0.1; cast_value did not run",
  )
  let t64 = @tensor.Tensor::from_data([0.1], [1], dtype=@core.DType::F64)
  assert_true(
    t64.data[0] == 0.1,
    msg="f64 storage changed 0.1 to \{t64.data[0]}",
  )
  // 存贮位宽不改变 data 的元素类型：两者都是 Array[Double]，每个元素 8 字节。
  assert_true(t32.data.length() == 1 && t64.data.length() == 1)
}

///|
test "f32 matmul accumulates in f64 and rounds once at write-out" {
  let tiny = 1.0 / 16777216.0 // 2^-24, exact in f32 and f64
  let a = @tensor.Tensor::from_data(
    [1.0, tiny, tiny, 1.0, tiny, tiny, 1.0, tiny, tiny, 1.0, tiny, tiny],
    [4, 3],
    dtype=@core.DType::F32,
  )
  let b = @tensor.Tensor::from_data(
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    [3, 4],
    dtype=@core.DType::F32,
  )
  let c = matmul(a, b)
  assert_eq(c.shape, [4, 4])
  assert_true(c.dtype == @core.DType::F32)
  // f64 累加：1 + 2^-24 + 2^-24 = 1 + 2^-23，恰好是 1.0 之后的下一个 f32。
  let one_ulp_up = @core.DType::F32.cast_value(1.0 + 2.0 * tiny)
  assert_true(
    one_ulp_up != 1.0,
    msg="probe does not move the f32 answer off 1.0",
  )
  for i in 0..<4 {
    for j in 0..<4 {
      let v = c.data[i * 4 + j]
      assert_true(
        v == one_ulp_up,
        msg="c[\{i},\{j}] = \{v}, expected \{one_ulp_up} (one f32 ulp above 1.0)",
      )
    }
  }
  // 若内核在 f32 上逐步舍入，1 + 2^-24 按半到偶回到 1.0，再加一次仍是 1.0。
  // 这一支钉住的是「不是因为量太小才没用」：差值真实存在，结果没有丢它。
  let f32_stepwise = @core.DType::F32.cast_value(
    @core.DType::F32.cast_value(1.0 + tiny) + tiny,
  )
  assert_true(
    f32_stepwise == 1.0,
    msg="stepwise f32 addition unexpectedly gave \{f32_stepwise}",
  )
  assert_true(
    c.data[0] != f32_stepwise,
    msg="f32 matmul matches stepwise f32 rounding; the kernel is not in f64",
  )
}

///|
test "f32 matmul equals the f64 result rounded elementwise" {
  let a_vals : Array[Double] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
  let b_vals : Array[Double] = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
  let a32 = @tensor.Tensor::from_data(a_vals, [2, 3], dtype=@core.DType::F32)
  let b32 = @tensor.Tensor::from_data(b_vals, [3, 2], dtype=@core.DType::F32)
  let c32 = matmul(a32, b32)
  // f64 那份用**同样的 f32 舍入后的输入值**，让比较只关于累加与写回。
  let a64 = @tensor.Tensor::from_data(
    a32.data.copy(),
    [2, 3],
    dtype=@core.DType::F64,
  )
  let b64 = @tensor.Tensor::from_data(
    b32.data.copy(),
    [3, 2],
    dtype=@core.DType::F64,
  )
  let c64 = matmul(a64, b64)
  assert_true(c64.dtype == @core.DType::F64)
  for i in 0..<4 {
    let expected = @core.DType::F32.cast_value(c64.data[i])
    assert_true(
      c32.data[i] == expected,
      msg="c32[\{i}] = \{c32.data[i]}, expected \{expected} (cast of the f64 answer)",
    )
  }
  // 反向也走同一条 f64 缓冲：梯度累加器是 Array[Double]，不按父 dtype 舍入。
  let x = @tensor.Tensor::from_data(
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    [2, 3],
    dtype=@core.DType::F32,
    requires_grad=true,
  )
  let w = @tensor.Tensor::from_data(
    [0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
    [3, 2],
    dtype=@core.DType::F32,
    requires_grad=true,
  )
  let y = matmul(x, w)
  let ones = @tensor.Tensor::from_data(
    [1.0, 1.0, 1.0, 1.0],
    [2, 2],
    dtype=@core.DType::F64,
  )
  y.backward_with(ones)
  let gx = x.grad.unwrap()
  // dX = ones @ Wᵀ：每一行第 p 列是 W 第 p 行的和（w[2p] + w[2p+1]），按 W 里存的
  // f32 舍入值在 f64 里相加。
  for i in 0..<2 {
    for p in 0..<3 {
      let expected = w.data[p * 2] + w.data[p * 2 + 1]
      assert_true(
        gx[i * 3 + p] == expected,
        msg="grad[\{i * 3 + p}] = \{gx[i * 3 + p]}, expected \{expected}",
      )
    }
  }
}

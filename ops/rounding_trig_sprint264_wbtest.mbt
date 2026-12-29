///|
/// S264: `floor` / `ceil` / `round` / `sin` / `cos` / `erf` —— G11 里不需要轴、批次或归约的那六个。
///
/// 三条判据点名写在这里，免得下一个人只看到「加了六个函数」：
/// ① 舍入是**半到偶**（银行家舍入），不是半远离零 —— 后者在量化与分桶键上会把
///    总和系统性抬高半格；
/// ② 三个舍入算子的梯度是 **0**，不是「拒绝反传」：分段常数的导数几乎处处为 0；
/// ③ `erf` 用的是包内实现（A&S 7.1.26，绝对误差 1.5e-7），阈值写进 docs/limits.md。
fn close(a : Double, b : Double, tol : Double) -> Bool {
  let d = a - b
  (if d < 0.0 { -d } else { d }) <= tol
}

///|
test "floor and ceil keep the half-open convention" {
  let t = @tensor.Tensor::from_data(
    [-0.5, 0.5, 2.7, -2.7],
    [4],
    dtype=@core.F64,
  )
  assert_eq(floor(t).data, [-1.0, 0.0, 2.0, -3.0])
  assert_eq(ceil(t).data, [0.0, 1.0, 3.0, -2.0])
  // 整数上不动：`floor(2) == 2`，不是「最接近的偶数」。
  let ints = @tensor.Tensor::from_data([2.0, -2.0], [2])
  assert_eq(floor(ints).data, [2.0, -2.0])
  assert_eq(ceil(ints).data, [2.0, -2.0])
  // NaN 与 ±inf 原样穿出：这两个算子只挪小数部分，不做值域裁剪。
  let edge = @tensor.Tensor::from_data([0.0 / 0.0, 1.0 / 0.0, -1.0 / 0.0], [3])
  let fl = floor(edge).data
  assert_true(fl[0] != fl[0])
  assert_eq(fl[1], 1.0 / 0.0)
  assert_eq(fl[2], -1.0 / 0.0)
  // 形状与 dtype 跟着输入走。
  let mat = @tensor.Tensor::from_data([1.2, 2.8, -1.2, -2.8], [2, 2])
  assert_eq(floor(mat).shape, [2, 2])
  assert_true(floor(mat).dtype == @core.F32)
}

///|
test "round is half-to-even, and that differs from @math.round" {
  let t = @tensor.Tensor::from_data(
    [0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 0.4, 0.6, -0.6],
    [10],
    dtype=@core.F64,
  )
  // 0.5->0 / 1.5->2 / 2.5->2 / 3.5->4 / -0.5->0 / -1.5->-2 / -2.5->-2
  assert_eq(round(t).data, [0.0, 2.0, 2.0, 4.0, 0.0, -2.0, -2.0, 0.0, 1.0, -1.0])
  // 证据而不是断言：平台的 `@math.round` 是半远离零，2.5 给 3；两者在 x.5 上分道，
  // 这样「照抄一个 round」的写法会立刻被上面那行抓住。
  assert_eq(@math.round(2.5), 3.0)
  assert_eq(
    round(@tensor.Tensor::from_data([2.5], [1], dtype=@core.F64)).data,
    [2.0],
  )
  // NaN 穿出，inf 穿出。
  let nan = round(@tensor.Tensor::from_data([0.0 / 0.0], [1])).data
  assert_true(nan[0] != nan[0])
  assert_eq(round(@tensor.Tensor::from_data([1.0 / 0.0], [1])).data, [1.0 / 0.0])
}

///|
test "the rounding operators carry a zero gradient, not a refusal" {
  // 分段常数：前向可微（几乎处处），导数 0。要拒绝反传的话，量化/分桶这类
  // 常见用法就只能整段挪进 `no_grad`，代价没有任何收益抵得上。
  for f in [floor, ceil, round] {
    let x = @tensor.Tensor::from_data(
      [0.3, 1.7, -2.4],
      [3],
      dtype=@core.F64,
      requires_grad=true,
    )
    let y = f(x)
    y.backward_with(@tensor.ones([3]))
    match x.grad {
      Some(g) => assert_eq(g, [0.0, 0.0, 0.0])
      None => assert_true(false)
    }
  }
}

///|
test "sin and cos take radians and their gradients are each other's negation" {
  let pi = @math.PI
  let t = @tensor.Tensor::from_data([0.0, pi / 2.0, pi], [3], dtype=@core.F64)
  let s = sin(t).data
  assert_true(close(s[0], 0.0, 1.0e-12))
  assert_true(close(s[1], 1.0, 1.0e-12))
  assert_true(close(s[2], 0.0, 1.0e-12))
  let c = cos(t).data
  assert_true(close(c[0], 1.0, 1.0e-12))
  assert_true(close(c[1], 0.0, 1.0e-12))
  assert_true(close(c[2], -1.0, 1.0e-12))
  // 梯度：sin' = cos、cos' = -sin，在 0 与 π/2 上取值互不相同，写反会红。
  let xs = @tensor.Tensor::from_data(
    [0.0],
    [1],
    dtype=@core.F64,
    requires_grad=true,
  )
  sin(xs).backward_with(@tensor.ones([1]))
  match xs.grad {
    Some(g) => assert_true(close(g[0], 1.0, 1.0e-12))
    None => assert_true(false)
  }
  let xc = @tensor.Tensor::from_data(
    [pi / 2.0],
    [1],
    dtype=@core.F64,
    requires_grad=true,
  )
  cos(xc).backward_with(@tensor.ones([1]))
  match xc.grad {
    Some(g) => assert_true(close(g[0], -1.0, 1.0e-12))
    None => assert_true(false)
  }
  // NaN 穿出两个算子。
  let nan = sin(@tensor.Tensor::from_data([0.0 / 0.0], [1])).data
  assert_true(nan[0] != nan[0])
}

///|
test "erf matches its reference table and saturates at the infinities" {
  let t = @tensor.Tensor::from_data(
    [0.0, 0.5, 1.0, -1.0, 2.0, 3.0],
    [6],
    dtype=@core.F64,
  )
  let e = erf(t).data
  assert_eq(e[0], 0.0)
  // 参考值（Boost / SciPy 的 double 结果），阈值是 A&S 7.1.26 的 1.5e-7。
  assert_true(close(e[1], 0.5204998778130465, 1.5e-7))
  assert_true(close(e[2], 0.8427007929497149, 1.5e-7))
  assert_true(close(e[3], -0.8427007929497149, 1.5e-7))
  assert_true(close(e[4], 0.9953222650189527, 1.5e-7))
  assert_true(close(e[5], 0.9999779095030014, 1.5e-7))
  // 奇函数：逐点符号对称。
  assert_true(close(e[2], -e[3], 1.0e-15))
  // 饱和：±inf 直接给 ±1，不经过多项式（那里会出 1 - 0 * 0 的形状问题）。
  let edge = erf(
      @tensor.Tensor::from_data([1.0 / 0.0, -1.0 / 0.0, 0.0 / 0.0], [3]),
    ).data
  assert_eq(edge[0], 1.0)
  assert_eq(edge[1], -1.0)
  assert_true(edge[2] != edge[2])
}

///|
test "erf gradient is 2/sqrt(pi) e^-x^2" {
  let x = @tensor.Tensor::from_data(
    [0.0, 1.0],
    [2],
    dtype=@core.F64,
    requires_grad=true,
  )
  erf(x).backward_with(@tensor.ones([2]))
  match x.grad {
    Some(g) => {
      // 阈值放在 3e-7 而不是 1e-12：梯度过 `exp_kernel`，而它是按目标分派的 ——
      // native 走 `libm exp`（~1e-16），wasm/js 走 `approx_exp`（相对误差 1.2e-7）。
      // 默认测试目标是 wasm-gc，实测 g[1] = 0.41510752503222226，与 double 参考差 2.8e-8。
      // 判据仍然有效：写错符号、丢掉 `-x*x`、或漏掉 `2/sqrt(pi)` 都是 1e-1 量级。
      assert_true(close(g[0], 1.1283791670955126, 3.0e-7))
      // 2/sqrt(pi) * e^-1 = 0.41510749742059473
      assert_true(close(g[1], 0.4151074974205947, 3.0e-7))
    }
    None => assert_true(false)
  }
}

///|
test "the six operators refuse bool and keep an empty input empty" {
  // bool 是掩码不是数：六个入口各报自己的名字，而不是一句含糊的「算术失败」。
  for
    pair in [
      ("floor", floor),
      ("ceil", ceil),
      ("round", round),
      ("sin", sin),
      ("cos", cos),
      ("erf", erf),
    ] {
    let (name, f) = pair
    let mask = @tensor.Tensor::from_data([1.0, 0.0], [2], dtype=@core.BOOL)
    let msg = try {
      ignore(f(mask))
      ""
    } catch {
      @core.InvalidArgument(m) => m
      _ => "unexpected"
    }
    assert_true(msg.has_prefix("\{name} on a bool tensor is not defined"))
  }
  // 空进空出：形状与 dtype 保留，梯度也是零长度。
  let empty = @tensor.Tensor::from_data([], [0])
  assert_eq(erf(empty).shape, [0])
  assert_eq(erf(empty).numel(), 0)
}

///|
/// S259: 掩码语义的三处口径 —— `sub_scalar`、`causal_forbid_mask`、BOOL 算术拒绝。
///
/// 三条来自同一份下游复核清单（`torch.mbt-缺口清单-0.1.410.md` 的 N-G1 / N-G2 / N-G4），
/// 而 N-G2 与 N-G4 是同一个坑的两端：`causal_mask` 的 `1` 是「可见」，`masked_fill`
/// 填的却是「`mask != 0`」，于是把两者直接组合等于把可见位置填成 `-1e9`；想用
/// `1 - mask` 取反又撞上 BOOL 算术被静默钳在 0/1，返回一张全 1 的掩码。
test "sub_scalar subtracts a constant and leaves the tensor's gradient at one" {
  let x = @tensor.Tensor::from_data([3.0, 1.0, -2.0], [3], requires_grad=true)
  let y = sub_scalar(x, 0.5)
  assert_eq(y.data, [2.5, 0.5, -2.5])
  assert_eq(y.shape, [3])
  // d(x - v)/dx = 1：标量是常量，只有张量这一侧动。写成 -1 就等于把加法当减法。
  // `backward()` 只接标量输出；`[3]` 的输出要显式给种子，否则报「会被当成 ones」。
  y.backward_with(@tensor.ones([3]))
  match x.grad {
    Some(g) => assert_eq(g, [1.0, 1.0, 1.0])
    None => assert_true(false)
  }
  // 与 `add_scalar(x, -v)` 逐位相同，说明它是一等算子而不是「取反的加法」凑出来的。
  let via_add = add_scalar(x, -0.5)
  for i in 0..<3 {
    assert_eq(y.data[i], via_add.data[i])
  }
}

///|
test "causal_forbid_mask is the polarity complement of causal_mask" {
  let t = 3
  let s = 3
  let keep = causal_mask(t, s)
  let forbid = causal_forbid_mask(t, s)
  assert_true(keep.dtype == @core.BOOL)
  assert_true(forbid.dtype == @core.BOOL)
  // 逐格互补：任何一方为 1 的地方另一方必为 0。这是判据，而不是「两条各写一遍上三角」。
  for i in 0..<(t * s) {
    assert_eq(keep.data[i] + forbid.data[i], 1.0)
  }
  // 具体图案：可见是下三角（含对角线），屏蔽是上三角。
  assert_eq(keep.data, [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
  assert_eq(forbid.data, [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
  // `offset` 平移整条对角线，两侧必须同向平移：`offset = s - t` 是「整段 key 都在左侧」，
  // 那时没有任何位置被屏蔽。
  let full = causal_forbid_mask(t, s, offset=s - 1)
  for i in 0..<(t * s) {
    assert_eq(full.data[i], 0.0)
  }
  let neg_keep = causal_mask(t, s, offset=s - 1)
  for i in 0..<(t * s) {
    assert_eq(neg_keep.data[i], 1.0)
  }
}

///|
test "the downstream composition fills the forbidden positions, not the visible ones" {
  // 这就是清单 N-G2 里那条实跑样本的形态：`[2,2,3,3]` 的分数，掩码是 `[3,3]`。
  // 用 forbid 版填 `-1e9`，结果必须是「上三角被填、下三角保持原值」。
  let scores = @tensor.ones([2, 2, 3, 3])
  let filled = masked_fill(scores, causal_forbid_mask(3, 3), value=-1.0e9)
  // 第 0 组（batch 0、head 0）的第 0 行：只有第 0 列可见。
  assert_eq(filled.data[0], 1.0)
  assert_eq(filled.data[1], -1.0e9)
  assert_eq(filled.data[2], -1.0e9)
  // 第 2 行三个都可见。
  assert_eq(filled.data[6], 1.0)
  assert_eq(filled.data[7], 1.0)
  assert_eq(filled.data[8], 1.0)
  // 第二组要同样被填：`masked_fill` 按广播把那 9 个格子铺到每个 `[3,3]` 上。
  assert_eq(filled.data[9], 1.0)
  assert_eq(filled.data[10], -1.0e9)
  // 用 keep 版填就是反的——这条断言记录的是「为什么需要第二个函数」。
  let wrong = masked_fill(scores, causal_mask(3, 3), value=-1.0e9)
  assert_eq(wrong.data[0], -1.0e9)
  assert_eq(wrong.data[1], 1.0)
}

///|
test "bool arithmetic is refused at every entry point, naming the call" {
  let m = causal_mask(2, 2)
  let cases : Array[(String, () -> Unit raise @core.TorchError)] = [
    ("add", () => ignore(add(m, m))),
    ("sub", () => ignore(sub(m, m))),
    ("mul", () => ignore(mul(m, m))),
    ("div", () => ignore(div(m, m))),
    ("neg", () => ignore(neg(m))),
    ("add_scalar", () => ignore(add_scalar(m, 1.0))),
    ("sub_scalar", () => ignore(sub_scalar(m, 1.0))),
    ("mul_scalar", () => ignore(mul_scalar(m, -1.0))),
    ("div_scalar", () => ignore(div_scalar(m, 2.0))),
  ]
  let seen : Array[String] = []
  for pair in cases {
    let (name, run) = pair
    let msg = try {
      run()
      "no error"
    } catch {
      @core.InvalidArgument(e) => e
      _ => "wrong error kind"
    }
    // 一条消息要点名是哪一次调用 —— 只说「bool 不能算」会让人在五个入口里猜。
    assert_true(
      msg.has_prefix("\{name} on a bool tensor is not defined: bool is a mask"),
    )
    seen.push(name)
  }
  assert_eq(seen.length(), 9)
  // 数学一元核（`exp` / `log` / `abs` / `sqrt` / `pow_scalar`）走的是同一个
  // `unary_op`，它们共用泛化名 `arithmetic`：这五个入口的差别在数学，不在「是不是数」。
  for
    run in [
      () => ignore(exp(m)),
      () => ignore(log(m)),
      () => ignore(abs(m)),
      () => ignore(sqrt(m)),
      () => ignore(pow_scalar(m, 2.0)),
    ] {
    let msg = try {
      run()
      "no error"
    } catch {
      @core.InvalidArgument(e) => e
      _ => "wrong error kind"
    }
    assert_eq(
      msg, "arithmetic on a bool tensor is not defined: bool is a mask, not a number; convert it with to_dtype(f32) first",
    )
  }
  // 取反的「自然写法」也一并被拒：这就是 N-G4 里那张全 1 掩码的来源。
  let naive = try {
    ignore(add_scalar(mul_scalar(m, -1.0), 1.0))
    "no error"
  } catch {
    @core.InvalidArgument(e) => e
    _ => "wrong error kind"
  }
  assert_eq(
    naive, "mul_scalar on a bool tensor is not defined: bool is a mask, not a number; convert it with to_dtype(f32) first",
  )
  // `to_dtype(f32)` 之后同一件事能做，且给出真正的互补掩码。
  let as_f32 = m.to_dtype(@core.F32)
  let complement = add_scalar(mul_scalar(as_f32, -1.0), 1.0)
  assert_eq(complement.data, [0.0, 1.0, 0.0, 0.0])
  assert_true(complement.dtype == @core.F32)
}

///|
test "causal_forbid_mask gives an empty mask for a zero length, refuses a negative one" {
  let empty = causal_forbid_mask(0, 3)
  assert_eq(empty.shape, [0, 3])
  assert_eq(empty.data.length(), 0)
  let no_keys = causal_forbid_mask(3, 0)
  assert_eq(no_keys.shape, [3, 0])
  assert_eq(no_keys.data.length(), 0)
  assert_true(empty.dtype == @core.BOOL)
  let msg = try {
    ignore(causal_forbid_mask(3, -1))
    ""
  } catch {
    @core.InvalidArgument(e) => e
    _ => "unexpected"
  }
  assert_eq(msg, "causal_forbid_mask needs non-negative lengths, got 3 and -1")
}

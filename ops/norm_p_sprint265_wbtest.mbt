///|
/// S265: `ops.norm` —— G11 欠的最后一块「没有归约入口」的缺口。
///
/// 五条判据点名写在这里，免得下一个人只看到「加了一个 norm」：
/// ① `p = 2` 走 `sqrt(Σx²)`，`norm([3,4])` 必须**恰好**是 `5.0` —— 它常被当作
///    比较键，`4.999999999999999` 会让相等判断失手；
/// ② 全零行的梯度是 **0**，不是 `0/0 = NaN`：那一行的前向是 0，下游 `clip_grad_norm`
///    会在这一步把 NaN 抹到每个参数上；
/// ③ `p = inf` 的平局**对半分**，与 `maximum` / `minimum` 同一条规矩；
/// ④ 含 NaN 的行前向 NaN、梯度 0（不是把 NaN 咽下去给出一个有限值）；
/// ⑤ `p < 1`（含 `p = 0` 与 `-inf`）拒绝 —— 那不是范数，且零元素处梯度无界。
///
/// 测试目标默认是 wasm-gc（`moon.mod` 的 `preferred_target = "wasm"`），
/// 所以 `pow` 走 `fast_pow`；容差按 `1.0e-12` 而非逐位相等给，只有 `sqrt` 那条是
/// 逐位相等。
test "norm p = 2 is exact on a Pythagorean row and never returns 0/0" {
  let t = @tensor.Tensor::from_data(
    [3.0, 4.0, 0.0, 0.0],
    [2, 2],
    dtype=@core.F64,
    requires_grad=true,
  )
  // 默认 `dim = -1`、`p = 2`、`keepdim = false`。
  let n = norm(t)
  assert_eq(n.shape, [2])
  // 逐位相等，不是「近似 5」：`sqrt(25)` 就是 5，这条一旦变成 4.999999999999999，
  // 说明实现绕过了 `sqrt` 走了 `pow(s, 0.5)`。
  assert_eq(n.data, [5.0, 0.0])
  n.backward_with(@tensor.ones([2]))
  match t.grad {
    Some(g) => {
      assert_true(close(g[0], 0.6, 1.0e-12))
      assert_true(close(g[1], 0.8, 1.0e-12))
      // 全零行：`x / ||x||` 是 `0/0`，这里必须是 0。写成 `g[2] == 0.0` 而不用 close，
      // 因为 NaN 的 close 是 false —— 这一行就是为了让 NaN 立刻变红。
      assert_eq(g[2], 0.0)
      assert_eq(g[3], 0.0)
    }
    None => assert_true(false)
  }
}

///|
test "norm p = 1 is a sum of magnitudes with sign gradients" {
  let t = @tensor.Tensor::from_data(
    [-3.0, 4.0, 0.0, 2.0],
    [2, 2],
    dtype=@core.F64,
    requires_grad=true,
  )
  let n = norm(t, p=1.0)
  assert_eq(n.data, [7.0, 2.0])
  n.backward_with(@tensor.ones([2]))
  match t.grad {
    Some(g) => {
      assert_eq(g[0], -1.0)
      assert_eq(g[1], 1.0)
      // 零元素处取次梯度 0。`ops.abs` 在同一点给 +1，两者只在这里分道 ——
      // 下一行就是证据：同一个 0，`abs` 的梯度是 1。
      assert_eq(g[2], 0.0)
      assert_eq(g[3], 1.0)
    }
    None => assert_true(false)
  }
  let z = @tensor.Tensor::from_data(
    [0.0],
    [1],
    dtype=@core.F64,
    requires_grad=true,
  )
  abs(z).backward_with(@tensor.ones([1]))
  match z.grad {
    Some(g) => assert_eq(g[0], 1.0)
    None => assert_true(false)
  }
}

///|
test "norm p = inf takes the largest magnitude and splits a tie" {
  let tied = @tensor.Tensor::from_data(
    [3.0, -3.0, 1.0],
    [1, 3],
    dtype=@core.F64,
    requires_grad=true,
  )
  let n = norm(tied, p=1.0 / 0.0)
  assert_eq(n.data, [3.0])
  n.backward_with(@tensor.ones([1]))
  match tied.grad {
    Some(g) => {
      // 平局：两个最大值各拿 `g / 2`，方向按各自符号。给第一个全拿的话，
      // `[3, -3]` 与 `[-3, 3]` 会得到不同的梯度，答案取决于存储顺序。
      assert_true(close(g[0], 0.5, 1.0e-12))
      assert_true(close(g[1], -0.5, 1.0e-12))
      assert_eq(g[2], 0.0)
    }
    None => assert_true(false)
  }
  // 无平局：只有一个元素拿梯度，负号的符号要落进梯度里。
  let single = @tensor.Tensor::from_data(
    [2.0, -5.0, 1.0],
    [1, 3],
    dtype=@core.F64,
    requires_grad=true,
  )
  assert_eq(norm(single, p=1.0 / 0.0).data, [5.0])
  norm(single, p=1.0 / 0.0).backward_with(@tensor.ones([1]))
  match single.grad {
    Some(g) => {
      assert_eq(g[0], 0.0)
      assert_eq(g[1], -1.0)
      assert_eq(g[2], 0.0)
    }
    None => assert_true(false)
  }
}

///|
test "norm with a finite p > 2 follows the p-norm gradient" {
  let t = @tensor.Tensor::from_data(
    [2.0, 2.0],
    [1, 2],
    dtype=@core.F64,
    requires_grad=true,
  )
  let n = norm(t, p=3.0)
  // 16^(1/3) = 2.5198420997897464
  assert_true(close(n.data[0], 2.5198420997897464, 1.0e-12))
  n.backward_with(@tensor.ones([1]))
  match t.grad {
    Some(g) => {
      // d/dx (2x³)^(1/3) = x² / (2x³)^(2/3) = 2^(-2/3) = 0.6299605249474366
      assert_true(close(g[0], 0.6299605249474366, 1.0e-12))
      assert_true(close(g[1], 0.6299605249474366, 1.0e-12))
    }
    None => assert_true(false)
  }
}

///|
test "norm reduces exactly one axis and keepdim keeps the slot" {
  let t = @tensor.Tensor::from_data(
    [1.0, 2.0, 2.0, 3.0, 0.0, 4.0],
    [2, 3],
    dtype=@core.F64,
  )
  // 行 [1,2,2] = 3、行 [3,0,4] = 5。
  assert_eq(norm(t).data, [3.0, 5.0])
  // 负轴与正轴是同一个轴，不是「倒数第 1 个」的第二套语义。
  assert_eq(norm(t, dim=-1).data, norm(t, dim=1).data)
  assert_eq(norm(t, dim=1, keepdim=true).shape, [2, 1])
  // 形状对不代表值对：`keepdim` 分支的坐标映射与不保槽那条是两段代码
  // （`od == d` 时坐标取 0），只断言形状会让「映射写错但形状仍对」活下来。
  assert_eq(norm(t, dim=1, keepdim=true).data, [3.0, 5.0])
  assert_eq(norm(t, dim=0).shape, [3])
  // 列：|1,3| = sqrt(10)、|2,0| = 2、|2,4| = sqrt(20)。
  let cols = norm(t, dim=0).data
  assert_true(close(cols[1], 2.0, 1.0e-12))
  assert_true(close(cols[0], 3.1622776601683795, 1.0e-12))
  assert_true(close(cols[2], 4.47213595499958, 1.0e-12))
}

///|
test "norm refuses p < 1, p = NaN and an empty axis under p = inf" {
  let t = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.F64)
  for bad in [0.5, 0.0, -1.0, -1.0 / 0.0] {
    let msg = try {
      ignore(norm(t, p=bad))
      ""
    } catch {
      @core.InvalidArgument(m) => m
      _ => "unexpected"
    }
    assert_true(
      msg.has_prefix("norm p must be at least 1"),
      msg="p=\{bad} 的拒绝理由应当是「p 至少为 1」，实际：\{msg}",
    )
  }
  let nan_msg = try {
    ignore(norm(t, p=0.0 / 0.0))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_true(nan_msg.has_prefix("norm p must not be NaN"))
  // 空轴的不对称跟 `sum` 与 `max` 走：有限 p 对空集求和是 0，`p = inf` 求空集的最大值
  // 是无定义的，拒绝而不是回答 0。
  let empty = @tensor.Tensor::from_data([], [0, 3])
  assert_eq(norm(empty, dim=0).data, [0.0, 0.0, 0.0])
  let inf_msg = try {
    ignore(norm(empty, dim=0, p=1.0 / 0.0))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_true(
    inf_msg.has_prefix("norm with p = inf over an empty dimension is undefined"),
  )
  // 秩 0：没有轴可归约，走的是 `resolve_dim` 的同一条消息，不是 IndexError。
  let scalar = @tensor.Tensor::from_data([2.0], [])
  let rank_msg = try {
    ignore(norm(scalar))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_true(rank_msg.has_prefix("dimension -1 out of range for rank 0"))
  // bool 是掩码不是数。
  let mask = @tensor.Tensor::from_data([1.0, 0.0], [2], dtype=@core.BOOL)
  let bool_msg = try {
    ignore(norm(mask))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_true(bool_msg.has_prefix("norm on a bool tensor is not defined"))
}

///|
test "a NaN row poisons its own norm and nothing else" {
  let t = @tensor.Tensor::from_data(
    [0.0 / 0.0, 1.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.F64,
    requires_grad=true,
  )
  let n = norm(t)
  assert_true(n.data[0] != n.data[0])
  // 另一行不受牵连：NaN 是按行归约的，不是一个张量级开关。
  assert_eq(n.data[1], 5.0)
  n.backward_with(@tensor.ones([2]))
  match t.grad {
    Some(g) => {
      // NaN 行不给方向：前向已经是 NaN，一个有限的梯度会把它变成下一步可训练的数。
      assert_eq(g[0], 0.0)
      assert_eq(g[1], 0.0)
      assert_true(close(g[2], 0.6, 1.0e-12))
      assert_true(close(g[3], 0.8, 1.0e-12))
    }
    None => assert_true(false)
  }
  // `p = inf` 单独钉一次：`NaN > v` 两侧都是 false，不做显式判定会把 NaN 咽下去，
  // 回答一个有限的最大值。
  let inf_nan = norm(
    @tensor.Tensor::from_data([0.0 / 0.0, 1.0], [1, 2]),
    p=1.0 / 0.0,
  )
  assert_true(inf_nan.data[0] != inf_nan.data[0])
}

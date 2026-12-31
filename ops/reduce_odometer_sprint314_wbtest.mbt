///|
/// S314 / 0.1.468：`sum_dim` 与 `norm` 的「每个元素调一次 `coords_of` 重算输出下标」
/// 改成输出下标里程表（`delta[k]` 为输入轴 `k` 前进一格时行槽 `o` 的增量，在
/// `flat` 前进时进位维护 `o`）。这里保留改动前用 `coords_of` 的映射当参照：
/// 前向 `data` 与带权上游的叶子梯度逐位相同（`NaN` 按同位置两边都是 `NaN` 算相同），
/// 并用手写三/四重循环钉住行主序的行归属。

///|
fn s314_same_bits(a : Double, b : Double) -> Bool {
  if a != a && b != b {
    true
  } else {
    a == b
  }
}

///|
/// 改动前 `sum_dim` / `norm` 里逐元素使用的输出下标映射：`coords_of(flat, shape, strides)`
/// 后按 `keepdim` 与否把非归约轴的坐标乘 `out_strides` 求和。
fn s314_old_out_map(
  t : @tensor.Tensor,
  d : Int32,
  keepdim : Bool,
) -> Array[Int32] {
  let out_shape = reduced_shape(t.shape, d, keepdim)
  let out_strides = @core.contiguous_strides(out_shape)
  let n = t.numel()
  let map = Array::make(n, 0)
  let mut flat = 0
  while flat < n {
    let coords = coords_of(flat, t.shape, t.strides)
    let mut o = 0
    if keepdim {
      let mut od = 0
      while od < out_shape.length() {
        let c = if od == d { 0 } else { coords[od] }
        o = o + c * out_strides[od]
        od = od + 1
      }
    } else {
      let mut od = 0
      let mut di = 0
      while di < t.shape.length() {
        if di != d {
          o = o + coords[di] * out_strides[od]
          od = od + 1
        }
        di = di + 1
      }
    }
    map[flat] = o
    flat = flat + 1
  }
  map
}

///|
/// 改动前 `norm` 的前向 + 以 `gw` 为上游梯度的叶子梯度（`coords_of` 映射版本）。
/// 只用于比对：入口守卫由新实现负责，这里假定 `p` / `dim` 已合法。
fn s314_old_norm_ref(
  t : @tensor.Tensor,
  d : Int32,
  p : Double,
  keepdim : Bool,
  gw : Array[Double],
) -> (Array[Double], Array[Double]) raise @core.TorchError {
  let out_shape = reduced_shape(t.shape, d, keepdim)
  let n = t.numel()
  let m = numel_of(out_shape)
  let data = Array::make(m, 0.0)
  let out_map = s314_old_out_map(t, d, keepdim)
  let nan_row = Array::make(m, false)
  let share = Array::make(n, 0.0)
  let is_inf = p == 1.0 / 0.0
  let mut flat = 0
  while flat < n {
    let o = out_map[flat]
    let x = t.data[flat]
    let ax = x.abs()
    if ax != ax {
      nan_row[o] = true
    }
    if is_inf {
      if ax > data[o] {
        data[o] = ax
      }
    } else if p == 1.0 {
      data[o] = data[o] + ax
    } else if p == 2.0 {
      data[o] = data[o] + x * x
    } else {
      data[o] = data[o] + pow_kernel(ax, p)
    }
    flat = flat + 1
  }
  for o in 0..<m {
    if p == 2.0 && !is_inf {
      data[o] = data[o].sqrt()
    } else if !is_inf && p != 1.0 {
      data[o] = pow_kernel(data[o], 1.0 / p)
    }
    if nan_row[o] {
      data[o] = 0.0 / 0.0
    }
  }
  if is_inf {
    let ties = Array::make(m, 0)
    let mut f2 = 0
    while f2 < n {
      let o = out_map[f2]
      if data[o].abs() == t.data[f2].abs() && !nan_row[o] {
        ties[o] = ties[o] + 1
      }
      f2 = f2 + 1
    }
    let mut f3 = 0
    while f3 < n {
      let o = out_map[f3]
      if ties[o] > 0 && data[o].abs() == t.data[f3].abs() {
        share[f3] = 1.0 / ties[o].to_double()
      }
      f3 = f3 + 1
    }
  }
  let gt = Array::make(n, 0.0)
  let mut f = 0
  while f < n {
    let o = out_map[f]
    let x = t.data[f]
    let go = gw[o]
    let ax = x.abs()
    if nan_row[o] {
      // NaN row: gradient stays 0, same as the live implementation.
    } else if is_inf {
      gt[f] = go * sign_of(x) * share[f]
    } else {
      let s = data[o]
      if s == 0.0 {
        // all-zero row: gradient 0
      } else if p == 1.0 {
        gt[f] = go * sign_of(x)
      } else if p == 2.0 {
        gt[f] = go * x / s
      } else {
        gt[f] = go *
          sign_of(x) *
          pow_kernel(ax, p - 1.0) /
          pow_kernel(s, p - 1.0)
      }
    }
    f = f + 1
  }
  (data, gt)
}

///|
/// 测试数据：`variant` 0 一般值；1 含一个 `NaN`；2 每 4 个位置一个 0（造全零行）；
/// 3 绝对值只有 2.0 与 0.5（`p = inf` 有并列）。
fn s314_values(n : Int32, variant : Int32) -> Array[Double] {
  if variant == 3 {
    Array::makei(n, i => {
      if i % 3 == 0 {
        2.0
      } else if i % 3 == 1 {
        -2.0
      } else {
        0.5
      }
    })
  } else {
    Array::makei(n, i => {
      let v = ((i * 7 % 11).to_double() - 5.0) * 0.25
      if variant == 1 && i == n / 2 {
        0.0 / 0.0
      } else if variant == 2 && i % 4 == 0 {
        0.0
      } else {
        v
      }
    })
  }
}

///|
test "s314 sum_dim odometer matches the coords_of mapping on every axis, rank and keepdim" {
  let shapes : Array[Array[Int32]] = [
    [5],
    [3, 4],
    [2, 3, 4],
    [2, 3, 2, 4],
    [2, 2, 3, 2, 2],
    [1, 3, 1, 4],
    [3, 0, 4],
    [0],
    [2, 0],
  ]
  for shape in shapes {
    let rank = shape.length()
    let n = @core.numel(shape)
    let vals = s314_values(n, 0)
    let t0 = @tensor.Tensor::from_data(vals, shape, dtype=@core.F64)
    let mut d = 0
    while d < rank {
      for keepdim in [false, true] {
        let out_shape = reduced_shape(shape, d, keepdim)
        let out = sum_dim(t0, d, keepdim~)
        assert_eq(out.shape, out_shape)
        let map = s314_old_out_map(t0, d, keepdim)
        let m = numel_of(out_shape)
        let expected_rows = Array::make(m, 0.0)
        for flat in 0..<n {
          let o = map[flat]
          expected_rows[o] = expected_rows[o] + vals[flat]
        }
        for i in 0..<m {
          assert_eq(out.data[i], expected_rows[i])
        }
        if n > 0 {
          // 非均匀上游权重：梯度按 `out_map` 回填，mapping 错了这里会先红。
          let weights = Array::makei(m, i => (i % 5).to_double() * 0.5 - 1.0)
          let w = @tensor.Tensor::from_data(weights, out_shape, dtype=@core.F64)
          let t1 = @tensor.Tensor::from_data(
            vals,
            shape,
            dtype=@core.F64,
            requires_grad=true,
          )
          let out1 = sum_dim(t1, d, keepdim~)
          let total = sum(mul(out1, w))
          total.backward()
          let g = match t1.grad {
            Some(g) => g
            None => abort("sum_dim left no gradient on its input")
          }
          assert_eq(g.length(), n)
          for flat in 0..<n {
            let o = map[flat]
            assert_eq(g[flat], weights[o])
          }
        }
      }
      d = d + 1
    }
  }
}

///|
test "s314 norm odometer matches the coords_of forward and gradient on every p, axis and keepdim" {
  let inf = 1.0 / 0.0
  let shapes : Array[Array[Int32]] = [[3, 4], [2, 3, 4], [1, 5]]
  let ps : Array[Double] = [1.0, 2.0, 3.0, inf]
  for shape in shapes {
    let rank = shape.length()
    let n = @core.numel(shape)
    for variant in 0..<4 {
      let vals = s314_values(n, variant)
      let t0 = @tensor.Tensor::from_data(vals, shape, dtype=@core.F64)
      let mut d = 0
      while d < rank {
        for keepdim in [false, true] {
          let out_shape = reduced_shape(shape, d, keepdim)
          let m = numel_of(out_shape)
          let gw = Array::makei(m, i => 0.75 + 0.5 * (i % 3).to_double())
          let w = @tensor.Tensor::from_data(gw, out_shape, dtype=@core.F64)
          for p in ps {
            let out_ref = norm(t0, dim=d, p~, keepdim~)
            assert_eq(out_ref.shape, out_shape)
            let t1 = @tensor.Tensor::from_data(
              vals,
              shape,
              dtype=@core.F64,
              requires_grad=true,
            )
            let out1 = norm(t1, dim=d, p~, keepdim~)
            assert_eq(out1.shape, out_shape)
            let (ref_data, ref_grad) = s314_old_norm_ref(t0, d, p, keepdim, gw)
            for i in 0..<m {
              assert_true(
                s314_same_bits(out1.data[i], ref_data[i]),
                msg="norm data at \{i}: \{out1.data[i]} vs \{ref_data[i]} (d=\{d}, keepdim=\{keepdim}, p=\{p}, variant=\{variant})",
              )
            }
            let total = sum(mul(out1, w))
            total.backward()
            let g = match t1.grad {
              Some(g) => g
              None => abort("norm left no gradient on its input")
            }
            assert_eq(g.length(), n)
            for i in 0..<n {
              let got = g[i]
              let want = ref_grad[i]
              assert_true(
                s314_same_bits(got, want),
                msg="norm grad at \{i}: \{got} vs \{want} (d=\{d}, keepdim=\{keepdim}, p=\{p}, variant=\{variant})",
              )
            }
          }
        }
        d = d + 1
      }
    }
  }
}

///|
test "s314 sum_dim and norm row slots follow row-major layout on a hand-written loop" {
  // [2, 3, 4]，归约 dim 1：输出 [2, 4]（keepdim=false）或 [2, 1, 4]（true）。
  let shape : Array[Int32] = [2, 3, 4]
  let vals = Array::makei(24, i => ((i * 5 % 13).to_double() - 6.0) * 0.5)
  let t = @tensor.Tensor::from_data(vals, shape, dtype=@core.F64)
  let sum_out = sum_dim(t, 1, keepdim=false)
  let norm_out = norm(t, dim=1, p=2.0, keepdim=false)
  assert_eq(sum_out.shape, [2, 4])
  assert_eq(norm_out.shape, [2, 4])
  for i in 0..<2 {
    for j in 0..<4 {
      let mut s = 0.0
      let mut q = 0.0
      for k in 0..<3 {
        let x = vals[(i * 3 + k) * 4 + j]
        s = s + x
        q = q + x * x
      }
      assert_eq(sum_out.data[i * 4 + j], s)
      assert_eq(norm_out.data[i * 4 + j], q.sqrt())
    }
  }
  // keepdim=true 的形状下同一个槽位编号，值不变。
  let sum_keep = sum_dim(t, 1, keepdim=true)
  let norm_keep = norm(t, dim=1, p=2.0, keepdim=true)
  assert_eq(sum_keep.shape, [2, 1, 4])
  assert_eq(norm_keep.shape, [2, 1, 4])
  for i in 0..<8 {
    assert_eq(sum_keep.data[i], sum_out.data[i])
    assert_eq(norm_keep.data[i], norm_out.data[i])
  }
}

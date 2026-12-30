///|
/// S293: `bmm` routes to the batched `matmul` kernel instead of slicing each
/// batch through `narrow`/`reshape`, calling rank-2 `matmul` and `stack`.
/// The numbers must stay bit for bit what the composed path produced on every
/// kernel branch (`M == 1`, `M <= 64` row pass, `M > 64` transposed tile), the
/// gradients must match, and every refusal keeps its wording.

///|
fn s293_old_bmm(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let batch = a.shape[0]
  let rows = a.shape[1]
  let inner = a.shape[2]
  let cols = b.shape[2]
  let parts : Array[@tensor.Tensor] = []
  for i in 0..<batch {
    let ai = narrow(a, 0, i, 1).reshape([rows, inner])
    let bi = narrow(b, 0, i, 1).reshape([inner, cols])
    parts.push(matmul(ai, bi))
  }
  stack(parts, dim=0)
}

///|
fn s293_compare_shape(
  shape_a : Array[Int32],
  shape_b : Array[Int32],
  dtype : @core.DType,
) -> Unit raise {
  let na = shape_a[0] * shape_a[1] * shape_a[2]
  let nb = shape_b[0] * shape_b[1] * shape_b[2]
  let ad = Array::makei(na, i => ((i * 13 % 29).to_double() - 14.0) * 0.1875)
  let bd = Array::makei(nb, i => ((i * 17 % 31).to_double() - 15.0) * 0.125)
  let a1 = @tensor.Tensor::from_data(ad, shape_a, dtype~)
  let b1 = @tensor.Tensor::from_data(bd, shape_b, dtype~)
  let old = s293_old_bmm(a1, b1)
  let fresh = bmm(a1, b1)
  assert_eq(fresh.shape, old.shape)
  assert_eq(fresh.data.length(), old.data.length())
  for i in 0..<old.numel() {
    assert_eq(fresh.data[i], old.data[i])
  }
}

///|
test "s293 bmm matches composed slicing on all three kernel branches" {
  // M == 1: per-batch matvec
  s293_compare_shape([3, 1, 8], [3, 8, 5], @core.F32)
  // 2 <= M <= 64: per-row matvec
  s293_compare_shape([3, 5, 7], [3, 7, 4], @core.F32)
  // M > 64: transposed tiled kernel with reused scratch
  s293_compare_shape([2, 70, 8], [2, 8, 6], @core.F32)
  s293_compare_shape([3, 65, 70], [3, 70, 5], @core.F32)
}

///|
test "s293 bmm matches composed slicing across dtypes and edge shapes" {
  s293_compare_shape([2, 4, 6], [2, 6, 3], @core.F64)
  s293_compare_shape([2, 3, 4], [2, 4, 5], @core.F16)
  s293_compare_shape([2, 3, 4], [2, 4, 5], @core.BF16)
  // batch one, single inner/col dimension, and M exactly on the row/tile seam
  s293_compare_shape([1, 3, 4], [1, 4, 2], @core.F32)
  s293_compare_shape([2, 3, 1], [2, 1, 4], @core.F32)
  s293_compare_shape([2, 3, 4], [2, 4, 1], @core.F32)
  s293_compare_shape([2, 64, 5], [2, 5, 3], @core.F32)
  s293_compare_shape([2, 65, 5], [2, 5, 3], @core.F32)
}

///|
test "s293 bmm batched backward matches composed gradients" {
  let shape_a = [2, 3, 4]
  let shape_b = [2, 4, 3]
  let ad = Array::makei(24, i => (i * 7 % 11).to_double() * 0.25 - 1.0)
  let bd = Array::makei(24, i => (i * 5 % 13).to_double() * 0.25 - 1.5)
  let a_old = @tensor.Tensor::from_data(ad, shape_a, requires_grad=true)
  let b_old = @tensor.Tensor::from_data(bd, shape_b, requires_grad=true)
  let y_old = s293_old_bmm(a_old, b_old)
  sum(y_old).backward()
  let a_new = @tensor.Tensor::from_data(ad, shape_a, requires_grad=true)
  let b_new = @tensor.Tensor::from_data(bd, shape_b, requires_grad=true)
  let y_new = bmm(a_new, b_new)
  assert_true(y_new.graph_size() > 1)
  sum(y_new).backward()
  match (a_old.grad, b_old.grad, a_new.grad, b_new.grad) {
    (Some(gao), Some(gbo), Some(gan), Some(gbn)) => {
      assert_eq(gan.length(), gao.length())
      assert_eq(gbn.length(), gbo.length())
      for i in 0..<gao.length() {
        assert_eq(gan[i], gao[i])
      }
      for i in 0..<gbo.length() {
        assert_eq(gbn[i], gbo[i])
      }
    }
    _ => fail("gradient missing on bmm path")
  }
  let y_nograd = @core.no_grad(fn() raise @core.TorchError {
    bmm(
      @tensor.Tensor::from_data(ad, shape_a),
      @tensor.Tensor::from_data(bd, shape_b),
    )
  })
  assert_false(y_nograd.requires_grad)
  assert_eq(y_nograd.graph_size(), 1)
}

///|
test "s293 bmm keeps NaN rows and signed zero semantics" {
  let ad = [0.0, 1.0 / 0.0, -0.0, 1.0, 2.0, 0.0 / 0.0, 0.5, -1.0]
  let bd = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
  let old = s293_old_bmm(
    @tensor.Tensor::from_data(ad, [2, 2, 2]),
    @tensor.Tensor::from_data(bd, [2, 2, 2]),
  )
  let fresh = bmm(
    @tensor.Tensor::from_data(ad, [2, 2, 2]),
    @tensor.Tensor::from_data(bd, [2, 2, 2]),
  )
  for i in 0..<old.numel() {
    let a = old.data[i]
    let b = fresh.data[i]
    assert_true(a.is_nan() == b.is_nan())
    if !a.is_nan() {
      assert_true(a == b)
      assert_true(1.0 / a == 1.0 / b)
    }
  }
}

///|
test "s293 bmm refusals and dtype checks keep their wording" {
  let rank2 = try {
    ignore(bmm(@tensor.ones([2, 3]), @tensor.ones([3, 2])))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(
    rank2.contains("bmm expects [B, M, K] and [B, K, N], got [2, 3] and [3, 2]"),
  )
  let batch = try {
    ignore(bmm(@tensor.ones([2, 2, 3]), @tensor.ones([3, 3, 2])))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(batch.contains("ShapeMismatch"))
  let inner = try {
    ignore(bmm(@tensor.ones([2, 2, 3]), @tensor.ones([2, 4, 2])))
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(inner.contains("ShapeMismatch"))
  let empty = try {
    ignore(bmm(@tensor.zeros([0, 2, 3]), @tensor.zeros([0, 3, 4])))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(empty, "InvalidArgument: bmm needs at least one batch entry")
  let dtype_new = try {
    ignore(
      bmm(@tensor.ones([2, 2, 2]), @tensor.ones([2, 2, 2], dtype=@core.F64)),
    )
    ""
  } catch {
    e => e.to_str()
  }
  let dtype_old = try {
    ignore(
      s293_old_bmm(
        @tensor.ones([2, 2, 2]),
        @tensor.ones([2, 2, 2], dtype=@core.F64),
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(dtype_new.contains("DTypeMismatch"))
  assert_eq(dtype_new, dtype_old)
}

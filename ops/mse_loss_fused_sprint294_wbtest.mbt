///|
/// S294: `mse_loss` takes a single-pass no-grad fast path for same-shape float
/// inputs instead of allocating `sub` and `mul` intermediates. Every number must
/// stay bit for bit what the composition produced for all three reductions and
/// across dtypes, the gate must keep the composed validation and messages for
/// broadcast / dtype mismatch / non-float / empty inputs, and calls that build a
/// graph must keep identical gradients.

///|
fn s294_old_mse(
  pred : @tensor.Tensor,
  target : @tensor.Tensor,
  reduction : String,
) -> @tensor.Tensor raise @core.TorchError {
  let diff = sub(pred, target)
  let squared = mul(diff, diff)
  match reduction {
    "none" => squared
    "sum" => sum(squared)
    _ => mean(squared)
  }
}

///|
fn s294_compare(
  shape : Array[Int32],
  dtype : @core.DType,
  reduction : String,
) -> Unit raise {
  let n = @core.numel(shape)
  let pd = Array::makei(n, i => ((i * 13 % 29).to_double() - 14.0) * 0.1875)
  let td = Array::makei(n, i => ((i * 17 % 31).to_double() - 15.0) * 0.125)
  let p1 = @tensor.Tensor::from_data(pd, shape, dtype~)
  let t1 = @tensor.Tensor::from_data(td, shape, dtype~)
  let old = s294_old_mse(p1, t1, reduction)
  let fresh = mse_loss(p1, t1, reduction~)
  assert_eq(fresh.shape, old.shape)
  assert_true(fresh.dtype == old.dtype)
  assert_eq(fresh.data.length(), old.data.length())
  assert_false(fresh.requires_grad)
  for i in 0..<old.numel() {
    assert_eq(fresh.data[i], old.data[i])
  }
}

///|
test "s294 mse_loss matches composed path across dtypes, shapes and reductions" {
  for reduction in ["mean", "sum", "none"] {
    s294_compare([5], @core.F32, reduction)
    s294_compare([3, 7], @core.F32, reduction)
    s294_compare([2, 4, 9], @core.F32, reduction)
    s294_compare([], @core.F32, reduction)
    s294_compare([3, 7], @core.F64, reduction)
    s294_compare([3, 7], @core.F16, reduction)
    s294_compare([3, 7], @core.BF16, reduction)
  }
  // non-square edge shapes with larger tail so the accumulator order matters
  s294_compare([17, 19], @core.F32, "mean")
  s294_compare([17, 19], @core.F32, "sum")
}

///|
test "s294 mse_loss keeps NaN, infinities and signed zero" {
  let pd = [0.0, -0.0, 1.0 / 0.0, -1.0 / 0.0, 0.0 / 0.0, 1.5, -2.25, 0.125]
  let td = [0.0, 0.0, 0.5, 0.5, 1.0, -1.5, 2.25, 0.5]
  for reduction in ["mean", "sum", "none"] {
    let old = s294_old_mse(
      @tensor.Tensor::from_data(pd, [2, 4]),
      @tensor.Tensor::from_data(td, [2, 4]),
      reduction,
    )
    let fresh = mse_loss(
      @tensor.Tensor::from_data(pd, [2, 4]),
      @tensor.Tensor::from_data(td, [2, 4]),
      reduction~,
    )
    assert_eq(fresh.numel(), old.numel())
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
}

///|
test "s294 mse_loss falls back to composition on broadcast and empty inputs" {
  let p = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let t = @tensor.Tensor::from_data([0.5, 1.5, 2.5], [3])
  for reduction in ["mean", "sum", "none"] {
    let old = s294_old_mse(p, t, reduction)
    let fresh = mse_loss(p, t, reduction~)
    assert_eq(fresh.shape, old.shape)
    for i in 0..<old.numel() {
      assert_eq(fresh.data[i], old.data[i])
    }
  }
  let empty = @tensor.zeros([0])
  let empty_none = mse_loss(empty, empty, reduction="none")
  assert_eq(empty_none.shape, [0])
  assert_eq(mse_loss(empty, empty, reduction="sum").data[0], 0.0)
  let mean_new = try {
    ignore(mse_loss(empty, empty, reduction="mean"))
    ""
  } catch {
    e => e.to_str()
  }
  let mean_old = try {
    ignore(s294_old_mse(empty, empty, "mean"))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(mean_new, mean_old)
  assert_true(mean_new.contains("InvalidArgument"))
}

///|
test "s294 mse_loss falls back on dtype mismatch and non-float inputs" {
  let p = @tensor.ones([2, 3])
  let t64 = @tensor.ones([2, 3], dtype=@core.F64)
  let new_err = try {
    ignore(mse_loss(p, t64))
    ""
  } catch {
    e => e.to_str()
  }
  let old_err = try {
    ignore(s294_old_mse(p, t64, "mean"))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(new_err, old_err)
  assert_true(new_err.contains("DTypeMismatch"))
  // non-float inputs stay on the composed path and agree bit for bit
  let pi = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.I32,
  )
  let ti = @tensor.Tensor::from_data(
    [4.0, 3.0, 2.0, 1.0],
    [2, 2],
    dtype=@core.I32,
  )
  for reduction in ["mean", "sum", "none"] {
    let old = s294_old_mse(pi, ti, reduction)
    let fresh = mse_loss(pi, ti, reduction~)
    assert_eq(fresh.shape, old.shape)
    assert_true(fresh.dtype == old.dtype)
    for i in 0..<old.numel() {
      assert_eq(fresh.data[i], old.data[i])
    }
  }
}

///|
test "s294 mse_loss keeps graph construction and gradients identical" {
  let pd = Array::makei(18, i => ((i * 7 % 11).to_double() - 5.0) * 0.25)
  let td = Array::makei(18, i => ((i * 5 % 13).to_double() - 6.0) * 0.125)
  for reduction in ["mean", "sum", "none"] {
    let p_old = @tensor.Tensor::from_data(pd, [3, 6], requires_grad=true)
    let t_old = @tensor.Tensor::from_data(td, [3, 6], requires_grad=true)
    let loss_old = s294_old_mse(p_old, t_old, reduction)
    sum(loss_old).backward()
    let p_new = @tensor.Tensor::from_data(pd, [3, 6], requires_grad=true)
    let t_new = @tensor.Tensor::from_data(td, [3, 6], requires_grad=true)
    let loss_new = mse_loss(p_new, t_new, reduction~)
    assert_true(loss_new.requires_grad)
    assert_true(loss_new.graph_size() > 1)
    sum(loss_new).backward()
    match (p_old.grad, t_old.grad, p_new.grad, t_new.grad) {
      (Some(gpo), Some(gto), Some(gpn), Some(gtn)) => {
        assert_eq(gpn.length(), gpo.length())
        assert_eq(gtn.length(), gto.length())
        for i in 0..<gpo.length() {
          assert_eq(gpn[i], gpo[i])
        }
        for i in 0..<gto.length() {
          assert_eq(gtn[i], gto[i])
        }
      }
      _ => fail("gradient missing on mse_loss path")
    }
  }
  let leaf = @core.no_grad(fn() raise @core.TorchError {
    mse_loss(
      @tensor.Tensor::from_data(pd, [3, 6], requires_grad=true),
      @tensor.Tensor::from_data(td, [3, 6], requires_grad=true),
    )
  })
  assert_false(leaf.requires_grad)
  assert_eq(leaf.graph_size(), 1)
}

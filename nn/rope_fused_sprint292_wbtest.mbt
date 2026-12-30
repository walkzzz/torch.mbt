///|
/// S292: `apply_rope` no-grad fused fast path.
///
/// The composed path builds `[T, dim]` cos/sin tables and then runs
/// `mul -> narrow/narrow/mul_scalar/concat -> mul -> add`, each over the full
/// tensor. The fast path must reproduce every table value and rounding point
/// bit for bit, stay a gradient leaf when no graph is needed, and leave the
/// composed path (error wording, dtype refusal, autograd) untouched otherwise.

///|
fn s292_old_apply_rope(
  x : @tensor.Tensor,
  base : Double,
  offset : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = x.rank()
  let dim = x.shape[rank - 1]
  let len = x.shape[rank - 2]
  let (cos, sin) = rope_table(len, dim, base~, offset~)
  let cos_shape : Array[Int32] = Array::make(rank, 1)
  cos_shape[rank - 2] = len
  cos_shape[rank - 1] = dim
  let cos_b = cos.reshape(cos_shape)
  let sin_b = sin.reshape(cos_shape)
  let last = rank - 1
  let half = dim / 2
  let first_part = @ops.narrow(x, last, 0, half)
  let second_part = @ops.narrow(x, last, half, half)
  let rot = @ops.concat(
    @ops.mul_scalar(second_part, -1.0),
    first_part,
    dim=last,
  )
  @ops.add(@ops.mul(x, cos_b), @ops.mul(rot, sin_b))
}

///|
fn s292_compare(
  xd : Array[Double],
  shape : Array[Int32],
  base : Double,
  offset : Int32,
) -> Unit raise {
  let slow = s292_old_apply_rope(
    @tensor.Tensor::from_data(xd, shape, requires_grad=true),
    base,
    offset,
  )
  let fast = @core.no_grad(fn() raise @core.TorchError {
    apply_rope(@tensor.Tensor::from_data(xd, shape), base~, offset~)
  })
  assert_eq(fast.shape, slow.shape)
  assert_false(fast.requires_grad)
  assert_eq(fast.graph_size(), 1)
  assert_eq(fast.numel(), slow.numel())
  for i in 0..<slow.numel() {
    assert_eq(fast.data[i], slow.data[i])
  }
}

///|
test "s292 apply_rope fast path matches F32 composition bit for bit" {
  let xd = [0.3, -1.2, 2.0, 0.5, 0.7, 0.1, -0.9, 1.4]
  s292_compare(xd, [1, 2, 4], 10000.0, 0)
  s292_compare(xd, [1, 2, 4], 10000.0, 5)
  s292_compare(xd, [1, 2, 4], 500000.0, 3)
  // rank-2 and rank-4, non-trivial T and dim
  let x2 = Array::makei(9 * 64, i => ((i * 13 % 29).to_double() - 14.0) * 0.125)
  s292_compare(x2, [9, 64], 10000.0, 7)
  let x4 = Array::makei(2 * 3 * 5 * 16, i => {
    ((i * 17 % 31).to_double() - 15.0) * 0.0625
  })
  s292_compare(x4, [2, 3, 5, 16], 10000.0, 0)
  s292_compare(x4, [2, 3, 5, 16], 10000.0, 11)
}

///|
test "s292 apply_rope fast path covers decode T=1 and minimal dim=2" {
  let dec = Array::makei(1 * 4 * 1 * 32, i => {
    (i * 7 % 23).to_double() * 0.0625 - 0.75
  })
  s292_compare(dec, [1, 4, 1, 32], 10000.0, 0)
  s292_compare(dec, [1, 4, 1, 32], 10000.0, 37)
  s292_compare([1.0, -2.0, 0.5, 3.0], [2, 2], 10000.0, 9)
  s292_compare([0.25, 0.75, -1.5, 1.25, 0.5, -0.25], [1, 3, 2], 10000.0, 1)
}

///|
test "s292 apply_rope fast path keeps NaN and signed-zero behaviour" {
  let xd = [0.0, -0.0, 0.0 / 0.0, -0.0, 1.0 / 0.0, -1.0 / 0.0, 2.0, -3.0]
  let slow = s292_old_apply_rope(
    @tensor.Tensor::from_data(xd, [2, 4], requires_grad=true),
    10000.0,
    1,
  )
  let fast = @core.no_grad(fn() raise @core.TorchError {
    apply_rope(@tensor.Tensor::from_data(xd, [2, 4]), offset=1)
  })
  for i in 0..<slow.numel() {
    let a = slow.data[i]
    let b = fast.data[i]
    assert_true(a.is_nan() == b.is_nan())
    if !a.is_nan() {
      assert_true(a == b)
      // Distinguishes +0.0 from -0.0 without relying on a signum helper.
      assert_true(1.0 / a == 1.0 / b)
    }
  }
}

///|
test "s292 apply_rope fast path returns empty tensor for T=0" {
  let y = @core.no_grad(fn() raise @core.TorchError {
    apply_rope(@tensor.Tensor::from_data([], [2, 0, 4]), offset=3)
  })
  assert_eq(y.shape, [2, 0, 4])
  assert_eq(y.numel(), 0)
  assert_false(y.requires_grad)
  assert_eq(y.graph_size(), 1)
}

///|
test "s292 apply_rope keeps graph and gradients on grad path" {
  let x = @tensor.Tensor::from_data(
    [0.3, -1.2, 2.0, 0.5, 0.7, 0.1, -0.9, 1.4],
    [1, 2, 4],
    requires_grad=true,
  )
  let y = apply_rope(x, offset=5)
  assert_true(y.requires_grad)
  assert_true(y.graph_size() > 1)
  @ops.sum(y).backward()
  match x.grad {
    Some(gx) => {
      let mut norm = 0.0
      for i in 0..<gx.length() {
        norm = norm + gx[i].abs()
      }
      assert_true(norm > 0.0)
    }
    None => fail("gradient missing on apply_rope path")
  }
}

///|
test "s292 apply_rope fallbacks keep original refusals" {
  let rank_msg = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        apply_rope(@tensor.Tensor::from_data([1.0, 2.0], [2]))
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(rank_msg.contains("RoPE expects at least a [T, dim] tensor"))
  let odd_msg = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        apply_rope(@tensor.Tensor::from_data([1.0, 2.0, 3.0], [1, 3]))
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(odd_msg.contains("RoPE needs an even dim of at least 2, got 3"))
  let off_msg = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        apply_rope(@tensor.Tensor::from_data([1.0, 2.0], [1, 2]), offset=-1)
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(off_msg.contains("RoPE offset must be non-negative, got -1"))
  // Non-F32 falls back to the composed path and keeps its dtype refusal.
  let dtype_msg = try {
    ignore(
      @core.no_grad(fn() raise @core.TorchError {
        apply_rope(
          @tensor.Tensor::from_data([1.0, 2.0], [1, 2], dtype=@core.F64),
        )
      }),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(dtype_msg.contains("DTypeMismatch"))
}

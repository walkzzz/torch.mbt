///|
/// S304: `pad` now walks the output as rows along the trailing axis -- the
/// outer axes advance as an odometer that maintains the source base and the
/// count of out-of-range padded outer axes, and every surviving row is three
/// plain runs (fill prefix, copy the span inside the input, fill suffix) --
/// instead of recomputing `flat / out_strides[k] % out_shape[k]` for every axis
/// of every element in both the forward copy and the backward scatter. This
/// file pins the public entry point (forward values, shape, gradients and
/// refusal wording) against a copy of the pre-0.1.459 division route kept here
/// as the independent reference, including non-contiguous and stride-0 inputs.

///|
/// The pre-0.1.459 route: one `flat / out_stride % out_dim` per axis per
/// element, in the forward copy and again in the backward scatter.
fn s304_old_pad(
  t : @tensor.Tensor,
  pads : Array[Int32],
  value : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if pads.length() % 2 != 0 {
    raise @core.InvalidArgument("pad expects an even number of pad amounts")
  }
  if pads.length() / 2 > rank {
    raise @core.InvalidArgument(
      "pad names \{pads.length() / 2} axes but the input has rank \{rank}",
    )
  }
  for p in pads {
    if p < 0 {
      raise @core.InvalidArgument("pad amounts must be non-negative")
    }
  }
  let out_shape = t.shape.copy()
  let mut axis = rank - 1
  let mut i = 0
  while i < pads.length() {
    let grown = out_shape[axis].to_int64() +
      pads[i].to_int64() +
      pads[i + 1].to_int64()
    if grown > @core.numel_cap() {
      raise @core.InvalidArgument(
        "pad result needs \{grown} elements on axis \{axis}, above the \{@core.numel_cap()} limit",
      )
    }
    out_shape[axis] = grown.to_int()
    axis = axis - 1
    i = i + 2
  }
  let in_strides = t.strides
  let out_strides = @core.contiguous_strides(out_shape)
  let n = numel_of(out_shape)
  let xdata = t.data
  let data = Array::make(n, 0.0)
  let left = Array::make(rank, 0)
  let padded = Array::make(rank, false)
  let mut axis2 = rank - 1
  let mut j = 0
  while j < pads.length() {
    left[axis2] = pads[j]
    padded[axis2] = true
    axis2 = axis2 - 1
    j = j + 2
  }
  for flat in 0..<n {
    let mut src = 0
    let mut inside = true
    for k in 0..<rank {
      let coord = flat / out_strides[k] % out_shape[k]
      if padded[k] {
        let c = coord - left[k]
        if c < 0 || c >= t.shape[k] {
          inside = false
        } else {
          src = src + c * in_strides[k]
        }
      } else {
        src = src + coord * in_strides[k]
      }
    }
    data[flat] = if inside { xdata[src] } else { value }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      let mut src = 0
      let mut inside = true
      for k in 0..<rank {
        let coord = flat / out_strides[k] % out_shape[k]
        if padded[k] {
          let c = coord - left[k]
          if c < 0 || c >= t.shape[k] {
            inside = false
          } else {
            src = src + c * in_strides[k]
          }
        } else {
          src = src + coord * in_strides[k]
        }
      }
      if inside {
        gt[src] = gt[src] + g[flat]
      }
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
fn s304_id(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  ignore(@core.numel(t.shape))
  t
}

///|
fn s304_vals(
  shape : Array[Int32],
  seed : Int32,
) -> Array[Double] raise @core.TorchError {
  let n = numel_of(shape)
  Array::makei(n, i => (((i * seed + 11) % 31).to_double() - 15.0) * 0.125)
}

///|
fn s304_compare(
  name : String,
  data : Array[Double],
  shape : Array[Int32],
  wrap : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError,
  pads : Array[Int32],
  value : Double,
) -> Unit raise {
  let old_leaf = @tensor.Tensor::from_data(data, shape, requires_grad=true)
  let new_leaf = @tensor.Tensor::from_data(data, shape, requires_grad=true)
  let old_out = s304_old_pad(wrap(old_leaf), pads, value)
  let new_out = pad(wrap(new_leaf), pads, value~)
  if old_out.shape != new_out.shape {
    fail(name + ": output shape differs")
  }
  if old_out.numel() != new_out.numel() {
    fail(name + ": output length differs")
  }
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      fail(
        name +
        ": forward value differs at \{i}: got \{new_out.data[i]} want \{old_out.data[i]}",
      )
    }
  }
  if old_out.numel() > 0 {
    let seed_vals = Array::makei(old_out.numel(), i => {
      (((i * 41 + 9) % 23).to_double() - 11.0) * 0.25
    })
    let seed = @tensor.Tensor::from_data(seed_vals, old_out.shape)
    old_out.backward_with(seed)
    new_out.backward_with(seed)
    match (old_leaf.grad, new_leaf.grad) {
      (None, None) => ()
      (Some(go), Some(gn)) => {
        if go.length() != gn.length() {
          fail(name + ": gradient length differs")
        }
        for i in 0..<go.length() {
          if go[i] != gn[i] {
            fail(
              name + ": gradient differs at \{i}: got \{gn[i]} want \{go[i]}",
            )
          }
        }
      }
      _ => fail(name + ": gradient presence differs")
    }
  }
}

///|
fn s304_expect_error(
  name : String,
  want : String,
  body : () -> Unit raise @core.TorchError,
) -> Unit raise {
  let mut got = ""
  body() catch {
    e => got = e.to_str()
  }
  if !got.contains(want) {
    fail("\{name}: expected refusal containing «\{want}», got «\{got}»")
  }
}

///|
test "s304 pad rank 1 and rank 2 rows match the division route" {
  let id = s304_id
  // rank 1: no pad, both sides, one side only, and a non-zero fill value
  s304_compare("pad [4] none", s304_vals([4], 5), [4], id, [], 0.0)
  s304_compare("pad [4] [1,1]", s304_vals([4], 5), [4], id, [1, 1], 0.0)
  s304_compare("pad [4] [0,3]", s304_vals([4], 7), [4], id, [0, 3], -3.25)
  s304_compare("pad [4] [3,0]", s304_vals([4], 7), [4], id, [3, 0], 2.5)
  s304_compare("pad [1] [2,2]", s304_vals([1], 3), [1], id, [2, 2], 9.0)
  // rank 2: only the trailing axis, only the leading axis, both, none
  let s23 = [2, 3]
  s304_compare("pad [2,3] none", s304_vals(s23, 3), s23, id, [], 0.0)
  s304_compare("pad [2,3] inner", s304_vals(s23, 3), s23, id, [1, 2], 0.0)
  s304_compare("pad [2,3] outer", s304_vals(s23, 3), s23, id, [0, 0, 1, 2], 1.5)
  s304_compare("pad [2,3] both", s304_vals(s23, 3), s23, id, [1, 1, 1, 1], 0.0)
  s304_compare(
    "pad [2,3] [0,2,1,0]",
    s304_vals(s23, 5),
    s23,
    id,
    [0, 2, 1, 0],
    4.0,
  )
  // wider than the input on the inner axis, and on the outer axis
  s304_compare(
    "pad [2,1] wide inner",
    s304_vals([2, 1], 5),
    [2, 1],
    id,
    [2, 3],
    0.0,
  )
  s304_compare(
    "pad [1,2] wide outer",
    s304_vals([1, 2], 5),
    [1, 2],
    id,
    [0, 0, 2, 2],
    7.0,
  )
  // non-contiguous input (transposed) exercises the per-axis strides
  let tr : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError = fn(
    t,
  ) raise @core.TorchError {
    permute(t, [1, 0])
  }
  s304_compare("pad transpose inner", s304_vals(s23, 3), s23, tr, [1, 1], 0.0)
  s304_compare(
    "pad transpose both",
    s304_vals(s23, 3),
    [3, 2],
    tr,
    [1, 2, 1, 0],
    -1.5,
  )
  // narrowed input: a non-contiguous view whose stride is not the row length
  let nr : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError = fn(
    t,
  ) raise @core.TorchError {
    narrow(t, 1, 1, 2)
  }
  s304_compare(
    "pad narrow inner",
    s304_vals([2, 3], 7),
    [2, 3],
    nr,
    [2, 1, 1, 1],
    0.5,
  )
}

///|
test "s304 pad padded outer axes and higher ranks match the division route" {
  let id = s304_id
  let s234 = [2, 3, 4]
  s304_compare("pad [2,3,4] none", s304_vals(s234, 3), s234, id, [], 0.0)
  s304_compare("pad [2,3,4] inner", s304_vals(s234, 3), s234, id, [1, 0], 0.0)
  s304_compare(
    "pad [2,3,4] last two",
    s304_vals(s234, 3),
    s234,
    id,
    [0, 1, 2, 1],
    2.0,
  )
  s304_compare(
    "pad [2,3,4] all three",
    s304_vals(s234, 5),
    s234,
    id,
    [1, 1, 0, 2, 1, 0],
    0.0,
  )
  s304_compare(
    "pad [2,3,4] outer only",
    s304_vals(s234, 5),
    s234,
    id,
    [0, 0, 0, 0, 1, 1],
    3.5,
  )
  // transposed rank 3: every axis non-contiguous
  let tr3 : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError = fn(
    t,
  ) raise @core.TorchError {
    permute(t, [2, 0, 1])
  }
  s304_compare(
    "pad [2,3,4] permuted",
    s304_vals(s234, 5),
    s234,
    tr3,
    [1, 2, 1, 0, 0, 1],
    -2.0,
  )
  // rank 4, all four axes padded
  let s4 = [2, 1, 3, 2]
  s304_compare(
    "pad rank4 all axes",
    s304_vals(s4, 3),
    s4,
    id,
    [1, 0, 0, 2, 1, 0, 0, 1],
    0.0,
  )
  let tr4 : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError = fn(
    t,
  ) raise @core.TorchError {
    permute(t, [3, 1, 0, 2])
  }
  s304_compare(
    "pad rank4 permuted",
    s304_vals(s4, 7),
    s4,
    tr4,
    [0, 1, 1, 1, 0, 1, 1, 0],
    1.25,
  )
  // rank 5: all five axes padded
  let s5 = [2, 2, 2, 2, 2]
  s304_compare(
    "pad rank5 all axes",
    s304_vals(s5, 3),
    s5,
    id,
    [1, 0, 0, 1, 1, 1, 0, 1, 1, 0],
    0.0,
  )
  // stride-0 input: many output rows land on the same input cell, so the
  // backward pass must accumulate rather than overwrite
  let ex : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError = fn(
    t,
  ) raise @core.TorchError {
    expand(t, [4, 3])
  }
  s304_compare(
    "pad expanded rows",
    s304_vals([1, 3], 3),
    [1, 3],
    ex,
    [1, 1, 1, 1],
    0.0,
  )
  s304_compare(
    "pad expanded outer",
    s304_vals([1, 3], 3),
    [1, 3],
    ex,
    [0, 0, 2, 1],
    6.0,
  )
  let ex1 : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError = fn(
    t,
  ) raise @core.TorchError {
    expand(t, [2, 2, 3])
  }
  s304_compare(
    "pad expanded rank3",
    s304_vals([2, 1, 3], 7),
    [2, 1, 3],
    ex1,
    [1, 0, 1, 1, 0, 1],
    -0.5,
  )
}

///|
test "s304 pad empty and scalar inputs match the division route" {
  let id = s304_id
  // rank-0 scalar: no axes, pads must be empty
  s304_compare("pad scalar", [1.5], [], id, [], 4.0)
  // pads=[] on every shape that would otherwise divide by an axis size
  s304_compare("pad [3] empty pads", s304_vals([3], 3), [3], id, [], 0.0)
  s304_compare(
    "pad [1,1,1] empty pads",
    s304_vals([1, 1, 1], 3),
    [1, 1, 1],
    id,
    [],
    0.0,
  )
  // zero-extent input, output filled with value
  s304_compare("pad [0] [2,3]", [], [0], id, [2, 3], 5.0)
  s304_compare("pad [2,0] inner", [], [2, 0], id, [1, 1], 1.5)
  s304_compare("pad [0,3] outer", [], [0, 3], id, [1, 1, 0, 0], 0.0)
  s304_compare("pad [0,0] both", [], [0, 0], id, [1, 0, 0, 1], 2.0)
  s304_compare("pad [2,3,0] inner", [], [2, 3, 0], id, [2, 0], -1.0)
}

///|
test "s304 pad refusals keep their wording" {
  s304_expect_error(
    "pad odd pads",
    "pad expects an even number of pad amounts",
    fn() raise @core.TorchError {
      ignore(pad(@tensor.zeros([2, 3]), [1, 1, 1]))
    },
  )
  s304_expect_error(
    "pad too many axes",
    "pad names 3 axes but the input has rank 2",
    fn() raise @core.TorchError {
      ignore(pad(@tensor.zeros([2, 3]), [1, 1, 1, 1, 1, 1]))
    },
  )
  s304_expect_error("pad negative amount", "pad amounts must be non-negative", fn() raise @core.TorchError {
    ignore(pad(@tensor.zeros([2, 3]), [-1, 1]))
  })
  s304_expect_error(
    "pad axis cap",
    "pad result needs 2147483648 elements on axis 0",
    fn() raise @core.TorchError {
      ignore(pad(@tensor.zeros([1]), [2147483647, 0]))
    },
  )
  s304_expect_error(
    "pad sum of both amounts on the cap",
    "elements on axis 0, above the",
    fn() raise @core.TorchError {
      ignore(pad(@tensor.zeros([2]), [2147483646, 1]))
    },
  )
}

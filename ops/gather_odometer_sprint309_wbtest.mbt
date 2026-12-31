///|
/// S309: `gather`'s non-last-axis route (`dim != rank - 1`) used to resolve
/// every element's source offset by recomputing `flat / out_strides[k] %
/// out_shape[k]` for each axis of each element. 0.1.464 replaces that with a
/// full-rank coordinate odometer that still visits flat indices in ascending
/// order, so the first offending index quoted by a refusal is unchanged. This
/// file keeps a copy of the pre-0.1.464 division route (validation included)
/// as the independent reference and pins forward values, shapes, gradients and
/// refusal wording against it, plus a few hand-computed coordinates.

///|
/// The pre-0.1.464 non-last-axis route, verbatim in behaviour: per-element
/// per-axis divisions, validation inline in ascending flat order.
fn s309_old_gather(
  t : @tensor.Tensor,
  dim : Int32,
  indices : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("gather needs at least one axis")
  }
  if indices.rank() != rank {
    raise @core.InvalidArgument(
      "gather index rank \{indices.rank()} must equal data rank \{rank}",
    )
  }
  let d = resolve_dim(dim, rank)
  for k in 0..<rank {
    if k != d && indices.shape[k] > t.shape[k] {
      raise @core.ShapeMismatch(
        "gather index axis \{k} is \{indices.shape[k]}, wider than the data's \{t.shape[k]}",
      )
    }
  }
  let out_shape = indices.shape.copy()
  let n = numel_of(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let in_strides = t.strides
  let selector = indices.data
  let limit = t.shape[d]
  let offsets = Array::make(n, 0)
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    let mut src = 0
    let mut picked = 0
    for k in 0..<rank {
      let coord = flat / out_strides[k] % out_shape[k]
      if k == d {
        let raw = selector[flat]
        if raw != raw.floor() {
          raise @core.InvalidArgument("gather index \{raw} is not an integer")
        }
        if raw < 0.0 || raw >= limit.to_double() {
          raise @core.IndexOutOfBounds(
            "gather index \{raw} outside [0, \{limit}) on axis \{d}",
          )
        }
        picked = raw.to_int()
      } else {
        src = src + coord * in_strides[k]
      }
    }
    offsets[flat] = src + picked * in_strides[d]
    data[flat] = t.data[offsets[flat]]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      gt[offsets[flat]] = gt[offsets[flat]] + g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
fn s309_indices(
  shape : Array[Int32],
  limit : Int32,
  seed : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let n = numel_of(shape)
  let vals = Array::makei(n, i => ((i * seed + 3) % limit).to_double())
  @tensor.Tensor::from_data(vals, shape)
}

///|
fn s309_vals(
  shape : Array[Int32],
  seed : Int32,
) -> Array[Double] raise @core.TorchError {
  let n = numel_of(shape)
  Array::makei(n, i => (((i * seed + 7) % 29).to_double() - 14.0) * 0.125)
}

///|
/// Runs the old division route and the current `gather` on two fresh
/// grad-tracking leaves with the same values and requires identical output
/// shape, bit-identical forward values and — when both are non-empty —
/// identical leaf gradients.
fn s309_compare(
  name : String,
  data : Array[Double],
  shape : Array[Int32],
  dim : Int32,
  indices : @tensor.Tensor,
) -> Unit raise {
  let old_leaf = @tensor.Tensor::from_data(data, shape, requires_grad=true)
  let new_leaf = @tensor.Tensor::from_data(data, shape, requires_grad=true)
  let old_out = s309_old_gather(old_leaf, dim, indices)
  let new_out = gather(new_leaf, dim, indices)
  if old_out.shape != new_out.shape {
    fail(name + ": output shape differs")
  }
  if old_out.dtype != new_out.dtype {
    fail(name + ": output dtype differs")
  }
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      fail(
        name +
        ": forward value differs at \{i}: got \{new_out.data[i]} want \{old_out.data[i]}",
      )
    }
  }
  if old_out.numel() > 0 && old_leaf.numel() > 0 {
    let seed_vals = Array::makei(old_out.numel(), i => {
      (((i * 37 + 5) % 19).to_double() - 9.0) * 0.25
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
fn s309_expect_error(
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
fn s309_check_direct(
  name : String,
  data : Array[Double],
  shape : Array[Int32],
  dim : Int32,
  idx_vals : Array[Double],
  idx_shape : Array[Int32],
  want : Array[Double],
) -> Unit raise {
  let t = @tensor.Tensor::from_data(data, shape)
  let idx = @tensor.Tensor::from_data(idx_vals, idx_shape)
  let out = gather(t, dim, idx)
  if out.shape != idx_shape {
    fail(name + ": output shape differs")
  }
  if out.data.length() != want.length() {
    fail(name + ": output length differs")
  }
  for i in 0..<want.length() {
    if out.data[i] != want[i] {
      fail(name + ": value at \{i} is \{out.data[i]}, want \{want[i]}")
    }
  }
}

///|
test "s309 gather non-last-axis odometer matches the division route across ranks" {
  // rank 1: the only axis is the last axis, so this pins the unchanged path
  let shape1 = [6]
  s309_compare(
    "gather [6] dim0",
    s309_vals(shape1, 5),
    shape1,
    0,
    s309_indices([4], 6, 3),
  )
  // rank 2, dim 0: indices wider than the data on axis 0, and narrower
  let shape24 = [3, 4]
  s309_compare(
    "gather [3,4] dim0 wider",
    s309_vals(shape24, 3),
    shape24,
    0,
    s309_indices([5, 4], 3, 7),
  )
  s309_compare(
    "gather [3,4] dim0 narrower",
    s309_vals(shape24, 3),
    shape24,
    0,
    s309_indices([2, 3], 3, 5),
  )
  // rank 3: leading axis, middle axis, and a negative dim resolving to axis 0
  let shape234 = [2, 3, 4]
  s309_compare(
    "gather [2,3,4] dim0",
    s309_vals(shape234, 7),
    shape234,
    0,
    s309_indices([3, 2, 3], 2, 5),
  )
  s309_compare(
    "gather [2,3,4] dim1",
    s309_vals(shape234, 7),
    shape234,
    1,
    s309_indices([2, 2, 4], 3, 5),
  )
  s309_compare(
    "gather [2,3,4] dim-3",
    s309_vals(shape234, 7),
    shape234,
    -3,
    s309_indices([5, 1, 2], 2, 11),
  )
  // rank 4 with every non-last dim
  let shape4 = [2, 2, 3, 2]
  let data4 = s309_vals(shape4, 9)
  s309_compare(
    "gather [2,2,3,2] dim0",
    data4,
    shape4,
    0,
    s309_indices([3, 2, 2, 2], 2, 5),
  )
  s309_compare(
    "gather [2,2,3,2] dim1",
    data4,
    shape4,
    1,
    s309_indices([2, 2, 2, 2], 2, 7),
  )
  s309_compare(
    "gather [2,2,3,2] dim2",
    data4,
    shape4,
    2,
    s309_indices([2, 2, 2, 2], 3, 5),
  )
  s309_compare(
    "gather [2,2,3,2] dim-4",
    data4,
    shape4,
    -4,
    s309_indices([1, 2, 3, 2], 2, 3),
  )
  // rank 5: carries must ripple through four leading axes
  let shape5 = [2, 2, 2, 2, 2]
  let data5 = s309_vals(shape5, 11)
  s309_compare(
    "gather [2,2,2,2,2] dim0",
    data5,
    shape5,
    0,
    s309_indices([2, 2, 2, 2, 2], 2, 3),
  )
  s309_compare(
    "gather [2,2,2,2,2] dim2",
    data5,
    shape5,
    2,
    s309_indices([2, 2, 1, 2, 2], 2, 9),
  )
  // size-1 axes: the odometer wraps at 1 with a zero-length contribution
  let shape1413 = [1, 4, 1, 3]
  let data1413 = s309_vals(shape1413, 13)
  s309_compare(
    "gather [1,4,1,3] dim0",
    data1413,
    shape1413,
    0,
    s309_indices([1, 3, 1, 2], 1, 5),
  )
  s309_compare(
    "gather [1,4,1,3] dim2",
    data1413,
    shape1413,
    2,
    s309_indices([1, 2, 1, 3], 1, 7),
  )
  s309_compare(
    "gather [1,4,1,3] dim1",
    data1413,
    shape1413,
    1,
    s309_indices([1, 3, 1, 3], 4, 5),
  )
  // repeated indices: the scatter-add gradient multiplies the repeats
  let shape34 = [3, 4]
  s309_compare(
    "gather [3,4] dim0 repeated",
    s309_vals(shape34, 17),
    shape34,
    0,
    @tensor.Tensor::from_data([0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0], [2, 4]),
  )
  // empty index tensors and empty data axes: zero-element output, no walk
  s309_compare(
    "gather empty indices [0,4] dim0",
    s309_vals(shape24, 3),
    shape24,
    0,
    @tensor.zeros([0, 4]),
  )
  s309_compare(
    "gather empty indices [0,4] dim1",
    s309_vals(shape24, 3),
    shape24,
    1,
    @tensor.zeros([0, 4]),
  )
  s309_compare(
    "gather empty axis [2,0,3] dim1",
    Array::make(0, 0.0),
    [2, 0, 3],
    1,
    @tensor.zeros([2, 0, 3]),
  )
  s309_compare(
    "gather empty axis [2,0,3] dim0",
    Array::make(0, 0.0),
    [2, 0, 3],
    0,
    @tensor.zeros([2, 0, 3]),
  )
}

///|
test "s309 gather odometer reports hand-computed row-major positions and keeps refusal order" {
  // dim=1 on [2,2,2] data 1..8, indices shape [2,1,2] values 1,0,0,1:
  // (0,0,0)->t(0,1,0)=3, (0,0,1)->t(0,0,1)=2, (1,0,0)->t(1,0,0)=5, (1,0,1)->t(1,1,1)=8
  s309_check_direct(
    "dim1 [2,2,2]",
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    [2, 2, 2],
    1,
    [1.0, 0.0, 0.0, 1.0],
    [2, 1, 2],
    [3.0, 2.0, 5.0, 8.0],
  )
  // dim=0 on [3,2] data 1..6, indices [4,2] = 2,0,1,1,0,1,2,1:
  // the leading coordinate here comes from the selector, not from `base`
  s309_check_direct(
    "dim0 [3,2]",
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [3, 2],
    0,
    [2.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0, 1.0],
    [4, 2],
    [5.0, 2.0, 3.0, 4.0, 1.0, 4.0, 5.0, 4.0],
  )
  // dim=1 on [2,2,2] with indices [2,2,2] = 0,1,1,0,1,0,0,1:
  // wraps on axis 2 then axis 1 (base must drop the axis-2 contribution)
  // coords: (0,0,0)->t(0,0,0)=1; (0,0,1)->t(0,1,1)=4; (0,1,0)->t(0,1,0)=3;
  // (0,1,1)->t(0,0,1)=2; (1,0,0)->t(1,1,0)=7; (1,0,1)->t(1,0,1)=6;
  // (1,1,0)->t(1,0,0)=5; (1,1,1)->t(1,1,1)=8
  s309_check_direct(
    "dim1 carry [2,2,2]",
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    [2, 2, 2],
    1,
    [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
    [2, 2, 2],
    [1.0, 4.0, 3.0, 2.0, 7.0, 6.0, 5.0, 8.0],
  )
  // refusal order: flat 5 holds -1 (out of range), flat 9 holds 2.5
  // (non-integer). The ascending flat scan must quote the -1 at flat 5,
  // exactly as the old division route did, not the later non-integer.
  let t = @tensor.zeros([2, 3, 4])
  let bad = Array::make(12, 0.0)
  bad[5] = -1.0
  bad[9] = 2.5
  let bad_idx = @tensor.Tensor::from_data(bad, [2, 2, 3])
  s309_expect_error(
    "first offending index in flat order",
    "gather index -1 outside [0, 3) on axis 1",
    fn() raise @core.TorchError { ignore(gather(t, 1, bad_idx)) },
  )
  // and when only the later slot is bad, its own message is quoted
  let bad2 = Array::make(12, 0.0)
  bad2[9] = 2.5
  let bad2_idx = @tensor.Tensor::from_data(bad2, [2, 2, 3])
  s309_expect_error(
    "single late non-integer",
    "gather index 2.5 is not an integer",
    fn() raise @core.TorchError { ignore(gather(t, 1, bad2_idx)) },
  )
  // refusals before the walk are untouched
  let x23 = @tensor.zeros([2, 3])
  s309_expect_error("gather scalar", "gather needs at least one axis", fn() raise @core.TorchError {
    ignore(gather(@tensor.Tensor::from_data([1.0], []), 0, @tensor.zeros([1])))
  })
  s309_expect_error(
    "gather rank",
    "gather index rank 1 must equal data rank 2",
    fn() raise @core.TorchError { ignore(gather(x23, 0, @tensor.zeros([2]))) },
  )
  s309_expect_error(
    "gather wider",
    "gather index axis 1 is 4, wider than the data's 3",
    fn() raise @core.TorchError {
      ignore(gather(x23, 0, @tensor.zeros([2, 4])))
    },
  )
  s309_expect_error("gather dim", "dimension 2 out of range for rank 2", fn() raise @core.TorchError {
    ignore(gather(x23, 2, @tensor.zeros([2, 3])))
  })
  let empty_axis_t = @tensor.Tensor::from_data(Array::make(0, 0.0), [2, 0, 3])
  s309_expect_error(
    "gather zero-length dim",
    "gather index 0 outside [0, 0) on axis 1",
    fn() raise @core.TorchError {
      ignore(gather(empty_axis_t, 1, @tensor.zeros([2, 1, 3])))
    },
  )
}

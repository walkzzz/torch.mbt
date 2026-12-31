///|
/// S302: the strided index/copy kernels (`permute`, `narrow`, `gather`,
/// `take_rows`) now resolve their source offsets with one odometer table
/// (`ops/util.mbt::strided_offsets`) instead of recomputing
/// `flat / out_stride % out_dim` for every axis of every element, in both the
/// forward copy and the backward scatter. This file pins the table against the
/// old division formula and pins the four public entry points (forward values,
/// shapes, gradients and refusal wording) against a copy of the pre-0.1.457
/// division route kept here as the independent reference.

///|
/// The pre-0.1.457 offset formula: one `flat / out_stride % out_dim` per axis.
fn s302_old_offsets(
  out_shape : Array[Int32],
  strides : Array[Int32],
) -> Array[Int32] raise @core.TorchError {
  let n = numel_of(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let offs = Array::make(n, 0)
  for flat in 0..<n {
    let mut s = 0
    for k in 0..<out_shape.length() {
      let coord = flat / out_strides[k] % out_shape[k]
      s = s + coord * strides[k]
    }
    offs[flat] = s
  }
  offs
}

///|
fn s302_check_offsets(
  out_shape : Array[Int32],
  strides : Array[Int32],
) -> Unit raise {
  let want = s302_old_offsets(out_shape, strides)
  let got = strided_offsets(out_shape, strides)
  if got.length() != want.length() {
    fail("strided_offsets length differs for \{@core.shape_to_str(out_shape)}")
  }
  for i in 0..<want.length() {
    if got[i] != want[i] {
      fail(
        "strided_offsets mismatch at \{i} for \{@core.shape_to_str(out_shape)}: got \{got[i]} want \{want[i]}",
      )
    }
  }
}

///|
fn s302_vals(
  shape : Array[Int32],
  seed : Int32,
) -> Array[Double] raise @core.TorchError {
  let n = numel_of(shape)
  Array::makei(n, i => (((i * seed + 7) % 29).to_double() - 14.0) * 0.125)
}

///|
fn s302_old_permute(
  t : @tensor.Tensor,
  dims : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let order = Array::make(rank, 0)
  for i, d in dims {
    order[i] = resolve_dim(d, rank)
  }
  let out_shape = Array::make(rank, 0)
  for i in 0..<rank {
    out_shape[i] = t.shape[order[i]]
  }
  let n = t.numel()
  let out_strides = @core.contiguous_strides(out_shape)
  let in_strides = t.strides
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    let mut src = 0
    for d in 0..<rank {
      let coord = flat / out_strides[d] % out_shape[d]
      src = src + coord * in_strides[order[d]]
    }
    data[flat] = t.data[src]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(n, 0.0)
    for flat in 0..<n {
      let mut src = 0
      for d in 0..<rank {
        let coord = flat / out_strides[d] % out_shape[d]
        src = src + coord * in_strides[order[d]]
      }
      gt[src] = g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
fn s302_old_narrow(
  t : @tensor.Tensor,
  dim : Int32,
  start : Int32,
  length : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let d = resolve_dim(dim, t.rank())
  let rank = t.rank()
  let out_shape = t.shape.copy()
  out_shape[d] = length
  let n = numel_of(out_shape)
  let in_strides = t.strides
  let out_strides = @core.contiguous_strides(out_shape)
  let dim_stride = in_strides[d]
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    let mut src = 0
    for k in 0..<rank {
      let coord = flat / out_strides[k] % out_shape[k]
      src = src + coord * in_strides[k]
    }
    data[flat] = t.data[src + start * dim_stride]
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      let mut src = 0
      for k in 0..<rank {
        let coord = flat / out_strides[k] % out_shape[k]
        src = src + coord * in_strides[k]
      }
      gt[src + start * dim_stride] = g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

///|
fn s302_old_gather(
  t : @tensor.Tensor,
  dim : Int32,
  indices : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let d = resolve_dim(dim, rank)
  let out_shape = indices.shape.copy()
  let n = numel_of(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let in_strides = t.strides
  let selector = indices.data
  let offsets = Array::make(n, 0)
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    let mut src = 0
    let mut picked = 0
    for k in 0..<rank {
      let coord = flat / out_strides[k] % out_shape[k]
      if k == d {
        picked = selector[flat].to_int()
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
fn s302_old_take_rows(
  t : @tensor.Tensor,
  indices : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  let rows = t.shape[0]
  let out_shape : Array[Int32] = [indices.length()]
  for k in 1..<rank {
    out_shape.push(t.shape[k])
  }
  let row_size = if rows == 0 { 0 } else { t.numel() / rows }
  let tail_strides = @core.contiguous_strides(out_shape)
  let in_strides = t.strides
  let n = indices.length() * row_size
  let offsets = Array::make(n, 0)
  let data = Array::make(n, 0.0)
  for r in 0..<indices.length() {
    let row = indices[r]
    for j in 0..<row_size {
      let mut src = row * in_strides[0]
      let mut rest = j
      for k in 1..<rank {
        let stride = tail_strides[k]
        let coord = rest / stride
        rest = rest % stride
        src = src + coord * in_strides[k]
      }
      offsets[r * row_size + j] = src
      data[r * row_size + j] = t.data[src]
    }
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
/// Runs the old division route and the current implementation on two fresh
/// grad-tracking leaves with the same values, and requires identical output
/// shape, identical forward values (bit for bit) and — when the output is not
/// empty — identical leaf gradients under one deterministic seed.
fn s302_compare(
  name : String,
  data : Array[Double],
  shape : Array[Int32],
  old_fn : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError,
  new_fn : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError,
) -> Unit raise {
  let old_leaf = @tensor.Tensor::from_data(data, shape, requires_grad=true)
  let new_leaf = @tensor.Tensor::from_data(data, shape, requires_grad=true)
  let old_out = old_fn(old_leaf)
  let new_out = new_fn(new_leaf)
  if old_out.shape != new_out.shape {
    fail(name + ": output shape differs")
  }
  for i in 0..<old_out.numel() {
    if old_out.data[i] != new_out.data[i] {
      fail(name + ": forward value differs at \{i}")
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
fn s302_indices(
  shape : Array[Int32],
  limit : Int32,
  seed : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let n = numel_of(shape)
  let vals = Array::makei(n, i => ((i * seed + 3) % limit).to_double())
  @tensor.Tensor::from_data(vals, shape)
}

///|
fn s302_expect_error(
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
test "s302 strided_offsets equals the division formula across shapes and strides" {
  s302_check_offsets([], [])
  s302_check_offsets([1], [3])
  s302_check_offsets([7], [2])
  s302_check_offsets([3, 4], [4, 1])
  s302_check_offsets([3, 4], [1, 3])
  s302_check_offsets([3, 4], [0, 0])
  s302_check_offsets([3, 4], [5, 0])
  s302_check_offsets([2, 3, 4], [12, 4, 1])
  s302_check_offsets([2, 3, 4], [1, 2, 4])
  s302_check_offsets([2, 3, 4], [0, 3, 0])
  s302_check_offsets([2, 3, 4], [7, 2, 1])
  s302_check_offsets([1, 4, 1, 3], [12, 3, 3, 1])
  s302_check_offsets([1, 4, 1, 3], [0, 3, 0, 1])
  s302_check_offsets([4, 1, 3], [3, 3, 1])
  s302_check_offsets([4, 1, 3], [1, 9, 1])
  s302_check_offsets([2, 0, 3], [3, 3, 1])
  s302_check_offsets([0], [4])
  s302_check_offsets([0, 5], [5, 1])
  s302_check_offsets([2, 2, 2, 2, 2], [16, 0, 4, 2, 1])
  s302_check_offsets([2, 2, 2, 2, 2], [1, 8, 4, 2, 0])
}

///|
test "s302 permute forward, backward and refusals match the division route" {
  // rank 2
  s302_compare(
    "permute [2,4] swap",
    s302_vals([2, 4], 5),
    [2, 4],
    fn(t) raise @core.TorchError { s302_old_permute(t, [1, 0]) },
    fn(t) raise @core.TorchError { permute(t, [1, 0]) },
  )
  // rank 3: all six orders, including size-1 axes
  let shapes3 : Array[Array[Int32]] = [[2, 3, 4], [3, 1, 2]]
  let orders3 : Array[Array[Int32]] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
  ]
  for shape in shapes3 {
    for order in orders3 {
      s302_compare(
        "permute \{@core.shape_to_str(shape)} \{@core.shape_to_str(order)}",
        s302_vals(shape, 3),
        shape,
        fn(t) raise @core.TorchError { s302_old_permute(t, order) },
        fn(t) raise @core.TorchError { permute(t, order) },
      )
    }
  }
  // rank 4, including a negative dim
  let shape4 = [2, 1, 3, 2]
  let orders4 : Array[Array[Int32]] = [
    [3, 1, 0, 2],
    [1, 3, 2, 0],
    [0, 1, 2, 3],
    [-1, 0, 1, 2],
  ]
  for order in orders4 {
    s302_compare(
      "permute [2,1,3,2] \{@core.shape_to_str(order)}",
      s302_vals(shape4, 11),
      shape4,
      fn(t) raise @core.TorchError { s302_old_permute(t, order) },
      fn(t) raise @core.TorchError { permute(t, order) },
    )
  }
  // rank 5: an order that moves every axis
  let shape5 = [2, 2, 2, 2, 2]
  s302_compare(
    "permute rank5",
    s302_vals(shape5, 3),
    shape5,
    fn(t) raise @core.TorchError { s302_old_permute(t, [4, 2, 0, 3, 1]) },
    fn(t) raise @core.TorchError { permute(t, [4, 2, 0, 3, 1]) },
  )
  // empty output and rank-0 scalar
  s302_compare(
    "permute empty",
    s302_vals([2, 0, 3], 3),
    [2, 0, 3],
    fn(t) raise @core.TorchError { s302_old_permute(t, [2, 0, 1]) },
    fn(t) raise @core.TorchError { permute(t, [2, 0, 1]) },
  )
  s302_compare(
    "permute scalar",
    [1.5],
    [],
    fn(t) raise @core.TorchError { s302_old_permute(t, []) },
    fn(t) raise @core.TorchError { permute(t, []) },
  )
  // refusals
  s302_expect_error("permute count", "permute expects 2 indices, got 3", fn() raise @core.TorchError {
    ignore(permute(@tensor.zeros([2, 3]), [0, 1, 2]))
  })
  s302_expect_error("permute unique", "permute indices must be unique", fn() raise @core.TorchError {
    ignore(permute(@tensor.zeros([2, 3]), [0, 0]))
  })
  s302_expect_error("permute dim", "dimension 5 out of range for rank 2", fn() raise @core.TorchError {
    ignore(permute(@tensor.zeros([2, 3]), [0, 5]))
  })
}

///|
test "s302 narrow forward, backward and refusals match the division route" {
  let shape = [2, 3, 4]
  let cuts : Array[(Int32, Int32, Int32)] = [
    (0, 0, 2),
    (0, 1, 1),
    (1, 0, 3),
    (1, 2, 0),
    (2, 0, 4),
    (2, 1, 2),
    (-1, 2, 2),
    (-3, 1, 0),
  ]
  for cut in cuts {
    let (dim, start, len) = cut
    s302_compare(
      "narrow [2,3,4] (\{dim},\{start},\{len})",
      s302_vals(shape, 7),
      shape,
      fn(t) raise @core.TorchError { s302_old_narrow(t, dim, start, len) },
      fn(t) raise @core.TorchError { narrow(t, dim, start, len) },
    )
  }
  let shape1 = [7]
  s302_compare(
    "narrow [7] (0,3,2)",
    s302_vals(shape1, 5),
    shape1,
    fn(t) raise @core.TorchError { s302_old_narrow(t, 0, 3, 2) },
    fn(t) raise @core.TorchError { narrow(t, 0, 3, 2) },
  )
  let shape4 = [2, 4, 3, 2]
  s302_compare(
    "narrow rank4",
    s302_vals(shape4, 13),
    shape4,
    fn(t) raise @core.TorchError { s302_old_narrow(t, 2, 1, 1) },
    fn(t) raise @core.TorchError { narrow(t, 2, 1, 1) },
  )
  // empty cut at the right edge, and length 0 on the leading axis
  let shape2 = [4, 5]
  s302_compare(
    "narrow empty at edge",
    s302_vals(shape2, 5),
    shape2,
    fn(t) raise @core.TorchError { s302_old_narrow(t, 1, 5, 0) },
    fn(t) raise @core.TorchError { narrow(t, 1, 5, 0) },
  )
  s302_compare(
    "narrow empty leading",
    s302_vals(shape, 7),
    shape,
    fn(t) raise @core.TorchError { s302_old_narrow(t, 0, 2, 0) },
    fn(t) raise @core.TorchError { narrow(t, 0, 2, 0) },
  )
  // refusals: out of range, negative length, Int32 overflow at the end, bad dim
  let x4 = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [4])
  s302_expect_error("narrow range", "narrow [3, 5) out of range for size 4", fn() raise @core.TorchError {
    ignore(narrow(x4, 0, 3, 2))
  })
  s302_expect_error(
    "narrow negative length",
    "narrow length must be non-negative",
    fn() raise @core.TorchError { ignore(narrow(x4, 0, 1, -1)) },
  )
  s302_expect_error(
    "narrow overflow end",
    "narrow [2147483647, 2147483648) out of range for size 4",
    fn() raise @core.TorchError { ignore(narrow(x4, 0, 2147483647, 1)) },
  )
  s302_expect_error("narrow dim", "dimension 2 out of range for rank 1", fn() raise @core.TorchError {
    ignore(narrow(x4, 2, 0, 1))
  })
}

///|
test "s302 gather forward, backward and refusals match the division route" {
  // rank 1: table lookup along the only axis, repeated indices accumulate
  let shape1 = [6]
  let idx1 = s302_indices([4], 6, 3)
  s302_compare(
    "gather [6] dim0",
    s302_vals(shape1, 5),
    shape1,
    fn(t) raise @core.TorchError { s302_old_gather(t, 0, idx1) },
    fn(t) raise @core.TorchError { gather(t, 0, idx1) },
  )
  // rank 2: dim 0 with a taller index tensor, dim 1 with a wider one
  let shape24 = [3, 4]
  let idx24_0 = s302_indices([5, 4], 3, 7)
  s302_compare(
    "gather [3,4] dim0",
    s302_vals(shape24, 3),
    shape24,
    fn(t) raise @core.TorchError { s302_old_gather(t, 0, idx24_0) },
    fn(t) raise @core.TorchError { gather(t, 0, idx24_0) },
  )
  let idx24_1 = s302_indices([3, 6], 4, 5)
  s302_compare(
    "gather [3,4] dim1",
    s302_vals(shape24, 3),
    shape24,
    fn(t) raise @core.TorchError { s302_old_gather(t, 1, idx24_1) },
    fn(t) raise @core.TorchError { gather(t, 1, idx24_1) },
  )
  // rank 3: middle axis and negative dim resolving to the leading axis
  let shape234 = [2, 3, 4]
  let idx234_1 = s302_indices([2, 2, 4], 3, 5)
  s302_compare(
    "gather [2,3,4] dim1",
    s302_vals(shape234, 7),
    shape234,
    fn(t) raise @core.TorchError { s302_old_gather(t, 1, idx234_1) },
    fn(t) raise @core.TorchError { gather(t, 1, idx234_1) },
  )
  let idx234_neg = s302_indices([5, 1, 2], 2, 11)
  s302_compare(
    "gather [2,3,4] dim-3",
    s302_vals(shape234, 7),
    shape234,
    fn(t) raise @core.TorchError { s302_old_gather(t, -3, idx234_neg) },
    fn(t) raise @core.TorchError { gather(t, -3, idx234_neg) },
  )
  // rank 4
  let shape4 = [2, 2, 3, 2]
  let idx4 = s302_indices([2, 2, 2, 2], 3, 5)
  s302_compare(
    "gather [2,2,3,2] dim-2",
    s302_vals(shape4, 9),
    shape4,
    fn(t) raise @core.TorchError { s302_old_gather(t, -2, idx4) },
    fn(t) raise @core.TorchError { gather(t, -2, idx4) },
  )
  // empty index tensor: zero-element output, forward only
  let idx_empty = @tensor.zeros([0, 4])
  s302_compare(
    "gather empty indices",
    s302_vals(shape24, 3),
    shape24,
    fn(t) raise @core.TorchError { s302_old_gather(t, 0, idx_empty) },
    fn(t) raise @core.TorchError { gather(t, 0, idx_empty) },
  )
  // refusals
  let x23 = @tensor.zeros([2, 3])
  s302_expect_error("gather scalar", "gather needs at least one axis", fn() raise @core.TorchError {
    ignore(gather(@tensor.Tensor::from_data([1.0], []), 0, @tensor.zeros([1])))
  })
  s302_expect_error(
    "gather rank",
    "gather index rank 1 must equal data rank 2",
    fn() raise @core.TorchError { ignore(gather(x23, 0, @tensor.zeros([2]))) },
  )
  s302_expect_error(
    "gather wider",
    "gather index axis 1 is 4, wider than the data's 3",
    fn() raise @core.TorchError {
      ignore(gather(x23, 0, @tensor.zeros([2, 4])))
    },
  )
  s302_expect_error("gather dim", "dimension 2 out of range for rank 2", fn() raise @core.TorchError {
    ignore(gather(x23, 2, @tensor.zeros([2, 3])))
  })
  let frac = @tensor.Tensor::from_data([1.5, 0.0, 0.0, 0.0, 0.0, 0.0], [2, 3])
  s302_expect_error(
    "gather non-integer",
    "gather index 1.5 is not an integer",
    fn() raise @core.TorchError { ignore(gather(x23, 1, frac)) },
  )
  let too_big = @tensor.Tensor::from_data([0.0, 3.0, 0.0, 0.0, 0.0, 0.0], [2, 3])
  s302_expect_error("gather range", "gather index 3 outside [0, 3) on axis 1", fn() raise @core.TorchError {
    ignore(gather(x23, 1, too_big))
  })
  let negative = @tensor.Tensor::from_data([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [
    2, 3,
  ])
  s302_expect_error(
    "gather negative",
    "gather index -1 outside [0, 3) on axis 1",
    fn() raise @core.TorchError { ignore(gather(x23, 1, negative)) },
  )
  let huge = 1.0e308 * 10.0
  let inf_idx = @tensor.Tensor::from_data([0.0, huge, 0.0, 0.0, 0.0, 0.0], [
    2, 3,
  ])
  s302_expect_error("gather inf", "outside [0, 3) on axis 1", fn() raise @core.TorchError {
    ignore(gather(x23, 1, inf_idx))
  })
}

///|
test "s302 take_rows forward, backward and refusals match the division route" {
  // rank 1, repeated indices
  let shape1 = [6]
  s302_compare(
    "take_rows [6]",
    s302_vals(shape1, 5),
    shape1,
    fn(t) raise @core.TorchError { s302_old_take_rows(t, [5, 0, 5]) },
    fn(t) raise @core.TorchError { take_rows(t, [5, 0, 5]) },
  )
  // rank 2
  let shape24 = [5, 4]
  s302_compare(
    "take_rows [5,4]",
    s302_vals(shape24, 3),
    shape24,
    fn(t) raise @core.TorchError { s302_old_take_rows(t, [3, 1, 3, 0]) },
    fn(t) raise @core.TorchError { take_rows(t, [3, 1, 3, 0]) },
  )
  // rank 3 with size-1 trailing axis
  let shape3 = [4, 3, 2]
  s302_compare(
    "take_rows [4,3,2]",
    s302_vals(shape3, 7),
    shape3,
    fn(t) raise @core.TorchError { s302_old_take_rows(t, [2, 2, 0]) },
    fn(t) raise @core.TorchError { take_rows(t, [2, 2, 0]) },
  )
  let shape3b = [3, 2, 1]
  s302_compare(
    "take_rows [3,2,1]",
    s302_vals(shape3b, 11),
    shape3b,
    fn(t) raise @core.TorchError { s302_old_take_rows(t, [2, 0, 2]) },
    fn(t) raise @core.TorchError { take_rows(t, [2, 0, 2]) },
  )
  // rank 4
  let shape4 = [3, 2, 2, 2]
  s302_compare(
    "take_rows [3,2,2,2]",
    s302_vals(shape4, 13),
    shape4,
    fn(t) raise @core.TorchError { s302_old_take_rows(t, [2, 0, 2]) },
    fn(t) raise @core.TorchError { take_rows(t, [2, 0, 2]) },
  )
  // empty index list: [0, 4] output, forward only
  let none : Array[Int32] = []
  s302_compare(
    "take_rows empty indices",
    s302_vals(shape24, 3),
    shape24,
    fn(t) raise @core.TorchError { s302_old_take_rows(t, none) },
    fn(t) raise @core.TorchError { take_rows(t, none) },
  )
  // zero rows in the source / zero trailing elements: both empty outputs
  s302_compare(
    "take_rows zero rows",
    [],
    [0, 3],
    fn(t) raise @core.TorchError { s302_old_take_rows(t, none) },
    fn(t) raise @core.TorchError { take_rows(t, none) },
  )
  s302_compare(
    "take_rows zero trailing",
    [],
    [3, 0],
    fn(t) raise @core.TorchError { s302_old_take_rows(t, [2, 1]) },
    fn(t) raise @core.TorchError { take_rows(t, [2, 1]) },
  )
  // refusals
  s302_expect_error("take_rows range", "take_rows index 4 outside [0, 3)", fn() raise @core.TorchError {
    ignore(take_rows(@tensor.zeros([3, 2]), [0, 4]))
  })
  s302_expect_error("take_rows negative", "take_rows index -1 outside [0, 3)", fn() raise @core.TorchError {
    ignore(take_rows(@tensor.zeros([3, 2]), [-1]))
  })
  s302_expect_error("take_rows scalar", "take_rows needs at least one axis", fn() raise @core.TorchError {
    ignore(take_rows(@tensor.Tensor::from_data([1.0], []), [0]))
  })
}

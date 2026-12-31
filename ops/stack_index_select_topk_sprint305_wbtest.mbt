///|
/// S305: `stack`, `index_select` and `topk`'s index gather were the remaining
/// ops entry points that recomputed `flat / out_strides[k] % out_shape[k]` for
/// every axis of every output element. They now walk the output as a
/// coordinate odometer (`stack` also folds its `count` backward scans of `g`
/// into one scatter into per-input buffers). This file pins forward values,
/// shapes, gradients and refusal wording against copies of the pre-0.1.460
/// division routes kept here as the independent reference.

///|
fn s305_vals(
  shape : Array[Int32],
  seed : Int32,
) -> Array[Double] raise @core.TorchError {
  let n = numel_of(shape)
  Array::makei(n, i => (((i * seed + 13) % 37).to_double() - 18.0) * 0.125)
}

///|
fn s305_compare_grad(
  name : String,
  old_leaf : @tensor.Tensor,
  new_leaf : @tensor.Tensor,
) -> Unit raise {
  match (old_leaf.grad, new_leaf.grad) {
    (None, None) => ()
    (Some(go), Some(gn)) => {
      if go.length() != gn.length() {
        fail(name + ": gradient length differs")
      }
      for i in 0..<go.length() {
        if go[i] != gn[i] {
          fail(name + ": gradient differs at \{i}: got \{gn[i]} want \{go[i]}")
        }
      }
    }
    _ => fail(name + ": gradient presence differs")
  }
}

///|
fn s305_expect_error(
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
/// Pre-0.1.460 `stack_index`: one `flat / out_stride % out_dim` per axis.
fn s305_old_stack_index(
  flat : Int32,
  out_shape : Array[Int32],
  out_strides : Array[Int32],
  axis : Int32,
  inner_strides : Array[Int32],
) -> (Int32, Int32) {
  let mut slice = 0
  let mut inner = 0
  let mut pos = 0
  for k in 0..<out_shape.length() {
    let coord = flat / out_strides[k] % out_shape[k]
    if k == axis {
      slice = coord
    } else {
      inner = inner + coord * inner_strides[pos]
      pos = pos + 1
    }
  }
  (slice, inner)
}

///|
/// Pre-0.1.460 `stack`: per-element `stack_index` in the forward copy and in
/// each of the `count` backward scans.
fn s305_old_stack(
  tensors : Array[@tensor.Tensor],
  dim : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  let count = tensors.length()
  if count == 0 {
    raise @core.InvalidArgument("stack expects at least one tensor")
  }
  let first = tensors[0]
  let rank = first.rank()
  let d = resolve_dim(dim, rank + 1)
  for i, t in tensors {
    if t.rank() != rank {
      raise @core.ShapeMismatch("stack requires equal ranks")
    }
    if t.shape != first.shape {
      raise @core.ShapeMismatch(
        "stack input \{i} has shape \{@core.shape_to_str(t.shape)}, expected \{@core.shape_to_str(first.shape)}",
      )
    }
    if t.dtype != first.dtype {
      raise @core.DTypeMismatch("stack requires equal dtypes")
    }
  }
  let out_shape = Array::make(rank + 1, 0)
  let mut pos = 0
  for k in 0..<(rank + 1) {
    if k == d {
      out_shape[k] = count
    } else {
      out_shape[k] = first.shape[pos]
      pos = pos + 1
    }
  }
  let n = numel_of(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let inner_strides = first.strides
  let data = Array::make(n, 0.0)
  for flat in 0..<n {
    let (slice, inner) = s305_old_stack_index(
      flat, out_shape, out_strides, d, inner_strides,
    )
    data[flat] = tensors[slice].data[inner]
  }
  @tensor.tracked_output(data, out_shape, first.dtype, first.device, tensors, fn(
    g,
  ) {
    for idx in 0..<count {
      let gt = Array::make(first.numel(), 0.0)
      for flat in 0..<n {
        let (slice, inner) = s305_old_stack_index(
          flat, out_shape, out_strides, d, inner_strides,
        )
        if slice == idx {
          gt[inner] = g[flat]
        }
      }
      @tensor.acc_grad(tensors[idx], gt)
    }
  })
}

///|
/// Pre-0.1.460 `index_select`: per-axis divisions in the forward copy.
fn s305_old_index_select(
  t : @tensor.Tensor,
  dim : Int32,
  indices : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("index_select needs at least one axis")
  }
  let d = resolve_dim(dim, rank)
  let limit = t.shape[d]
  let m = indices.length()
  let out_shape = t.shape.copy()
  out_shape[d] = m
  let n = numel_of(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let in_strides = t.strides
  let data = Array::make(n, 0.0)
  let offsets = Array::make(n, 0)
  for flat in 0..<n {
    let mut src = 0
    for k in 0..<rank {
      let coord = flat / out_strides[k] % out_shape[k]
      if k == d {
        let raw = indices[coord]
        let idx = if raw < 0 { raw + limit } else { raw }
        if idx < 0 || idx >= limit {
          raise @core.IndexOutOfBounds(
            "index_select index \{raw} outside [0, \{limit}) on axis \{d}",
          )
        }
        src = src + idx * in_strides[k]
      } else {
        src = src + coord * in_strides[k]
      }
    }
    offsets[flat] = src
    data[flat] = t.data[src]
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
/// Pre-0.1.460 `topk` index gather: `flat / out_stride % out_dim` per axis.
fn s305_old_topk_indices(
  t : @tensor.Tensor,
  k : Int32,
  dim : Int32,
  largest : Bool,
) -> Array[Int32] raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("topk needs at least one axis")
  }
  let axis = resolve_dim(dim, rank)
  let size = t.shape[axis]
  if k < 1 || k > size {
    raise @core.InvalidArgument("topk k=\{k} out of range for size \{size}")
  }
  let sorted = sort(t, dim=axis, descending=largest)
  let out_shape = t.shape.copy()
  out_shape[axis] = k
  let n = numel_of(out_shape)
  let out_strides = @core.contiguous_strides(out_shape)
  let src_strides = @core.contiguous_strides(t.shape)
  let indices = Array::make(n, 0)
  for flat in 0..<n {
    let mut src_flat = 0
    for d in 0..<rank {
      let coord = flat / out_strides[d] % out_shape[d]
      src_flat = src_flat + coord * src_strides[d]
    }
    indices[flat] = sorted.indices[src_flat]
  }
  indices
}

///|
fn s305_compare_stack(
  name : String,
  values : Array[Array[Double]],
  shape : Array[Int32],
  dim : Int32,
) -> Unit raise {
  let old_leaves : Array[@tensor.Tensor] = []
  let new_leaves : Array[@tensor.Tensor] = []
  for i in 0..<values.length() {
    old_leaves.push(
      @tensor.Tensor::from_data(values[i], shape, requires_grad=true),
    )
    new_leaves.push(
      @tensor.Tensor::from_data(values[i], shape, requires_grad=true),
    )
  }
  let old_out = s305_old_stack(old_leaves, dim)
  let new_out = stack(new_leaves, dim~)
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
      (((i * 43 + 7) % 29).to_double() - 14.0) * 0.25
    })
    let seed = @tensor.Tensor::from_data(seed_vals, old_out.shape)
    old_out.backward_with(seed)
    new_out.backward_with(seed)
    for i in 0..<old_leaves.length() {
      s305_compare_grad("\{name} input \{i}", old_leaves[i], new_leaves[i])
    }
  }
}

///|
fn s305_compare_index_select(
  name : String,
  data : Array[Double],
  shape : Array[Int32],
  dim : Int32,
  indices : Array[Int32],
) -> Unit raise {
  let old_leaf = @tensor.Tensor::from_data(data, shape, requires_grad=true)
  let new_leaf = @tensor.Tensor::from_data(data, shape, requires_grad=true)
  let old_out = s305_old_index_select(old_leaf, dim, indices)
  let new_out = index_select(new_leaf, dim, indices)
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
      (((i * 47 + 3) % 23).to_double() - 11.0) * 0.25
    })
    let seed = @tensor.Tensor::from_data(seed_vals, old_out.shape)
    old_out.backward_with(seed)
    new_out.backward_with(seed)
    s305_compare_grad(name, old_leaf, new_leaf)
  }
}

///|
fn s305_compare_topk(
  name : String,
  data : Array[Double],
  shape : Array[Int32],
  k : Int32,
  dim : Int32,
  largest : Bool,
) -> Unit raise {
  let t = @tensor.Tensor::from_data(data, shape)
  let got = topk(t, k, dim~, largest~)
  let want = s305_old_topk_indices(t, k, dim, largest)
  if got.indices.length() != want.length() {
    fail(name + ": indices length differs")
  }
  for i in 0..<want.length() {
    if got.indices[i] != want[i] {
      fail(
        name + ": index differs at \{i}: got \{got.indices[i]} want \{want[i]}",
      )
    }
  }
}

///|
test "s305 stack forward, backward and refusals match the division route" {
  // rank 0 scalars: dim 0 or -1 stacks along the only new axis
  s305_compare_stack("stack scalars dim0", [[1.5], [-2.0], [0.25]], [], 0)
  s305_compare_stack("stack scalars dim-1", [[1.5], [-2.0]], [], -1)
  // rank 1: every legal dim, including negatives and count 1
  let vecs : Array[Array[Double]] = [
    [1.0, -2.0, 3.5],
    [0.5, 4.0, -1.5],
    [-3.0, 2.0, 2.0],
  ]
  for dim in 0..<2 {
    s305_compare_stack("stack [3] dim\{dim}", vecs, [3], dim)
  }
  s305_compare_stack("stack [3] dim-1", vecs, [3], -1)
  s305_compare_stack("stack [3] dim-2", vecs, [3], -2)
  // rank 2: every legal dim (5 values span the axis slot, ends included)
  let mats : Array[Array[Double]] = [
    s305_vals([2, 3], 3),
    s305_vals([2, 3], 5),
    s305_vals([2, 3], 7),
  ]
  for dim in 0..<3 {
    s305_compare_stack("stack [2,3] dim\{dim}", mats, [2, 3], dim)
  }
  s305_compare_stack("stack [2,3] dim-1", mats, [2, 3], -1)
  s305_compare_stack("stack [2,3] dim-2", mats, [2, 3], -2)
  // rank 3, including a size-1 axis
  let cubes : Array[Array[Double]] = [
    s305_vals([2, 1, 3], 3),
    s305_vals([2, 1, 3], 5),
  ]
  for dim in 0..<4 {
    s305_compare_stack("stack [2,1,3] dim\{dim}", cubes, [2, 1, 3], dim)
  }
  s305_compare_stack("stack [2,1,3] dim-1", cubes, [2, 1, 3], -1)
  // single tensor
  s305_compare_stack("stack single [4]", [[1.0, 2.0, 3.0, 4.0]], [4], 0)
  s305_compare_stack("stack single [4] dim1", [[1.0, 2.0, 3.0, 4.0]], [4], 1)
  // empty extents: output has zero elements on either side of the new axis
  s305_compare_stack("stack [0] dim0", [[], []], [0], 0)
  s305_compare_stack("stack [0] dim1", [[], []], [0], 1)
  s305_compare_stack("stack [2,0] dim1", [[], []], [2, 0], 1)
  s305_compare_stack("stack [0,3] dim0", [[], []], [0, 3], 0)
  // refusals
  s305_expect_error("stack empty", "stack expects at least one tensor", fn() raise @core.TorchError {
    ignore(stack([], dim=0))
  })
  s305_expect_error("stack ranks", "stack requires equal ranks", fn() raise @core.TorchError {
    let a = @tensor.zeros([2])
    let b = @tensor.zeros([2, 1])
    ignore(stack([a, b], dim=0))
  })
  s305_expect_error("stack shape", "expected [2, 3]", fn() raise @core.TorchError {
    let a = @tensor.zeros([2, 3])
    let b = @tensor.zeros([3, 2])
    ignore(stack([a, b], dim=0))
  })
  s305_expect_error("stack dtype", "stack requires equal dtypes", fn() raise @core.TorchError {
    let a = @tensor.zeros([2, 3])
    let b = @tensor.zeros([2, 3], dtype=@core.F64)
    ignore(stack([a, b], dim=0))
  })
}

///|
test "s305 index_select forward, backward and refusals match the division route" {
  // rank 1: out of order, duplicates and a negative index
  s305_compare_index_select(
    "index_select [5] dim0",
    s305_vals([5], 3),
    [5],
    0,
    [4, 0, 2, 2, -1],
  )
  // rank 2: both axes and negative dim
  let m = [3, 4]
  s305_compare_index_select("index_select [3,4] dim0", s305_vals(m, 5), m, 0, [
    2, 0, 2,
  ])
  s305_compare_index_select("index_select [3,4] dim1", s305_vals(m, 5), m, 1, [
    3, 1, -1, 0,
  ])
  s305_compare_index_select(
    "index_select [3,4] dim-1",
    s305_vals(m, 5),
    m,
    -1,
    [0],
  )
  s305_compare_index_select(
    "index_select [3,4] dim-2",
    s305_vals(m, 5),
    m,
    -2,
    [1, 1, 0],
  )
  // rank 3 and rank 4, including the leading and middle axes
  let c = [2, 3, 4]
  s305_compare_index_select(
    "index_select [2,3,4] dim0",
    s305_vals(c, 3),
    c,
    0,
    [1, 1],
  )
  s305_compare_index_select(
    "index_select [2,3,4] dim1",
    s305_vals(c, 3),
    c,
    1,
    [2, 0],
  )
  s305_compare_index_select(
    "index_select [2,3,4] dim2",
    s305_vals(c, 3),
    c,
    2,
    [3, 0, -2],
  )
  let q = [2, 2, 2, 2]
  s305_compare_index_select(
    "index_select [2,2,2,2] dim2",
    s305_vals(q, 7),
    q,
    2,
    [1],
  )
  // empty index list and zero-extent inputs: output is empty, no index read
  s305_compare_index_select(
    "index_select empty idx dim0",
    s305_vals(m, 5),
    m,
    0,
    [],
  )
  s305_compare_index_select(
    "index_select empty idx dim1",
    s305_vals(m, 5),
    m,
    1,
    [],
  )
  s305_compare_index_select("index_select [2,0] dim0", [], [2, 0], 0, [1])
  s305_compare_index_select("index_select [0,3] dim0", [], [0, 3], 0, [])
  // refusals quote the caller's own number
  s305_expect_error(
    "index_select scalar",
    "index_select needs at least one axis",
    fn() raise @core.TorchError {
      ignore(index_select(@tensor.Tensor::from_data([1.0], []), 0, [0]))
    },
  )
  s305_expect_error(
    "index_select positive out of range",
    "index_select index 4 outside [0, 3) on axis 0",
    fn() raise @core.TorchError {
      ignore(index_select(@tensor.zeros([3, 2]), 0, [1, 4]))
    },
  )
  s305_expect_error(
    "index_select negative out of range",
    "index_select index -4 outside [0, 3) on axis 1",
    fn() raise @core.TorchError {
      ignore(index_select(@tensor.zeros([2, 3]), 1, [-4]))
    },
  )
}

///|
test "s305 topk indices match the division route" {
  let v5 = [3.0, 1.0, 3.0, 0.5, 2.0]
  s305_compare_topk("topk [5] k1", v5, [5], 1, -1, true)
  s305_compare_topk("topk [5] k3", v5, [5], 3, 0, true)
  s305_compare_topk("topk [5] k5", v5, [5], 5, 0, true)
  s305_compare_topk("topk [5] smallest k2", v5, [5], 2, 0, false)
  // rank 2: both dims, negative dim, k = 1 and k = size
  let m = [3, 4]
  let vm = s305_vals(m, 7)
  s305_compare_topk("topk [3,4] dim1 k2", vm, m, 2, 1, true)
  s305_compare_topk("topk [3,4] dim0 k2", vm, m, 2, 0, true)
  s305_compare_topk("topk [3,4] dim-1 k1", vm, m, 1, -1, true)
  s305_compare_topk("topk [3,4] dim1 k4", vm, m, 4, 1, true)
  s305_compare_topk("topk [3,4] dim0 k3 small", vm, m, 3, 0, false)
  // rank 3 and rank 4, middle axis and negative dims
  let c = [2, 3, 4]
  let vc = s305_vals(c, 5)
  s305_compare_topk("topk [2,3,4] dim1 k2", vc, c, 2, 1, true)
  s305_compare_topk("topk [2,3,4] dim0 k1", vc, c, 1, 0, true)
  s305_compare_topk("topk [2,3,4] dim-2 k3", vc, c, 3, -2, true)
  s305_compare_topk("topk [2,3,4] dim2 k4", vc, c, 4, 2, true)
  let q = [2, 2, 2, 2]
  s305_compare_topk("topk [2,2,2,2] dim2 k1", s305_vals(q, 3), q, 1, 2, true)
  s305_compare_topk("topk [2,2,2,2] dim-4 k2", s305_vals(q, 3), q, 2, -4, false)
  // ties and NaN keep the same index verdict as `sort`
  let ties = [2.0, 2.0, 2.0, 1.0, 3.0, 3.0]
  s305_compare_topk("topk ties largest", ties, [2, 3], 2, 1, true)
  s305_compare_topk("topk ties smallest", ties, [2, 3], 2, -1, false)
  let nans = [1.0, 0.0 / 0.0, 3.0, 0.0 / 0.0]
  s305_compare_topk("topk nan largest", nans, [2, 2], 2, 1, true)
  s305_compare_topk("topk nan smallest", nans, [2, 2], 2, 1, false)
  // zero-extent outer axis: empty output, no index read
  s305_compare_topk("topk [0,3] dim1 k2", [], [0, 3], 2, 1, true)
  // refusals unchanged
  s305_expect_error("topk scalar", "topk needs at least one axis", fn() raise @core.TorchError {
    ignore(topk(@tensor.Tensor::from_data([1.0], []), 1))
  })
  s305_expect_error("topk k0", "topk k=0 out of range for size 3", fn() raise @core.TorchError {
    ignore(topk(@tensor.zeros([3]), 0))
  })
  s305_expect_error("topk k too big", "topk k=4 out of range for size 3", fn() raise @core.TorchError {
    ignore(topk(@tensor.zeros([3]), 4))
  })
}

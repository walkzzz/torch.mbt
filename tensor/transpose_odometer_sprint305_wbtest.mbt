///|
/// S305: `tensor/view.mbt::permute_data`'s non-rank-2 fallback (behind
/// `Tensor::transpose`) used to recompute `flat / out_strides[d] % out_shape[d]`
/// for every axis of every element, in both the forward copy and the backward
/// transpose. It now walks the swapped view as a coordinate odometer over
/// `view_strides[d] = in_strides[swap(d)]`. This file pins forward values,
/// shape and gradients against a copy of the pre-0.1.460 division route.

///|
/// Pre-0.1.460 `permute_data`: per-axis divisions for every flat index.
fn s305_old_permute_data(
  data : Array[Double],
  shape : Array[Int32],
  d0 : Int32,
  d1 : Int32,
) -> Array[Double] {
  let rank = shape.length()
  let out_shape = shape.copy()
  out_shape[d0] = shape[d1]
  out_shape[d1] = shape[d0]
  let out_strides = @core.contiguous_strides(out_shape)
  let in_strides = @core.contiguous_strides(shape)
  let n = data.length()
  let out = Array::make(n, 0.0)
  let mut flat = 0
  while flat < n {
    let mut src = 0
    let mut d = 0
    while d < rank {
      let dim = if d == d0 { d1 } else if d == d1 { d0 } else { d }
      let coord = flat / out_strides[d] % out_shape[d]
      src = src + coord * in_strides[dim]
      d = d + 1
    }
    out[flat] = data[src]
    flat = flat + 1
  }
  out
}

///|
/// Pre-0.1.460 `Tensor::transpose`, built on `s305_old_permute_data`.
fn s305_old_transpose(
  t : Tensor,
  d0 : Int32,
  d1 : Int32,
) -> Tensor raise @core.TorchError {
  let a0 = resolve_axis(d0, t.rank())
  let a1 = resolve_axis(d1, t.rank())
  if a0 < 0 || a0 >= t.rank() || a1 < 0 || a1 >= t.rank() {
    raise @core.InvalidArgument("transpose dimension out of range")
  }
  let out_shape = t.shape.copy()
  out_shape[a0] = t.shape[a1]
  out_shape[a1] = t.shape[a0]
  tracked_output(
    s305_old_permute_data(t.data, t.shape, a0, a1),
    out_shape,
    t.dtype,
    t.device,
    [t],
    fn(g) { acc_grad(t, s305_old_permute_data(g, out_shape, a0, a1)) },
  )
}

///|
fn s305_vals(shape : Array[Int32], seed : Int32) -> Array[Double] {
  let mut n = 1
  for d in shape {
    n = n * d
  }
  Array::makei(n, i => (((i * seed + 17) % 31).to_double() - 15.0) * 0.125)
}

///|
fn s305_compare_transpose(
  name : String,
  data : Array[Double],
  shape : Array[Int32],
  d0 : Int32,
  d1 : Int32,
) -> Unit raise {
  let old_leaf = Tensor::from_data(data, shape, requires_grad=true)
  let new_leaf = Tensor::from_data(data, shape, requires_grad=true)
  let old_out = s305_old_transpose(old_leaf, d0, d1)
  let new_out = new_leaf.transpose(d0, d1)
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
      (((i * 53 + 11) % 19).to_double() - 9.0) * 0.25
    })
    let seed = Tensor::from_data(seed_vals, old_out.shape)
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
test "s305 transpose forward and backward match the division route" {
  // rank 1: swapping an axis with itself is a copy
  s305_compare_transpose("transpose [5] (0,0)", s305_vals([5], 3), [5], 0, 0)
  // rank 2: blocked materialisation must agree with the division route too
  s305_compare_transpose(
    "transpose [3,2] (0,1)",
    s305_vals([3, 2], 3),
    [3, 2],
    0,
    1,
  )
  s305_compare_transpose(
    "transpose [3,2] (1,0)",
    s305_vals([3, 2], 5),
    [3, 2],
    1,
    0,
  )
  s305_compare_transpose(
    "transpose [3,2] (-1,-2)",
    s305_vals([3, 2], 5),
    [3, 2],
    -1,
    -2,
  )
  // rank 3: every swap pair, including a size-1 trailing axis
  let c = [2, 3, 4]
  s305_compare_transpose("transpose [2,3,4] (0,1)", s305_vals(c, 3), c, 0, 1)
  s305_compare_transpose("transpose [2,3,4] (1,2)", s305_vals(c, 3), c, 1, 2)
  s305_compare_transpose("transpose [2,3,4] (0,2)", s305_vals(c, 5), c, 0, 2)
  s305_compare_transpose("transpose [2,3,4] (2,0)", s305_vals(c, 5), c, 2, 0)
  s305_compare_transpose("transpose [2,3,4] (-1,0)", s305_vals(c, 5), c, -1, 0)
  s305_compare_transpose(
    "transpose [2,3,4] (-2,-1)",
    s305_vals(c, 5),
    c,
    -2,
    -1,
  )
  let c1 = [2, 1, 3]
  s305_compare_transpose("transpose [2,1,3] (1,2)", s305_vals(c1, 3), c1, 1, 2)
  // rank 4 and rank 5
  let q = [2, 1, 3, 2]
  s305_compare_transpose("transpose rank4 (0,3)", s305_vals(q, 3), q, 0, 3)
  s305_compare_transpose("transpose rank4 (1,2)", s305_vals(q, 3), q, 1, 2)
  s305_compare_transpose("transpose rank4 (-1,-2)", s305_vals(q, 7), q, -1, -2)
  let p5 = [2, 2, 2, 2, 2]
  s305_compare_transpose("transpose rank5 (0,4)", s305_vals(p5, 3), p5, 0, 4)
  s305_compare_transpose("transpose rank5 (2,1)", s305_vals(p5, 3), p5, 2, 1)
  // empty dimensions
  s305_compare_transpose("transpose [2,0,3] (0,2)", [], [2, 0, 3], 0, 2)
  s305_compare_transpose("transpose [0,3] (1,0)", [], [0, 3], 1, 0)
}

///|
test "s305 transpose refusals keep their wording" {
  let scalar = Tensor::from_data([1.0], [])
  let mut got = ""
  ignore(scalar.transpose(0, 0)) catch {
    e => got = e.to_str()
  }
  if !got.contains("transpose dimension out of range") {
    fail("transpose scalar: got «\{got}»")
  }
  let m = Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  got = ""
  ignore(m.transpose(0, 2)) catch {
    e => got = e.to_str()
  }
  if !got.contains("transpose dimension out of range") {
    fail("transpose bad axis: got «\{got}»")
  }
}

///|
/// Executability audit: every `OpKind` in the vocabulary gets a one-node graph
/// and is actually run.
///
/// This exists because a declared arity that disagrees with what `execute` reads
/// is invisible until the node runs -- `Linear` and `LayerNorm` both shipped
/// that way, where the operator claimed one operand and `execute` indexed a
/// third. Shape inference cannot catch it either: the graph is well formed, the
/// failure is at execution. So the rule is: adding an `OpKind` means adding a
/// case here.
/// Shape inference, the declared shape and the shape a kernel actually produces
/// are three separate statements about the same node, and only agreement makes
/// them right. Every case below goes through this check, so a case whose
/// hand-written shape has drifted from the operator's rule fails here instead of
/// asserting on an output that merely has the right rank.
fn agree(
  op : OpKind,
  declared : Array[Int32],
  inferred : Array[Int32],
  produced : @tensor.Tensor,
) -> Unit raise {
  let tag = op.to_str()
  let derived = @core.shape_to_str(inferred)
  // Asserted through `assert_eq` so the failure message names both sides.
  assert_eq("\{tag} \{derived}", "\{tag} \{@core.shape_to_str(declared)}")
  assert_eq("\{tag} \{derived}", "\{tag} \{@core.shape_to_str(produced.shape)}")
  let mut expected = 1
  for d in inferred {
    expected = expected * d
  }
  assert_eq("\{tag} \{expected}", "\{tag} \{produced.numel()}")
}

///|
fn run_single(
  op : OpKind,
  x : @tensor.Tensor,
  shape : Array[Int32],
  attrs~ : Array[Double] = [],
) -> @tensor.Tensor raise {
  let inferred = op.infer_shape([x.shape], attrs)
  let g = Graph::new(1)
  let id = g.add_node(op, [0], shape, attrs~)
  g.set_outputs([id])
  // The graph must also survive the same verification a loaded document does.
  ignore(g.verify([x.shape]))
  let out = execute(g, [x])
  agree(op, shape, inferred, out[0])
  out[0]
}

///|
/// Runs `op` with several operands and returns the first output.
fn run_multi(
  op : OpKind,
  inputs : Array[@tensor.Tensor],
  shape : Array[Int32],
  attrs~ : Array[Double] = [],
) -> @tensor.Tensor raise {
  let shapes : Array[Array[Int32]] = []
  for t in inputs {
    shapes.push(t.shape)
  }
  let inferred = op.infer_shape(shapes, attrs)
  let g = Graph::new(inputs.length())
  let ids : Array[Int32] = []
  for i in 0..<inputs.length() {
    ids.push(i)
  }
  let id = g.add_node(op, ids, shape, attrs~)
  g.set_outputs([id])
  ignore(g.verify(shapes))
  let out = execute(g, inputs)
  agree(op, shape, inferred, out[0])
  out[0]
}

///|
/// `gather` is the second operator whose output shape is the *index* tensor's
/// shape rather than the data's, which is exactly the kind of rule that drifts.
test "gather reads by index and takes the index shape" {
  let data = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let idx = @tensor.Tensor::from_data(
    [0.0, 1.0, 1.0, 0.0],
    [2, 2],
    dtype=@core.I32,
  )
  let out = run_multi(Gather, [data, idx], [2, 2], attrs=[0.0])
  assert_true(out.get2(0, 0) == 1.0)
  assert_true(out.get2(0, 1) == 5.0)
  assert_true(out.get2(1, 0) == 4.0)
  assert_true(out.get2(1, 1) == 2.0)
  // A wider index along the gathered axis is legal; a wider index elsewhere is not.
  let narrow_out = run_multi(Gather, [data, idx], [2, 2], attrs=[1.0])
  assert_true(narrow_out.get2(0, 0) == 1.0)
  let too_wide = try {
    ignore(
      run_multi(
        Gather,
        [
          data,
          @tensor.Tensor::from_data(
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            [3, 2],
            dtype=@core.I32,
          ),
        ],
        [3, 2],
        attrs=[1.0],
      ),
    )
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(too_wide)
}

///|
/// `take_rows` is the rank-1 sibling of `gather`: the row list replaces the
/// leading axis, so rows taken from a `[4, 3]` table come back with the trailing
/// axis intact and in the requested order.
test "take_rows replaces the leading axis" {
  let table = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    [4, 3],
  )
  let rows = @tensor.Tensor::from_data([2.0, 0.0], [2], dtype=@core.I32)
  let out = run_multi(TakeRows, [table, rows], [2, 3])
  assert_true(out.shape == [2, 3])
  assert_true(out.get2(0, 0) == 7.0)
  assert_true(out.get2(0, 2) == 9.0)
  assert_true(out.get2(1, 0) == 1.0)
  // Repeated rows are legal and come back in the requested order.
  let twice = run_multi(
    TakeRows,
    [table, @tensor.Tensor::from_data([1.0, 1.0, 3.0], [3], dtype=@core.I32)],
    [3, 3],
  )
  assert_true(twice.get2(1, 1) == 5.0)
  assert_true(twice.get2(2, 2) == 12.0)
  // A rank-2 index tensor is rejected by the shape rule, not by the kernel.
  let bad_rank = try {
    ignore(
      run_multi(
        TakeRows,
        [table, @tensor.Tensor::from_data([0.0, 1.0], [1, 2], dtype=@core.I32)],
        [1, 3],
      ),
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad_rank)
  // A fractional index would silently truncate if it reached the kernel, so the
  // interpreter has to refuse it before any row is read.
  let fractional = try {
    ignore(
      run_multi(TakeRows, [table, @tensor.Tensor::from_data([1.5], [1])], [1, 3]),
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(fractional)
}

///|
test "unary operators execute" {
  let x = @tensor.Tensor::from_data([-1.0, 0.5, 2.0, -3.0, 1.0, 0.25], [2, 3])
  assert_true(run_single(Neg, x, [2, 3]).shape[1] == 3)
  assert_true(run_single(Relu, x, [2, 3]).shape[1] == 3)
  assert_true(run_single(Sigmoid, x, [2, 3]).shape[1] == 3)
  assert_true(run_single(Tanh, x, [2, 3]).shape[1] == 3)
  assert_true(run_single(Softmax, x, [2, 3], attrs=[1.0]).shape[1] == 3)
  // Sum reduces to a rank-0 scalar.
  assert_true(run_single(Sum, x, []).shape.length() == 0)
  // Global max/min/argmax are scalar reductions too.
  assert_true(run_single(Max, x, []).data[0] == 2.0)
  assert_true(run_single(Min, x, []).data[0] == -3.0)
  assert_true(run_single(ArgMax, x, []).data[0] == 2.0)
  assert_true(run_single(DimMean, x, [2], attrs=[1.0, 0.0]).shape[0] == 2)
  assert_true(run_single(DimSum, x, [2], attrs=[1.0, 0.0]).shape[0] == 2)
  assert_true(run_single(DimSum, x, [2, 1], attrs=[1.0, 1.0]).shape[1] == 1)
  let flat = run_single(Reshape, x, [6], attrs=[6.0])
  assert_true(flat.shape[0] == 6)
  let transposed = run_single(Transpose, x, [3, 2], attrs=[0.0, 1.0])
  assert_true(transposed.shape[0] == 3)
  assert_true(transposed.shape[1] == 2)
}

///|
test "binary operators execute" {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let b = @tensor.Tensor::from_data([1.0, 1.0, 1.0], [3])
  for op in [Add, Sub, Mul, Div] {
    let out = run_multi(op, [a, b], [2, 3])
    assert_true(out.shape[0] == 2)
    assert_true(out.shape[1] == 3)
  }
  // Embedding is binary in the IR: weight rows plus an index tensor.
  let ew = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])
  let ei = @tensor.Tensor::from_data([0.0, 2.0], [2])
  assert_true(run_multi(Embedding, [ew, ei], [2, 2]).shape[1] == 2)
  let w = @tensor.Tensor::from_data(
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    [3, 4],
  )
  let mm = run_multi(MatMul, [a, w], [2, 4])
  assert_true(mm.shape[0] == 2)
  assert_true(mm.shape[1] == 4)
}

///|
test "conv and pool execute" {
  let x = @tensor.Tensor::from_data(Array::make(16, 1.0), [1, 1, 4, 4])
  let w = @tensor.Tensor::from_data(Array::make(18, 1.0), [2, 1, 3, 3])
  let bias = @tensor.Tensor::from_data([0.5, -0.5], [2])
  let y = run_multi(Conv2d, [x, w, bias], [1, 2, 4, 4], attrs=[1.0, 1.0])
  assert_true(y.shape[1] == 2)
  assert_true(y.shape[2] == 4)
  // An interior window covers 9 ones; (0, 0, 1, 1) is flat index 5.
  assert_true((y.data[5] - 9.5).abs() < 1.0e-6)
  let p = run_single(MaxPool2d, x, [1, 1, 2, 2], attrs=[2.0, 2.0])
  assert_true(p.shape[2] == 2)
  assert_true((p.data[0] - 1.0).abs() < 1.0e-9)
}

///|
test "normalisation, linear and loss execute" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let gamma = @tensor.Tensor::from_data([1.0, 1.0, 1.0], [3])
  let beta = @tensor.Tensor::from_data([0.0, 0.0, 0.0], [3])
  let ln = run_multi(LayerNorm, [x, gamma, beta], [2, 3], attrs=[1.0e-5])
  // Each row is normalised to zero mean and unit variance.
  let row0_mean = (ln.data[0] + ln.data[1] + ln.data[2]) / 3.0
  assert_true(row0_mean.abs() < 1.0e-6)
  // `batch_norm` is NCHW-only, so it gets a 4-D input and a 2-channel affine.
  let x4 = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [
    1, 2, 2, 2,
  ])
  let g2 = @tensor.Tensor::from_data([1.0, 1.0], [2])
  let b2 = @tensor.Tensor::from_data([0.0, 0.0], [2])
  let bn = run_multi(BatchNorm, [x4, g2, b2], [1, 2, 2, 2], attrs=[1.0e-5])
  assert_true(bn.shape[0] == 1)
  assert_true(bn.shape[1] == 2)
  let w = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [3, 2])
  let b = @tensor.Tensor::from_data([0.0, 0.0], [2])
  let lin = run_multi(Linear, [x, w, b], [2, 2])
  assert_true(lin.shape[1] == 2)
  let logits = @tensor.Tensor::from_data([2.0, 0.0, 0.0, 0.0, 2.0, 0.0], [2, 3])
  let target = @tensor.Tensor::from_data([0.0, 1.0], [2])
  let loss = run_multi(CrossEntropy, [logits, target], [])
  assert_true(loss.shape.length() == 0)
  assert_true(loss.data[0] > 0.0)
}

///|
test "index and pooling operators execute" {
  let x = @tensor.Tensor::from_data([-2.0, -0.5, 0.5, 3.0], [2, 2])
  let c = run_single(Clamp, x, [2, 2], attrs=[-1.0, 1.0])
  assert_true(c.data[0] == -1.0)
  assert_true(c.data[3] == 1.0)
  // `permute` with dims [1, 0] transposes the 2x2 matrix.
  let p = run_single(Permute, x, [2, 2], attrs=[1.0, 0.0])
  assert_true(p.data[1] == 0.5)
  assert_true(p.data[2] == -0.5)
  let n = run_single(Narrow, x, [2, 1], attrs=[1.0, 1.0, 1.0])
  assert_true(n.data[0] == -0.5)
  assert_true(n.data[1] == 3.0)
  let y = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let s = run_multi(Stack, [x, y], [2, 2, 2], attrs=[0.0])
  assert_true(s.shape[0] == 2)
  assert_true(s.data[4] == 1.0)
  let img = @tensor.Tensor::from_data(Array::make(16, 1.0), [1, 1, 4, 4])
  let a = run_single(AvgPool2d, img, [1, 1, 2, 2], attrs=[2.0, 2.0])
  assert_true(a.shape[2] == 2)
  assert_true((a.data[0] - 1.0).abs() < 1.0e-9)
}

///|
test "new operators reject malformed shapes at inference" {
  let g = Graph::new(1)
  let id = g.add_node(Clamp, [0], [2, 2], attrs=[-1.0, 1.0])
  g.set_outputs([id])
  let verified = g.verify([[2, 2]])
  assert_true(verified.length() == 2)
  // `permute` must name every axis exactly once.
  let bad = Graph::new(1)
  let perm = bad.add_node(Permute, [0], [2, 2], attrs=[0.0, 0.0])
  bad.set_outputs([perm])
  let rejected = try {
    ignore(bad.verify([[2, 2]]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
  // `narrow` may not run past the axis it slices.
  let over = Graph::new(1)
  let nar = over.add_node(Narrow, [0], [2, 2], attrs=[0.0, 1.0, 2.0])
  over.set_outputs([nar])
  let nar_rejected = try {
    ignore(over.verify([[2, 2]]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(nar_rejected)
  // `stack` requires two equal shapes.
  let mismatched = Graph::new(2)
  let st = mismatched.add_node(Stack, [0, 1], [2, 2, 2], attrs=[0.0])
  mismatched.set_outputs([st])
  let stack_rejected = try {
    ignore(mismatched.verify([[2, 2], [3, 2]]))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(stack_rejected)
}

///|
test "silu and concat execute in the graph" {
  let x = @tensor.Tensor::from_data([-2.0, 0.0, 1.0, 3.0], [2, 2])
  let s = run_single(Silu, x, [2, 2])
  assert_true(s.data[1] == 0.0)
  assert_true(s.data[2] > 0.7)
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @tensor.Tensor::from_data([5.0, 6.0], [1, 2])
  let c = run_multi(Concat, [a, b], [3, 2], attrs=[0.0])
  assert_true(c.shape[0] == 3)
  assert_true(c.data[4] == 5.0)
  // A rank mismatch is rejected during verification, not at the kernel.
  let bad = Graph::new(2)
  let node = bad.add_node(Concat, [0, 1], [4], attrs=[0.0])
  bad.set_outputs([node])
  let rejected = try {
    ignore(bad.verify([[2, 2], [4]]))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "pad executes in the IR and rejects a malformed pad list" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  // [left, right, top, bottom] then the fill value.
  let p = run_single(Pad, x, [2, 4], attrs=[1.0, 1.0, 0.0, 0.0, 7.0])
  assert_eq(p.shape, [2, 4])
  assert_eq(p.data[0], 7.0)
  assert_eq(p.data[1], 1.0)
  assert_eq(p.data[3], 7.0)
  // Two amounts and no fill value: the attribute count is not (even + 1).
  let g = Graph::new(1)
  let id = g.add_node(Pad, [0], [2, 4], attrs=[1.0, 1.0])
  g.set_outputs([id])
  let rejected = try {
    ignore(g.verify([[2, 2]]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
  // Naming more axes than the input has is rejected too.
  let wide = Graph::new(1)
  let wid = wide.add_node(Pad, [0], [2, 2], attrs=[
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
  ])
  wide.set_outputs([wid])
  let too_wide = try {
    ignore(wide.verify([[2, 2]]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(too_wide)
}

///|
test "topk executes in the IR and rejects an out-of-range k" {
  let x = @tensor.Tensor::from_data([1.0, 5.0, 3.0, 4.0, 2.0, 6.0], [2, 3])
  // k = 2, largest first.
  let top = run_single(TopK, x, [2, 2], attrs=[2.0, 1.0])
  assert_eq(top.shape, [2, 2])
  assert_eq(top.data, [5.0, 3.0, 6.0, 4.0])
  // The same k with largest = 0 gives the two smallest.
  let bottom = run_single(TopK, x, [2, 2], attrs=[2.0, 0.0])
  assert_eq(bottom.data, [1.0, 3.0, 2.0, 4.0])
  // k beyond the last axis cannot be inferred.
  let g = Graph::new(1)
  let id = g.add_node(TopK, [0], [2, 4], attrs=[4.0, 1.0])
  g.set_outputs([id])
  let rejected = try {
    ignore(g.verify([[2, 3]]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "ir select picks per element and broadcasts a scalar branch" {
  let condition = @tensor.Tensor::from_data([1.0, 0.0, 0.0, 1.0, 1.0, 0.0], [
    2, 3,
  ])
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let fill = @tensor.Tensor::from_data([-1.0], [1])
  let out = run_multi(Select, [condition, a, fill], [2, 3])
  assert_eq(out.shape, [2, 3])
  // A non-zero condition keeps `a`, a zero condition takes the broadcast scalar.
  assert_eq(out.data, [1.0, -1.0, -1.0, 4.0, 5.0, -1.0])
}

///|
test "ir select rejects branches that cannot broadcast" {
  let ok = Select.infer_shape([[2, 3], [2, 3], [1]], [])
  assert_eq(ok, [2, 3])
  let rejected = try {
    ignore(Select.infer_shape([[2, 3], [2, 4], [2, 3]], []))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "ir attention matches the eager kernel and rejects bad shapes" {
  let q = @tensor.randn([2, 3, 4], seed=11)
  let k = @tensor.randn([2, 5, 4], seed=12)
  let v = @tensor.randn([2, 5, 4], seed=13)
  let graph_out = run_multi(Sdpa, [q, k, v], [2, 3, 4])
  let eager = @ops.scaled_dot_product_attention(q, k, v)
  assert_eq(graph_out.shape, [2, 3, 4])
  assert_true(same_values(graph_out.data, eager.data))
  // The output has as many positions as the query and as many features as the
  // shared width: key positions must not leak into the result shape.
  assert_eq(Sdpa.infer_shape([[2, 3, 4], [2, 5, 4], [2, 5, 4]], []), [2, 3, 4])
  let feature_mismatch = try {
    ignore(Sdpa.infer_shape([[2, 3, 4], [2, 5, 6], [2, 5, 4]], []))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(feature_mismatch)
  let rank_mismatch = try {
    ignore(Sdpa.infer_shape([[3, 4], [5, 4], [5, 4]], []))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rank_mismatch)
}

///|
test "ir topk indices agree with the eager kernel and keep their dtype" {
  let x = @tensor.Tensor::from_data(
    [0.5, 3.0, -1.0, 2.0, 4.0, 0.25, 1.5, -0.5, 2.5, 0.75, 1.0, -2.0],
    [3, 4],
  )
  let out = run_multi(TopKIndex, [x], [3, 2], attrs=[2.0, 1.0])
  let eager = @ops.topk(x, 2)
  assert_eq(out.shape, [3, 2])
  // Indices must stay integers: execute rounds every float result to the target
  // dtype, and a recast index tensor would silently become f32.
  assert_eq(out.dtype.to_str(), "i32")
  for i, idx in eager.indices {
    assert_eq(out.data[i].to_int(), idx)
  }
  let smallest = run_multi(TopKIndex, [x], [3, 2], attrs=[2.0, 0.0])
  let eager_small = @ops.topk(x, 2, largest=false)
  for i, idx in eager_small.indices {
    assert_eq(smallest.data[i].to_int(), idx)
  }
  let rejected = try {
    ignore(TopKIndex.infer_shape([[3, 4]], [5.0]))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
/// G12（0.1.409）：`exp` / `log` / `abs` / `sqrt` / `masked_fill` / `repeat` 进 IR
///
/// 缺口清单 G12 的判据是「`OpKind` 40 < ops 62，每个新表示要配一条可执行用例 +
/// `ir/op_coverage_wbtest.mbt` 一条」。这里一次补六个——都是 decoder 图里躲不开的：
/// RoPE 要逐元素乘加、采样要 `log`、几何守卫要 `sqrt`，padding 要 `masked_fill`，
/// GQA 的 KV 扩头与 `repeat_interleave` 的平铺语义要 `repeat`。
///
/// 判据的重心是**图里算出来的数与 eager 逐位相同**：形状对、dtype 对、但换了内核
/// 的实现能通过 `agree()`，通不过这里的逐元素比。`repeat` 另有一条最容易错的东西——
/// 它是右对齐的平铺（`[a,b]` × `[2,1]` 得 `[a,b,a,b]`），不是 `interleave`。
test "s255 the six new operators execute and agree with the eager kernels" {
  // Positive input so `log` / `sqrt` stay finite; the negative slot is for `abs`.
  let x = @tensor.Tensor::from_data(
    [1.0, 4.0, 9.0, 0.25],
    [2, 2],
    dtype=@core.F64,
  )
  let signed = @tensor.Tensor::from_data(
    [-1.0, 4.0, -9.0, 0.25],
    [2, 2],
    dtype=@core.F64,
  )

  let expd = run_single(Exp, x, [2, 2])
  let exp_eager = @ops.exp(x)
  for i in 0..<4 {
    assert_eq(expd.data[i], exp_eager.data[i])
  }

  let logd = run_single(Log, x, [2, 2])
  let log_eager = @ops.log(x)
  for i in 0..<4 {
    assert_eq(logd.data[i], log_eager.data[i])
  }

  let sqrtd = run_single(Sqrt, x, [2, 2])
  let sqrt_eager = @ops.sqrt(x)
  for i in 0..<4 {
    assert_eq(sqrtd.data[i], sqrt_eager.data[i])
  }

  let absd = run_single(Abs, signed, [2, 2])
  let abs_eager = @ops.abs(signed)
  assert_eq(absd.data[0], 1.0)
  assert_eq(absd.data[2], 9.0)
  for i in 0..<4 {
    assert_eq(absd.data[i], abs_eager.data[i])
  }

  // masked_fill: the fill value travels as attr 0, the mask as operand 1.
  let mask = @tensor.Tensor::from_data(
    [0.0, 1.0, 0.0, 1.0],
    [2, 2],
    dtype=@core.BOOL,
  )
  let filled = run_multi(MaskedFill, [x, mask], [2, 2], attrs=[-7.0])
  let fill_eager = @ops.masked_fill(x, mask, value=-7.0)
  for i in 0..<4 {
    assert_eq(filled.data[i], fill_eager.data[i])
  }
  assert_eq(filled.data[1], -7.0)
  assert_eq(filled.data[3], -7.0)

  // repeat: row-major tiling. `[2,2]` x `[2,1]` is `[a,b,a,b]`, and the eager
  // kernel must agree element by element -- an interleave-shaped implementation
  // gives the right shape and the wrong order.
  let tiled = run_single(Repeat, x, [4, 2], attrs=[2.0, 1.0])
  let tiled_eager = @ops.repeat(x, [2, 1])
  assert_eq(tiled.shape, [4, 2])
  for i in 0..<8 {
    assert_eq(tiled.data[i], tiled_eager.data[i])
  }
  assert_eq(tiled.data[0], 1.0)
  assert_eq(tiled.data[4], 1.0)
  assert_eq(tiled.data[5], 4.0)

  // The shape rules that must refuse rather than produce a wrong-sized buffer.
  let short = try {
    ignore(Repeat.infer_shape([[2, 2]], [2.0]))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(short, "repeat needs at least 2 counts, got 1")
  let negative = try {
    ignore(Repeat.infer_shape([[2, 2]], [2.0, -1.0]))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  assert_eq(negative, "repeat count -1 is negative")
  // The third refusal: the product must be computed in Int64 before it is
  // written back, otherwise 65536 * 65536 wraps to 0 in Int32 and the axis
  // limit is read as a legal axis length.
  let overflow = try {
    ignore(Repeat.infer_shape([[65536, 65536]], [65536.0, 65536.0]))
    ""
  } catch {
    @core.InvalidArgument(m) => m
    _ => "unexpected"
  }
  let cap = @core.numel_cap()
  assert_eq(
    overflow,
    "repeat result needs \{(65536).to_int64() * (65536).to_int64()} elements on axis 0, above the \{cap} limit",
  )

  // masked_fill broadcasts its mask, and the inferred shape says so: with a
  // `[2,1]` data operand and a `[1,3]` mask the answer is `[2,3]`, not the data
  // operand's own shape -- that is the difference between broadcasting and
  // "return inputs[0]".
  assert_eq(MaskedFill.infer_shape([[2, 1], [1, 3]], []), [2, 3])
}

///|
/// Static shape inference for the graph IR.
///
/// `add_node` takes the output shape as an argument, because a hand-built graph
/// is often an experiment where the caller already knows what it expects. That
/// makes the shape a *claim*, so this module recomputes it from the input shapes
/// and the operator semantics, and `Graph::verify` compares the two. Catching a
/// transposed shape here is much cheaper than reading a wrong-but-plausible
/// result out of a kernel.
///
/// The rules mirror `ops` exactly, including the few places where the operator
/// is narrower than the elementwise case: `sum` and `cross_entropy` produce
/// rank-0 scalars, `linear` only needs the trailing dimension to match, and
/// broadcasting is right-aligned with size-1 stretching.

///|
/// Two shapes are equal when they have the same rank and dimensions.
fn shapes_equal(a : Array[Int32], b : Array[Int32]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i, d in a {
    if b[i] != d {
      return false
    }
  }
  true
}

///|
/// Right-aligned broadcast of two shapes, as `ops.add` performs it.
fn broadcast_shape(
  a : Array[Int32],
  b : Array[Int32],
) -> Array[Int32] raise @core.TorchError {
  let rank = if a.length() > b.length() { a.length() } else { b.length() }
  let out : Array[Int32] = Array::make(rank, 1)
  for i in 0..<rank {
    let da = if i < rank - a.length() { 1 } else { a[i - (rank - a.length())] }
    let db = if i < rank - b.length() { 1 } else { b[i - (rank - b.length())] }
    if da != db && da != 1 && db != 1 {
      raise @core.ShapeMismatch(
        "cannot broadcast \{@core.shape_to_str(a)} with \{@core.shape_to_str(b)}",
      )
    }
    // Kept in step with `@core.broadcast_shape`: `1` defers to the other side,
    // and `0` is a side, so `0` against `1` stays `0`. `ir/empty_broadcast_wbtest.mbt`
    // compares this copy against the core one over a table that includes the
    // empty cases, because two copies of one rule drift silently.
    out[i] = if da == 1 { db } else { da }
  }
  out
}

///|
/// Normalizes a possibly negative dimension against `rank`.
///
/// S205：轴值先过与执行侧同一道整数门（`attr_int`），`what` 由调用方给出，
/// 于是同一张坏图在 `infer_shapes` 与 `execute` 说出同一句话。
fn dim_of(
  attrs : Array[Double],
  index : Int32,
  fallback : Int32,
  rank : Int32,
  what : String,
) -> Int32 raise @core.TorchError {
  let raw = attr_int(attrs, index, fallback.to_double(), what)
  let d = if raw < 0 { raw + rank } else { raw }
  if d < 0 || d >= rank {
    raise @core.InvalidArgument(
      "dimension \{raw} out of range for rank \{rank}",
    )
  }
  d
}

///|
/// Output shape of `op` given the shapes of its inputs, using the same
/// attribute encoding as `exec`.
pub fn OpKind::infer_shape(
  self : OpKind,
  inputs : Array[Array[Int32]],
  attrs : Array[Double],
) -> Array[Int32] raise @core.TorchError {
  if inputs.length() != self.arity() {
    raise @core.InvalidArgument(
      "op \{self.to_str()} expects \{self.arity()} inputs, got \{inputs.length()}",
    )
  }
  match self {
    Add | Sub | Mul | Div => broadcast_shape(inputs[0], inputs[1])
    Select => broadcast_shape(broadcast_shape(inputs[0], inputs[1]), inputs[2])
    Sdpa => {
      let q = inputs[0]
      let k = inputs[1]
      let v = inputs[2]
      if q.length() != 3 || k.length() != 3 || v.length() != 3 {
        raise @core.InvalidArgument(
          "scaled_dot_product_attention expects [B, T, D] operands",
        )
      }
      if k[0] != q[0] || v[0] != q[0] {
        raise @core.ShapeMismatch("attention batch sizes differ")
      }
      if k[2] != q[2] || v[2] != q[2] {
        raise @core.ShapeMismatch(
          "attention feature widths differ: \{q[2]} vs \{k[2]}",
        )
      }
      if v[1] != k[1] {
        raise @core.ShapeMismatch(
          "attention value rows \{v[1]} must match key rows \{k[1]}",
        )
      }
      q
    }
    Neg | Relu | Sigmoid | Tanh => inputs[0]
    Softmax => inputs[0]
    Einsum => einsum_infer_shape(attrs, inputs[0], inputs[1])
    MatMul => {
      let a = inputs[0]
      let b = inputs[1]
      if a.length() != 2 || b.length() != 2 {
        raise @core.InvalidArgument("matmul expects two rank-2 inputs")
      }
      if a[1] != b[0] {
        raise @core.ShapeMismatch("matmul contraction \{a[1]} != \{b[0]}")
      }
      [a[0], b[1]]
    }
    Gather => {
      let data = inputs[0]
      let index = inputs[1]
      if data.length() != index.length() {
        raise @core.InvalidArgument(
          "gather index rank \{index.length()} must equal data rank \{data.length()}",
        )
      }
      let d = dim_of(attrs, 0, 0, data.length(), "gather dim")
      for k in 0..<data.length() {
        if k != d && index[k] > data[k] {
          raise @core.ShapeMismatch(
            "gather index axis \{k} is \{index[k]}, wider than the data's \{data[k]}",
          )
        }
      }
      index
    }
    TakeRows => {
      let data = inputs[0]
      let index = inputs[1]
      if data.length() == 0 {
        raise @core.InvalidArgument("take_rows needs at least one axis")
      }
      if index.length() != 1 {
        raise @core.InvalidArgument(
          "take_rows expects a rank-1 index tensor, got rank \{index.length()}",
        )
      }
      // The row list replaces the leading axis; everything behind it is kept.
      let out : Array[Int32] = [index[0]]
      for k in 1..<data.length() {
        out.push(data[k])
      }
      out
    }
    IndexSelect => {
      let data = inputs[0]
      let index = inputs[1]
      if data.length() == 0 {
        raise @core.InvalidArgument("index_select needs at least one axis")
      }
      if index.length() != 1 {
        raise @core.InvalidArgument(
          "index_select expects a rank-1 index tensor, got rank \{index.length()}",
        )
      }
      // The slice count is the index length; every other axis is kept verbatim.
      // The index *values* are not checked here and cannot be: shape inference
      // sees shapes, not data. `-1` is legal (resolved against the axis length at
      // execution), so `[n]` on an axis of `n` is legal, and only execution can
      // tell an out-of-range value from a good one.
      let d = dim_of(attrs, 0, 0, data.length(), "index_select dim")
      let out = data.copy()
      out[d] = index[0]
      out
    }
    Sum | Max | Min | ArgMax => []
    Cumsum => {
      let shape = inputs[0]
      if shape.length() == 0 {
        raise @core.InvalidArgument("cumsum needs at least one axis")
      }
      // The scan keeps every axis: `cumsum` is order-defined but not
      // shape-defined, so the only thing to check here is that the named axis
      // exists. `keepdim` does not apply — nothing is removed.
      ignore(dim_of(attrs, 0, -1, shape.length(), "cumsum dim"))
      shape.copy()
    }
    OneHot => {
      let shape = inputs[0]
      // The class axis is appended, so the output is always one rank above the
      // input. `num_classes` comes from the attributes because that is the only
      // place it can come from: the input carries indices, not the vocabulary.
      let num_classes = attr_int(attrs, 0, 1.0, "one_hot num_classes")
      if num_classes < 1 {
        raise @core.InvalidArgument(
          "one_hot needs a positive num_classes, got \{num_classes}",
        )
      }
      let out = shape.copy()
      out.push(num_classes)
      out
    }
    DimMean | DimSum => {
      let shape = inputs[0]
      // `what` 与执行侧逐字相同：同一条判据在两处各报一句不同的话，等于让读报错的人
      // 学两套词汇（S205）。
      let what = match self {
        DimMean => "mean_dim dim"
        _ => "sum_dim dim"
      }
      let d = dim_of(attrs, 0, -1, shape.length(), what)
      let keepdim = attr(attrs, 1, 0.0) != 0.0
      let out : Array[Int32] = []
      for i, dim in shape {
        if i == d {
          if keepdim {
            out.push(1)
          }
        } else {
          out.push(dim)
        }
      }
      out
    }
    Reshape => {
      let out : Array[Int32] = []
      for v in attrs {
        let d = int_attr_value(v, "reshape target")
        if d < 0 {
          raise @core.InvalidArgument("reshape target must be non-negative")
        }
        out.push(d)
      }
      // Reshape may not invent or drop elements: [2, 3] -> [3, 3] must fail here
      // rather than at the kernel, where the data array would simply be copied.
      let want = @core.numel(out)
      let have = @core.numel(inputs[0])
      if want != have {
        raise @core.ShapeMismatch(
          "reshape target \{@core.shape_to_str(out)} has \{want} elements, input has \{have}",
        )
      }
      out
    }
    Transpose => {
      let shape = inputs[0]
      let d0 = dim_of(attrs, 0, 0, shape.length(), "transpose dim0")
      let d1 = dim_of(attrs, 1, 1, shape.length(), "transpose dim1")
      let out : Array[Int32] = []
      for i, dim in shape {
        if i == d0 {
          out.push(shape[d1])
        } else if i == d1 {
          out.push(shape[d0])
        } else {
          out.push(dim)
        }
      }
      out
    }
    Conv2d => {
      let x = inputs[0]
      let w = inputs[1]
      if x.length() != 4 || w.length() != 4 {
        raise @core.InvalidArgument("conv2d expects NCHW input and OIHW weight")
      }
      if x[1] != w[1] {
        raise @core.ShapeMismatch("conv2d channel mismatch: \{x[1]} vs \{w[1]}")
      }
      let stride = attr_int(attrs, 0, 1.0, "conv2d stride")
      let padding = attr_int(attrs, 1, 0.0, "conv2d padding")
      if stride < 1 {
        raise @core.InvalidArgument("conv2d stride must be positive")
      }
      // S207：这一段必须与 `ops/conv.mbt` 逐字同义。此前这里少了「负 padding」这条判据，
      // 而且算术全在 `Int32` 里：`padding = -1` 让装载校验放行（`oh = 2`）、执行才拒；
      // `padding = 2^30` 让 `x[2] + 2 * padding` 回绕成负数，报成「window larger」，
      // 而真实原因是输出元素数装不下。同一个参数在两条路上得到两个结论。
      if padding < 0 {
        raise @core.InvalidArgument("conv2d padding must not be negative")
      }
      let padded_h = x[2].to_int64() + 2L * padding.to_int64()
      let padded_w = x[3].to_int64() + 2L * padding.to_int64()
      if w[2].to_int64() > padded_h || w[3].to_int64() > padded_w {
        raise @core.InvalidArgument("conv2d kernel larger than padded input")
      }
      let out_h64 = (padded_h - w[2].to_int64()) / stride.to_int64() + 1L
      let out_w64 = (padded_w - w[3].to_int64()) / stride.to_int64() + 1L
      // 逐步乘、越限即停，与 `ops/conv.mbt` 同形：`out_h64` 自己可达 `2^33`，
      // 连乘会在 `Int64` 里回绕成负数，而回绕后的 `> cap` 是假。
      let mut total : Int64 = 1
      for d in [x[0].to_int64(), w[0].to_int64(), out_h64, out_w64] {
        if d > @core.numel_cap() || total > @core.numel_cap() {
          total = if d > total { d } else { total }
          break
        }
        total = total * d
      }
      if total > @core.numel_cap() {
        raise @core.InvalidArgument(
          "conv2d output needs \{total} elements, above the \{@core.numel_cap()} limit",
        )
      }
      [x[0], w[0], out_h64.to_int(), out_w64.to_int()]
    }
    MaxPool2d => {
      let x = inputs[0]
      if x.length() != 4 {
        raise @core.InvalidArgument("max_pool2d expects an NCHW input")
      }
      let k = attr_int(attrs, 0, 2.0, "max_pool2d kernel")
      let raw_stride = attr_int(attrs, 1, 0.0, "max_pool2d stride")
      let stride = if raw_stride <= 0 { k } else { raw_stride }
      if k < 1 || stride < 1 {
        raise @core.InvalidArgument("max_pool2d kernel and stride must be >= 1")
      }
      // Checked before the division, as `ops.max_pool2d` and `avg_pool2d` do: the
      // integer divide truncates toward zero, so a window that overhangs by less
      // than `stride` would otherwise infer `out = 1` and load a graph that fails
      // at execution instead of at load.
      if k > x[2] || k > x[3] {
        raise @core.ShapeMismatch("max_pool2d window larger than input")
      }
      // S185: 下面原来还有第二道 `oh < 1 || ow < 1`，报同一句话。它恒假——上一句已保证
      // `k <= x[2]` 且 `k <= x[3]`，`stride >= 1`（247 行判过），整除商非负 ⇒ `oh >= 1`。
      // 这是 S182 在 `ops/` 侧删过的同一处守卫的第三份拷贝：抄注释时把守卫也抄来了。
      let oh = (x[2] - k) / stride + 1
      let ow = (x[3] - k) / stride + 1
      [x[0], x[1], oh, ow]
    }
    LayerNorm | BatchNorm => inputs[0]
    Embedding => {
      let weight = inputs[0]
      let indices = inputs[1]
      if weight.length() != 2 {
        raise @core.InvalidArgument(
          "embedding weight must be [num_embeddings, dim], got rank \{weight.length()}",
        )
      }
      let out : Array[Int32] = []
      for d in indices {
        out.push(d)
      }
      out.push(weight[1])
      out
    }
    Linear => {
      // `ops.linear` is `matmul(x, w) + b`, so the IR weight is `[in, out]` --
      // the transpose of the `nn.Linear` parameter layout.
      let x = inputs[0]
      let w = inputs[1]
      if x.length() == 0 || w.length() != 2 {
        raise @core.InvalidArgument("linear expects [..., in] and [in, out]")
      }
      if x[x.length() - 1] != w[0] {
        raise @core.ShapeMismatch(
          "linear input feature \{x[x.length() - 1]} != weight rows \{w[0]}",
        )
      }
      let out : Array[Int32] = []
      for i, dim in x {
        if i == x.length() - 1 {
          out.push(w[1])
        } else {
          out.push(dim)
        }
      }
      out
    }
    CrossEntropy => []
    Clamp => inputs[0]
    Permute => {
      let shape = inputs[0]
      let rank = shape.length()
      if attrs.length() != rank {
        raise @core.InvalidArgument(
          "permute expects \{rank} dims, got \{attrs.length()}",
        )
      }
      let out : Array[Int32] = []
      let seen = Array::make(rank, false)
      for i in 0..<rank {
        let raw = int_attr_value(attrs[i], "permute dim")
        let d = if raw < 0 { raw + rank } else { raw }
        if d < 0 || d >= rank {
          raise @core.InvalidArgument(
            "permute dim \{raw} out of range for rank \{rank}",
          )
        }
        if seen[d] {
          raise @core.InvalidArgument("permute dims must be unique")
        }
        seen[d] = true
        out.push(shape[d])
      }
      out
    }
    Narrow => {
      let shape = inputs[0]
      let d = dim_of(attrs, 0, 0, shape.length(), "narrow dim")
      let start = attr_int(attrs, 1, 0.0, "narrow start")
      let length = attr_int(attrs, 2, 1.0, "narrow length")
      // S209: 上界原本是 `start + length` 的 `Int32` 加法。`start = 2^31 - 1`、`length = 1`
      // 时它是 `2^31`，回绕成 `-2^31`，判据通过——两侧（这里与 `ops/index.mbt`）抄的是同一句，
      // 于是**一起**放行，执行侧接着拿 `start` 去索引，越界读是 panic 而不是 `TorchError`。
      // 加法抬到 `Int64`，消息里的上界随之也是真值（`2147483648`，不是负数）。
      let end = start.to_int64() + length.to_int64()
      if start < 0 || length < 0 || end > shape[d].to_int64() {
        raise @core.InvalidArgument(
          "narrow [\{start}, \{end}) out of range for size \{shape[d]}",
        )
      }
      let out : Array[Int32] = []
      for i, dim in shape {
        if i == d {
          out.push(length)
        } else {
          out.push(dim)
        }
      }
      out
    }
    Stack => {
      let a = inputs[0]
      let b = inputs[1]
      if !shapes_equal(a, b) {
        raise @core.ShapeMismatch(
          "stack requires equal shapes, got \{@core.shape_to_str(a)} and \{@core.shape_to_str(b)}",
        )
      }
      let d = dim_of(attrs, 0, 0, a.length() + 1, "stack dim")
      let out : Array[Int32] = []
      let mut pos = 0
      for k in 0..<(a.length() + 1) {
        if k == d {
          out.push(2)
        } else {
          out.push(a[pos])
          pos = pos + 1
        }
      }
      out
    }
    Silu => inputs[0]
    Concat => {
      let a = inputs[0]
      let b = inputs[1]
      if a.length() != b.length() {
        raise @core.ShapeMismatch(
          "concat requires equal ranks, got \{a.length()} and \{b.length()}",
        )
      }
      let d = dim_of(attrs, 0, 0, a.length(), "concat dim")
      let out : Array[Int32] = []
      for i, dim in a {
        if i == d {
          out.push(dim + b[i])
        } else {
          if dim != b[i] {
            raise @core.ShapeMismatch(
              "concat axis \{i} differs: \{dim} vs \{b[i]}",
            )
          }
          out.push(dim)
        }
      }
      out
    }
    Pad => {
      let shape = inputs[0]
      if attrs.length() < 1 || (attrs.length() - 1) % 2 != 0 {
        raise @core.InvalidArgument(
          "pad expects an even number of amounts plus a fill value",
        )
      }
      let pairs = (attrs.length() - 1) / 2
      if pairs > shape.length() {
        raise @core.InvalidArgument(
          "pad names \{pairs} axes but the input has rank \{shape.length()}",
        )
      }
      let out = shape.copy()
      let mut axis = shape.length() - 1
      let mut i = 0
      while i < pairs {
        let left = int_attr_value(attrs[i * 2], "pad width")
        let right = int_attr_value(attrs[i * 2 + 1], "pad width")
        if left < 0 || right < 0 {
          raise @core.InvalidArgument("pad amounts must be non-negative")
        }
        // S208: 这一行原来是 `out[axis] + left + right`，全在 `Int32` 里——
        // 与 `ops/pad.mbt` 的 S156 修法不同步。`pad([1,1,1], [2^31 - 1, 0])` 的和是
        // `2^31`，回绕成 `-2^31`：执行侧早就拒了，推断侧却「接受」，还返回一个负数轴长，
        // 下游 `numel` 跟着为负，报出来的话与真实原因无关。算术抬到 `Int64`，
        // 文案与执行侧逐字相同（同一道上限，两条路一个说法）。
        let grown = out[axis].to_int64() + left.to_int64() + right.to_int64()
        if grown > @core.numel_cap() {
          raise @core.InvalidArgument(
            "pad result needs \{grown} elements on axis \{axis}, above the \{@core.numel_cap()} limit",
          )
        }
        out[axis] = grown.to_int()
        axis = axis - 1
        i = i + 1
      }
      out
    }
    AvgPool2d => {
      let x = inputs[0]
      if x.length() != 4 {
        raise @core.InvalidArgument("avg_pool2d expects an NCHW input")
      }
      let k = attr_int(attrs, 0, 2.0, "avg_pool2d kernel")
      let raw_stride = attr_int(attrs, 1, 0.0, "avg_pool2d stride")
      let stride = if raw_stride <= 0 { k } else { raw_stride }
      if k < 1 || stride < 1 {
        raise @core.InvalidArgument("avg_pool2d kernel and stride must be >= 1")
      }
      if k > x[2] || k > x[3] {
        raise @core.ShapeMismatch("avg_pool2d window larger than input")
      }
      // S185: 第二道 `oh < 1 || ow < 1` 已删，理由与 `MaxPool2d` 那段相同（`k <= x[2]`、
      // `stride >= 1` ⇒ 商非负 ⇒ `oh >= 1`）。两处是同一份抄来的守卫。
      let oh = (x[2] - k) / stride + 1
      let ow = (x[3] - k) / stride + 1
      [x[0], x[1], oh, ow]
    }
    TopK | TopKIndex => {
      let shape = inputs[0]
      if shape.length() < 1 {
        raise @core.InvalidArgument("topk needs at least one axis")
      }
      let what = match self {
        TopKIndex => "topk index k"
        _ => "topk k"
      }
      let k = attr_int(attrs, 0, 1.0, what)
      let last = shape[shape.length() - 1]
      if k < 1 || k > last {
        raise @core.InvalidArgument("topk k=\{k} outside [1, \{last}]")
      }
      let out = shape.copy()
      out[shape.length() - 1] = k
      out
    }
    Exp | Log | Abs | Sqrt => inputs[0]
    MaskedFill => @core.broadcast_shape(inputs[0], inputs[1])
    Repeat => {
      let shape = inputs[0]
      if attrs.length() < shape.length() {
        raise @core.InvalidArgument(
          "repeat needs at least \{shape.length()} counts, got \{attrs.length()}",
        )
      }
      // Aligned from the right, like the kernel: a shorter list would mean "drop
      // axes", which is `reshape`.
      let shift = attrs.length() - shape.length()
      let out = shape.copy()
      for i in 0..<shape.length() {
        let r = int_attr_value(attrs[i + shift], "repeat count")
        if r < 0 {
          raise @core.InvalidArgument("repeat count \{r} is negative")
        }
        let grown = shape[i].to_int64() * r.to_int64()
        if grown > @core.numel_cap() {
          raise @core.InvalidArgument(
            "repeat result needs \{grown} elements on axis \{i}, above the \{@core.numel_cap()} limit",
          )
        }
        out[i] = grown.to_int()
      }
      out
    }
    Gelu | LeakyRelu => inputs[0]
    LogSoftmax => {
      let shape = inputs[0]
      // The axis is validated even though the shape does not change: a document
      // naming axis 5 of a rank-2 tensor must be refused while the caller still
      // knows which node it wrote.
      ignore(dim_of(attrs, 0, -1, shape.length(), "log_softmax dim"))
      shape
    }
    Tril => {
      let shape = inputs[0]
      if shape.length() < 2 {
        raise @core.InvalidArgument("tril needs at least rank 2")
      }
      // `diagonal` shifts which band is kept; it is bounded by the matrix size
      // because outside it the mask is all zeros or all ones, and a caller who
      // wrote `diagonal = 1e9` meant something else.
      let rows = shape[shape.length() - 2]
      let cols = shape[shape.length() - 1]
      let diag = attr_int(attrs, 0, 0.0, "tril diagonal")
      if diag < -cols || diag > rows {
        raise @core.InvalidArgument(
          "tril diagonal \{diag} outside [-\{cols}, \{rows}]",
        )
      }
      shape
    }
    IndexAdd => {
      let shape = inputs[0]
      let src = inputs[2]
      // 判据与 `ops/index_add` 逐字一致：只有被散射的那一轴允许不同，且那根轴上
      // `src` 的块数等于 index 的长度（由调用方在运行期给），**不是**等于 `t[axis]`。
      // 第一版写成 `src[d] == shape[d]`，把「往 2 行里散射 3 块」当成非法——那正是 MoE
      // 的常态（同一个专家被多行选中）。
      if src.length() != shape.length() {
        raise @core.InvalidArgument(
          "index_add expects src to have rank \{shape.length()}, got \{src.length()}",
        )
      }
      let d = dim_of(attrs, 0, 0, shape.length(), "index_add dim")
      for k in 0..<shape.length() {
        if k != d && src[k] != shape[k] {
          raise @core.InvalidArgument(
            "index_add expects src axis \{k} to be \{shape[k]}, got \{src[k]} (only axis \{d} may differ)",
          )
        }
      }
      shape
    }
    Sort | Argsort => {
      let shape = inputs[0]
      // `values` and `indices` keep the input shape — sorting moves elements, it
      // does not remove them — so the only thing to check is the axis. `dim_of`
      // runs the same slice arithmetic the kernel does, which is what makes an
      // axis of 2 on a rank-2 tensor a build-time refusal instead of a runtime one.
      let what = match self {
        Sort => "sort dim"
        _ => "argsort dim"
      }
      ignore(dim_of(attrs, 0, -1, shape.length(), what))
      shape
    }
    EqualMask | Less | Greater | LessEqual | GreaterEqual =>
      @core.broadcast_shape(inputs[0], inputs[1])
  }
}

///|
/// Shapes of every value slot: the `input_shapes` first, then one entry per node
/// in definition order.
pub fn Graph::infer_shapes(
  self : Graph,
  input_shapes : Array[Array[Int32]],
) -> Array[Array[Int32]] raise @core.TorchError {
  if input_shapes.length() != self.input_count {
    raise @core.InvalidArgument(
      "graph has \{self.input_count} inputs, got \{input_shapes.length()} shapes",
    )
  }
  let values : Array[Array[Int32]] = []
  for s in input_shapes {
    values.push(s)
  }
  for n in self.nodes {
    let args : Array[Array[Int32]] = []
    for idx in n.inputs {
      if idx < 0 || idx >= values.length() {
        // S185: 结构上不可达——`Graph::add_node` 在追加节点时就拒了同样的引用
        // （`node input \{idx} is not yet defined`），而 `Graph` 只能经 `add_node`
        // 构造（`graph_from_json` 也走它）。保留它不是第二道判据，而是 `values[idx]`
        // 的索引安全边界：删掉它，越界会变成 panic 而不是一条消息。
        raise @core.IndexOutOfBounds(
          "node \{n.id} reads value \{idx} before it is defined",
        )
      }
      args.push(values[idx])
    }
    let attrs = match n.op {
      Einsum => einsum_attrs_of(n)
      _ => n.attrs
    }
    values.push(n.op.infer_shape(args, attrs))
  }
  values
}

///|
/// Checks every node's declared shape against inference and returns the inferred
/// shapes.
pub fn Graph::verify(
  self : Graph,
  input_shapes : Array[Array[Int32]],
) -> Array[Array[Int32]] raise @core.TorchError {
  let inferred = self.infer_shapes(input_shapes)
  for n in self.nodes {
    let declared = n.shape
    let actual = inferred[n.id]
    if !shapes_equal(declared, actual) {
      raise @core.ShapeMismatch(
        "node \{n.id} (\{n.op.to_str()}) declares \{@core.shape_to_str(declared)}, inference says \{@core.shape_to_str(actual)}",
      )
    }
  }
  inferred
}

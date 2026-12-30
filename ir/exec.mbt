///|
/// Interprets a graph with eager `ops` kernels. `dtype` controls the precision of
/// every intermediate value, which is how the tests emulate a lower-precision
/// device: the arithmetic runs on the host but each result is rounded to `dtype`.
pub fn execute(
  graph : Graph,
  inputs : Array[@tensor.Tensor],
  dtype~ : @core.DType = @core.F32,
) -> Array[@tensor.Tensor] raise @core.TorchError {
  let n_inputs = graph.input_count()
  if inputs.length() != n_inputs {
    raise @core.InvalidArgument(
      "graph expects \{n_inputs} inputs, got \{inputs.length()}",
    )
  }
  let nodes = graph.nodes()
  let values : Array[@tensor.Tensor] = []
  for t in inputs {
    values.push(cast_to(t, dtype))
  }
  for n in nodes {
    let args : Array[@tensor.Tensor] = []
    for idx in n.inputs {
      args.push(values[idx])
    }
    let raw = eval_node(n, args)
    values.push(cast_to(raw, dtype))
  }
  let outs : Array[@tensor.Tensor] = []
  let outputs = graph.outputs()
  if outputs.length() == 0 {
    // Default: the last node is the graph output.
    outs.push(values[values.length() - 1])
  } else {
    for id in outputs {
      outs.push(values[id])
    }
  }
  outs
}

///|
fn cast_to(
  t : @tensor.Tensor,
  dtype : @core.DType,
) -> @tensor.Tensor raise @core.TorchError {
  if t.dtype == dtype {
    return t
  }
  // Precision emulation is about float formats. Recasting an index tensor would
  // relabel it as float and hand a downstream reader the wrong element type, so
  // integer and boolean results pass through untouched.
  if !is_float_dtype(t.dtype) {
    return t
  }
  let data : Array[Double] = []
  for v in t.data {
    data.push(dtype.cast_value(v))
  }
  @tensor.Tensor::from_buffer(data, t.shape, dtype~, device=t.device)
}

///|
fn eval_node(
  n : Node,
  args : Array[@tensor.Tensor],
) -> @tensor.Tensor raise @core.TorchError {
  match n.op {
    Add => @ops.add(args[0], args[1])
    Sub => @ops.sub(args[0], args[1])
    Mul => @ops.mul(args[0], args[1])
    Div => @ops.div(args[0], args[1])
    Neg => @ops.neg(args[0])
    MatMul => @ops.matmul(args[0], args[1])
    Relu => @ops.relu(args[0])
    Sigmoid => @ops.sigmoid(args[0])
    Tanh => @ops.tanh(args[0])
    Softmax =>
      @ops.softmax(args[0], dim=attr_int(n.attrs, 0, -1.0, "softmax dim"))
    Sum => @ops.sum(args[0])
    Max => @ops.max(args[0])
    Min => @ops.min(args[0])
    ArgMax => @ops.argmax(args[0])
    DimMean =>
      @ops.mean_dim(
        args[0],
        attr_int(n.attrs, 0, -1.0, "mean_dim dim"),
        keepdim=attr(n.attrs, 1, 0.0) != 0.0,
      )
    DimSum =>
      @ops.sum_dim(
        args[0],
        attr_int(n.attrs, 0, -1.0, "sum_dim dim"),
        keepdim=attr(n.attrs, 1, 0.0) != 0.0,
      )
    Reshape => {
      let target : Array[Int32] = []
      for v in n.attrs {
        target.push(int_attr_value(v, "reshape target"))
      }
      args[0].reshape(target)
    }
    Transpose =>
      args[0].transpose(
        attr_int(n.attrs, 0, 0.0, "transpose dim0"),
        attr_int(n.attrs, 1, 1.0, "transpose dim1"),
      )
    Conv2d =>
      @ops.conv2d(
        args[0],
        args[1],
        Some(args[2]),
        stride=attr_int(n.attrs, 0, 1.0, "conv2d stride"),
        padding=attr_int(n.attrs, 1, 0.0, "conv2d padding"),
      )
    MaxPool2d =>
      @ops.max_pool2d(
        args[0],
        attr_int(n.attrs, 0, 2.0, "max_pool2d kernel"),
        stride=attr_int(n.attrs, 1, 0.0, "max_pool2d stride"),
      )
    LayerNorm =>
      @ops.layer_norm(args[0], args[1], args[2], eps=attr(n.attrs, 0, 1.0e-5))
    BatchNorm =>
      @ops.batch_norm(args[0], args[1], args[2], eps=attr(n.attrs, 0, 1.0e-5))
    Embedding => @ops.embedding_gather(args[0], args[1])
    Linear => @ops.linear(args[0], args[1], Some(args[2]))
    CrossEntropy => @ops.cross_entropy(args[0], args[1])
    Clamp =>
      @ops.clamp(args[0], min=attr(n.attrs, 0, 0.0), max=attr(n.attrs, 1, 1.0))
    Permute => {
      // S205：先是「给了几个轴」，再是「每个轴是不是整数」——`ir/shape_infer.mbt`
      // 也是这个次序，两处连先判哪一条都相同，报错才可对照。
      let rank = args[0].shape.length()
      if n.attrs.length() != rank {
        raise @core.InvalidArgument(
          "permute expects \{rank} dims, got \{n.attrs.length()}",
        )
      }
      let dims : Array[Int32] = []
      for v in n.attrs {
        dims.push(int_attr_value(v, "permute dim"))
      }
      @ops.permute(args[0], dims)
    }
    Narrow =>
      @ops.narrow(
        args[0],
        attr_int(n.attrs, 0, 0.0, "narrow dim"),
        attr_int(n.attrs, 1, 0.0, "narrow start"),
        attr_int(n.attrs, 2, 1.0, "narrow length"),
      )
    Stack =>
      @ops.stack([args[0], args[1]], dim=attr_int(n.attrs, 0, 0.0, "stack dim"))
    Select => @ops.select(args[0], args[1], args[2])
    Sdpa => @ops.scaled_dot_product_attention(args[0], args[1], args[2])
    Silu => @ops.silu(args[0])
    Concat =>
      @ops.concat(args[0], args[1], dim=attr_int(n.attrs, 0, 0.0, "concat dim"))
    Pad => {
      let pads : Array[Int32] = []
      for i in 0..<(n.attrs.length() - 1) {
        pads.push(int_attr_value(n.attrs[i], "pad width"))
      }
      @ops.pad(args[0], pads, value=attr(n.attrs, n.attrs.length() - 1, 0.0))
    }
    AvgPool2d =>
      @ops.avg_pool2d(
        args[0],
        attr_int(n.attrs, 0, 2.0, "avg_pool2d kernel"),
        stride=attr_int(n.attrs, 1, 0.0, "avg_pool2d stride"),
      )
    TopK =>
      @ops.topk(
        args[0],
        attr_int(n.attrs, 0, 1.0, "topk k"),
        largest=attr(n.attrs, 1, 1.0) > 0.5,
      ).values
    Einsum => @ops.einsum(n.spec(), args[0], args[1])
    Gather =>
      @ops.gather(args[0], attr_int(n.attrs, 0, 0.0, "gather dim"), args[1])
    TakeRows => @ops.take_rows(args[0], int_values(args[1]))
    IndexSelect =>
      @ops.index_select(
        args[0],
        attr_int(n.attrs, 0, 0.0, "index_select dim"),
        int_values(args[1]),
      )
    TopKIndex => {
      let picked = @ops.topk(
        args[0],
        attr_int(n.attrs, 0, 1.0, "topk index k"),
        largest=attr(n.attrs, 1, 1.0) > 0.5,
      )
      let data : Array[Double] = []
      for i in picked.indices {
        data.push(i.to_double())
      }
      @tensor.Tensor::from_data(data, picked.values.shape, dtype=@core.I32)
    }
    Exp => @ops.exp(args[0])
    Cumsum => @ops.cumsum(args[0], dim=attr_int(n.attrs, 0, -1.0, "cumsum dim"))
    OneHot =>
      @ops.one_hot(
        args[0],
        num_classes=attr_int(n.attrs, 0, 1.0, "one_hot num_classes"),
      )
    Log => @ops.log(args[0])
    Abs => @ops.abs(args[0])
    Sqrt => @ops.sqrt(args[0])
    MaskedFill =>
      @ops.masked_fill(args[0], args[1], value=attr(n.attrs, 0, 0.0))
    Repeat => {
      let repeats : Array[Int32] = []
      for a in n.attrs {
        repeats.push(int_attr_value(a, "repeat count"))
      }
      @ops.repeat(args[0], repeats)
    }
    Gelu => @ops.gelu(args[0])
    LeakyRelu => @ops.leaky_relu(args[0], slope=attr(n.attrs, 0, 0.01))
    LogSoftmax =>
      @ops.log_softmax(
        args[0],
        dim=attr_int(n.attrs, 0, -1.0, "log_softmax dim"),
      )
    Tril =>
      @ops.tril_mask(
        args[0],
        diagonal=attr_int(n.attrs, 0, 0.0, "tril diagonal"),
      )
    IndexAdd =>
      @ops.index_add(
        args[0],
        attr_int(n.attrs, 0, 0.0, "index_add dim"),
        int_values(args[1]),
        args[2],
      )
    Sort =>
      @ops.sort(
        args[0],
        dim=attr_int(n.attrs, 0, -1.0, "sort dim"),
        descending=attr(n.attrs, 1, 0.0) != 0.0,
      ).values
    Argsort =>
      @ops.argsort(
        args[0],
        dim=attr_int(n.attrs, 0, -1.0, "argsort dim"),
        descending=attr(n.attrs, 1, 0.0) != 0.0,
      )
    EqualMask => @ops.equal_mask(args[0], args[1])
    Less => @ops.less(args[0], args[1])
    Greater => @ops.greater(args[0], args[1])
    LessEqual => @ops.less_equal(args[0], args[1])
    GreaterEqual => @ops.greater_equal(args[0], args[1])
  }
}

///|
fn is_float_dtype(dtype : @core.DType) -> Bool {
  match dtype {
    @core.F32 | @core.F16 | @core.BF16 => true
    _ => false
  }
}

///|
/// Reads a tensor as integer indices, rejecting any value that is not whole.
///
/// Indices travel through the graph as ordinary tensors, so a graph built by hand
/// can carry `1.5` where a row number belongs; silently truncating it would make
/// the graph mean something the builder did not write.
fn int_values(t : @tensor.Tensor) -> Array[Int32] raise @core.TorchError {
  let out : Array[Int32] = []
  for i in 0..<t.numel() {
    let v = t.data[i]
    if v != v.floor() {
      raise @core.InvalidArgument("take_rows index \{v} is not an integer")
    }
    // The range judgement belongs here, beside the integer one, and before the
    // cast: `to_int` saturates, so an index of `2^32` would arrive downstream as
    // `2147483647` and the refusal would quote a number the caller never wrote.
    if v < -2147483648.0 || v > 2147483647.0 {
      raise @core.InvalidArgument(
        "take_rows index \{v} is outside the Int32 range",
      )
    }
    out.push(v.to_int())
  }
  out
}

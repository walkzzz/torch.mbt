///|
test "linear forward and parameters" {
  let lin = Linear::new(3, 2, seed=1)
  let x = @tensor.randn([4, 3], seed=2)
  let y = lin.apply(x)
  assert_eq(y.shape, [4, 2])
  let m : &Module = lin
  let params = m.parameters()
  assert_eq(params.length(), 2)
  assert_eq(params[0].shape, [2, 3])
  assert_eq(params[1].shape, [2])
}

///|
test "linear via module trait" {
  let lin = Linear::new(3, 1, seed=3)
  let m : &Module = lin
  let y = m.forward(@tensor.ones([5, 3]))
  assert_eq(y.shape, [5, 1])
  assert_true(count_parameters(m) == 4)
}

///|
test "conv2d module shape" {
  let conv = Conv2d::new(2, 3, 3, padding=1, seed=5)
  let x = @tensor.randn([1, 2, 5, 5], seed=6)
  let y = conv.apply(x)
  assert_eq(y.shape, [1, 3, 5, 5])
}

///|
test "sequential stacks layers" {
  let seq = Sequential::new([
    Linear::new(4, 8, seed=7),
    ReLU::new(),
    Linear::new(8, 2, seed=8),
  ])
  let x = @tensor.randn([3, 4], seed=9)
  let y = seq.apply(x)
  assert_eq(y.shape, [3, 2])
  assert_eq(seq.length(), 3)
  assert_true(count_parameters(seq) == 4 * 8 + 8 + 8 * 2 + 2)
  let desc = seq.describe()
  assert_true(desc.contains("ReLU"))
}

///|
test "dropout is identity in eval mode" {
  let drop = Dropout::new(0.5)
  let x = @tensor.ones([10, 10])
  let train_out = drop.apply(x)
  let mut zeros = 0
  let mut scaled = 0
  for v in train_out.data {
    if v == 0.0 {
      zeros = zeros + 1
    } else if (v - 2.0).abs() < 1.0e-6 {
      scaled = scaled + 1
    }
  }
  assert_true(zeros > 0)
  assert_true(zeros + scaled == 100)
  drop.train(false)
  let eval_out = drop.apply(x)
  for v in eval_out.data {
    assert_true((v - 1.0).abs() < 1.0e-9)
  }
}

///|
test "embedding gathers and backprops" {
  let emb = Embedding::new(5, 3, seed=11)
  let idx = @tensor.Tensor::from_data(
    [0.0, 2.0, 2.0],
    [3],
    dtype=@core.DType::I32,
  )
  let out = emb.apply(idx)
  assert_eq(out.shape, [3, 3])
  let w = emb.weight
  for d in 0..<3 {
    assert_true((out.data[d] - w.data[d]).abs() < 1.0e-9)
    assert_true((out.data[3 + d] - w.data[6 + d]).abs() < 1.0e-9)
  }
  let loss = @ops.sum(out)
  loss.backward()
  match emb.weight.grad {
    Some(g) =>
      // Row 0 appears once, row 2 twice: d(sum)/d(weight) equals the count.
      for d in 0..<3 {
        assert_true((g[d] - 1.0).abs() < 1.0e-9)
        assert_true((g[6 + d] - 2.0).abs() < 1.0e-9)
        assert_true(g[3 + d].abs() < 1.0e-9)
      }
    None => fail("embedding weight grad missing")
  }
}

///|
test "batchnorm normalizes and switches mode" {
  let bn = BatchNorm2d::new(3)
  let x = @tensor.randn([2, 3, 2, 2], seed=13)
  let y = bn.apply(x)
  assert_eq(y.shape, [2, 3, 2, 2])
  for c in 0..<3 {
    let mut sum = 0.0
    for n in 0..<2 {
      for i in 0..<4 {
        sum = sum + y.data[(n * 3 + c) * 4 + i]
      }
    }
    assert_true((sum / 8.0).abs() < 1.0e-6)
  }
  bn.train(false)
  let z = bn.apply(x)
  assert_eq(z.shape, [2, 3, 2, 2])
}

///|
test "layernorm zero mean" {
  let ln = LayerNorm::new(4)
  let x = @tensor.randn([2, 4], seed=17)
  let y = ln.apply(x)
  for r in 0..<2 {
    let mut sum = 0.0
    for c in 0..<4 {
      sum = sum + y.data[r * 4 + c]
    }
    assert_true((sum / 4.0).abs() < 1.0e-6)
  }
}

///|
/// [2, 2, 2, 2] with channel 0 = 0..7 and channel 1 = 10..17 in storage order.
fn bn_batch() -> @tensor.Tensor raise @core.TorchError {
  @tensor.Tensor::from_data(
    [
      0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 4.0, 5.0, 6.0, 7.0, 14.0, 15.0,
      16.0, 17.0,
    ],
    [2, 2, 2, 2],
  )
}

///|
/// Channel-first reference: walks one channel at a time, unlike the module sweep.
/// Returns the mean and the **unbiased** variance the running buffers hold
/// (`count - 1` in the denominator), not the `count` division the forward pass
/// normalizes with.
fn bn_reference(x : @tensor.Tensor, channel : Int32) -> (Double, Double) {
  let n = x.shape[0]
  let c = x.shape[1]
  let hw = x.shape[2] * x.shape[3]
  let mut sum = 0.0
  for ni in 0..<n {
    for i in 0..<hw {
      sum = sum + x.data[(ni * c + channel) * hw + i]
    }
  }
  let mu = sum / (n * hw).to_double()
  let mut acc = 0.0
  for ni in 0..<n {
    for i in 0..<hw {
      let d = x.data[(ni * c + channel) * hw + i] - mu
      acc = acc + d * d
    }
  }
  (mu, acc / (n * hw - 1).to_double())
}

///|
test "batchnorm running stats match a channel-first reference" {
  let bn = BatchNorm2d::new(2, momentum=1.0)
  let x = bn_batch()
  let y = bn.apply(x)
  assert_eq(y.shape, [2, 2, 2, 2])
  for c in 0..<2 {
    let (mu, variance) = bn_reference(x, c)
    assert_true((bn.running_mean.data[c] - mu).abs() < 1.0e-9)
    assert_true((bn.running_var.data[c] - variance).abs() < 1.0e-9)
  }
  assert_true((bn.running_mean.data[0] - 3.5).abs() < 1.0e-9)
  assert_true((bn.running_mean.data[1] - 13.5).abs() < 1.0e-9)
  // 8 values, so the unbiased reading is 8/7 of the population one: 5.25 -> 6.0.
  assert_true((bn.running_var.data[0] - 6.0).abs() < 1.0e-9)
}

///|
test "momemtum zero freezes the running stats" {
  let bn = BatchNorm2d::new(2, momentum=0.0)
  let x = bn_batch()
  ignore(bn.apply(x))
  assert_true(bn.running_mean.data[0] == 0.0)
  assert_true(bn.running_mean.data[1] == 0.0)
  assert_true(bn.running_var.data[0] == 1.0)
  assert_true(bn.running_var.data[1] == 1.0)
}

///|
test "eval mode normalizes with the accumulated statistics" {
  let bn = BatchNorm2d::new(2, eps=1.0e-5, momentum=1.0)
  let x = bn_batch()
  ignore(bn.apply(x))
  bn.train(false)
  let y = bn.apply(x)
  let mu = bn.running_mean.data[0]
  let variance = bn.running_var.data[0]
  let denom = (variance + 1.0e-5).sqrt()
  for i in 0..<4 {
    let want = (x.data[i] - mu) / denom
    // The forward path rounds to F32, so compare at that width.
    assert_true((y.data[i] - want).abs() < 1.0e-6)
  }
}

///|
test "updating the running stats does not touch the batch" {
  let bn = BatchNorm2d::new(2, momentum=0.5)
  let x = bn_batch()
  let before : Array[Double] = []
  for v in x.data {
    before.push(v)
  }
  ignore(bn.apply(x))
  for i, v in x.data {
    assert_true(v == before[i])
  }
  assert_true(x.grad_tensor() is None)
}

///|
test "pooling modules dispatch to the ops kernels" {
  let x = @tensor.Tensor::from_data(
    [
      1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
      15.0, 16.0,
    ],
    [1, 1, 4, 4],
  )
  let mp = MaxPool2d::new(2)
  let y = mp.apply(x)
  assert_true(y.shape[2] == 2)
  assert_true(y.data[0] == 6.0)
  assert_true(y.data[3] == 16.0)
  let ap = AvgPool2d::new(2, stride=1)
  let z = ap.apply(x)
  assert_true(z.shape[2] == 3)
  // The top-left 2x2 window averages to 3.5.
  assert_true((z.data[0] - 3.5).abs() < 1.0e-9)
  assert_true(count_parameters(mp) == 0)
  assert_true((mp : &Module).name() == "MaxPool2d(k=2, s=2)")
  assert_true((ap : &Module).name() == "AvgPool2d(k=2, s=1)")
  let bad = try {
    ignore(AvgPool2d::new(0))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad)
}

///|
test "multi-head attention keeps the sequence shape and trains" {
  let layer = MultiheadAttention::new(8, 2, seed=61)
  let x = @tensor.randn([1, 3, 8], seed=62)
  let y = layer.apply(x)
  assert_eq(y.shape, [1, 3, 8])
  for v in y.data {
    assert_true(v == v)
  }
  let loss = @ops.sum(@ops.mul(y, y))
  loss.backward()
  let mut with_grad = 0
  for p in (layer : &Module).parameters() {
    match p.grad {
      Some(g) => {
        let mut total = 0.0
        for v in g {
          total = total + v.abs()
        }
        if total > 0.0 {
          with_grad = with_grad + 1
        }
      }
      None => ()
    }
  }
  // 4 projections x (weight + bias)
  assert_true(with_grad == 8)
  assert_true(count_parameters(layer) == 4 * (8 * 8 + 8))
  assert_true((layer : &Module).name() == "MultiheadAttention(h=2, d_head=4)")
}

///|
test "multi-head attention rejects invalid head splits, and now takes a batch" {
  let indivisible = try {
    ignore(MultiheadAttention::new(7, 2))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(indivisible)
  let zero_heads = try {
    ignore(MultiheadAttention::new(8, 0))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(zero_heads)
  let layer = MultiheadAttention::new(4, 1, seed=63)
  // 0.1.403 (G10): this used to be the "refuses a batch" assertion. The audit
  // recorded the refusal as the gap itself (`probe3 #48`: batch=2 -> error), so
  // the assertion inverts: a batch of 2 is now legal and keeps its shape. What
  // is still refused is a wrong last axis, which is the mistake that actually
  // produces a wrong-but-runnable result.
  assert_eq(layer.apply(@tensor.ones([2, 3, 4])).shape, [2, 3, 4])
  let wrong_width = try {
    ignore(layer.apply(@tensor.ones([2, 3, 6])))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(wrong_width)
}

///|
test "group norm normalises every sample and group" {
  let layer = GroupNorm::new(2, 4, eps=1.0e-5)
  let x = @tensor.randn([1, 4, 2, 2], seed=71, requires_grad=true)
  let y = layer.apply(x)
  assert_eq(y.shape, [1, 4, 2, 2])
  // Each group of two channels spans 2 * 2 * 2 = 8 values: mean 0, var 1.
  let mut g = 0
  while g < 2 {
    let mut total = 0.0
    let mut sq = 0.0
    let mut c = 0
    while c < 2 {
      let ch = g * 2 + c
      let mut i = 0
      while i < 4 {
        let v = y.data[ch * 4 + i]
        total = total + v
        sq = sq + v * v
        i = i + 1
      }
      c = c + 1
    }
    assert_true(total.abs() < 1.0e-4)
    assert_true((sq / 8.0 - 1.0).abs() < 1.0e-3)
    g = g + 1
  }
  let loss = @ops.sum(@ops.mul(y, y))
  loss.backward()
  assert_true(x.grad is Some(_))
  assert_true(layer.gamma.grad is Some(_))
  assert_true(layer.beta.grad is Some(_))
  assert_true((layer : &Module).name() == "GroupNorm(g=2, c=4)")
}

///|
test "group norm rejects bad group counts and shapes" {
  let indivisible = try {
    ignore(GroupNorm::new(3, 4))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(indivisible)
  let layer = GroupNorm::new(1, 4)
  let wrong_channels = try {
    ignore(layer.apply(@tensor.ones([1, 3, 2, 2])))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(wrong_channels)
  let wrong_rank = try {
    ignore(layer.apply(@tensor.ones([4, 2, 2])))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(wrong_rank)
}

///|
test "transformer block keeps the shape and reaches every parameter" {
  let block = TransformerBlock::new(8, 2, seed=81)
  let x = @tensor.randn([1, 3, 8], seed=82, requires_grad=true)
  let y = block.apply(x)
  assert_eq(y.shape, [1, 3, 8])
  let loss = @ops.sum(@ops.mul(y, y))
  loss.backward()
  assert_true(x.grad is Some(_))
  let params = (block : &Module).parameters()
  // 2 norms x (gamma + beta), 4 attention projections x (w + b), 2 ffn x (w + b)
  assert_eq(params.length(), 4 + 8 + 4)
  let mut with_grad = 0
  for p in params {
    match p.grad {
      Some(g) => {
        let mut total = 0.0
        for v in g {
          total = total + v.abs()
        }
        if total > 0.0 {
          with_grad = with_grad + 1
        }
      }
      None => ()
    }
  }
  assert_eq(with_grad, params.length())
  assert_true((block : &Module).name() == "TransformerBlock(d=8, ffn=32)")
}

///|
test "transformer block trains down a quadratic loss" {
  let block = TransformerBlock::new(4, 2, ffn_dim=8, seed=83)
  let x = @tensor.randn([1, 2, 4], seed=84)
  let params = (block : &Module).parameters()
  let target = @tensor.zeros([1, 2, 4])
  let mut first = 0.0
  let mut last = 0.0
  let mut step = 0
  while step < 6 {
    let y = block.apply(x)
    let loss = @ops.mse_loss(y, target)
    if step == 0 {
      first = loss.data[0]
    }
    last = loss.data[0]
    loss.backward()
    for p in params {
      match p.grad {
        Some(g) =>
          for i in 0..<p.numel() {
            p.data[i] = p.data[i] - 0.05 * g[i]
          }
        None => ()
      }
    }
    for p in params {
      p.zero_grad()
    }
    step = step + 1
  }
  assert_true(first > last)
  assert_true(last < first * 0.9)
}

///|
test "transformer block rejects a wrong embedding width" {
  let block = TransformerBlock::new(4, 2, seed=85)
  let rejected = try {
    ignore(block.apply(@tensor.ones([1, 2, 6])))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
}

///|
test "gru cell updates the state and trains" {
  let cell = GRUCell::new(3, 4, seed=91)
  let x = @tensor.randn([2, 3], seed=92, requires_grad=true)
  // From a zero state the weight of the state projection gets no gradient,
  // so start from a non-zero one to cover all four parameter tensors.
  let h0 = @tensor.randn([2, 4], seed=94)
  let h1 = cell.apply(x, state=Some(h0))
  assert_eq(h1.shape, [2, 4])
  // A zero state means the gate combination is a pure function of x, so the
  // output must not collapse to the initial state.
  let mut moved = false
  for i in 0..<h1.numel() {
    if h1.data[i].abs() > 1.0e-6 {
      moved = true
    }
  }
  assert_true(moved)
  // Omitting the state must behave exactly like passing zeros.
  let explicit_zero = cell.apply(x, state=Some(@tensor.zeros([2, 4])))
  let implicit_zero = cell.apply(x)
  for i in 0..<h1.numel() {
    assert_true((explicit_zero.data[i] - implicit_zero.data[i]).abs() < 1.0e-12)
  }
  let loss = @ops.sum(@ops.mul(h1, h1))
  loss.backward()
  assert_true(x.grad is Some(_))
  let params = (cell : &Module).parameters()
  assert_eq(params.length(), 4)
  let mut with_grad = 0
  for p in params {
    match p.grad {
      Some(g) => {
        let mut total = 0.0
        for v in g {
          total = total + v.abs()
        }
        if total > 0.0 {
          with_grad = with_grad + 1
        }
      }
      None => ()
    }
  }
  assert_eq(with_grad, 4)
  assert_true((cell : &Module).name() == "GRUCell(in=3, hidden=4)")
}

///|
test "gru cell rejects mismatched input and state" {
  let cell = GRUCell::new(3, 4, seed=93)
  let bad_input = try {
    ignore(cell.apply(@tensor.ones([2, 5])))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad_input)
  let bad_state = try {
    ignore(cell.apply(@tensor.ones([2, 3]), state=Some(@tensor.ones([3, 4]))))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad_state)
}

///|
test "lstm cell carries both states and trains" {
  let cell = LSTMCell::new(3, 4, seed=101)
  let x = @tensor.randn([2, 3], seed=102, requires_grad=true)
  let (h0, c0) = (
    @tensor.randn([2, 4], seed=103, requires_grad=true),
    @tensor.randn([2, 4], seed=104, requires_grad=true),
  )
  let (h1, c1) = cell.apply(x, state=Some((h0, c0)))
  assert_eq(h1.shape, [2, 4])
  assert_eq(c1.shape, [2, 4])
  // Both paths must move: the cell state is not just copied through.
  let mut c_moved = false
  for i in 0..<c1.numel() {
    if (c1.data[i] - c0.data[i]).abs() > 1.0e-6 {
      c_moved = true
    }
  }
  assert_true(c_moved)
  // h' is bounded by the tanh squash of the cell state.
  for v in h1.data {
    assert_true(v.abs() <= 1.0)
  }
  let loss = @ops.sum(@ops.mul(h1, h1))
  loss.backward()
  assert_true(x.grad is Some(_))
  assert_true(c0.grad is Some(_))
  let params = (cell : &Module).parameters()
  assert_eq(params.length(), 4)
  let mut with_grad = 0
  for p in params {
    match p.grad {
      Some(g) => {
        let mut total = 0.0
        for v in g {
          total = total + v.abs()
        }
        if total > 0.0 {
          with_grad = with_grad + 1
        }
      }
      None => ()
    }
  }
  assert_eq(with_grad, 4)
  assert_true((cell : &Module).name() == "LSTMCell(in=3, hidden=4)")
}

///|
test "lstm cell defaults to zero states and rejects bad shapes" {
  let cell = LSTMCell::new(3, 4, seed=105)
  let x = @tensor.ones([2, 3])
  let (h_implicit, c_implicit) = cell.apply(x)
  let (h_explicit, c_explicit) = cell.apply(
    x,
    state=Some((@tensor.zeros([2, 4]), @tensor.zeros([2, 4]))),
  )
  for i in 0..<h_implicit.numel() {
    assert_true((h_implicit.data[i] - h_explicit.data[i]).abs() < 1.0e-12)
    assert_true((c_implicit.data[i] - c_explicit.data[i]).abs() < 1.0e-12)
  }
  let bad_state = try {
    ignore(
      cell.apply(x, state=Some((@tensor.ones([3, 4]), @tensor.ones([2, 4])))),
    )
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad_state)
  let bad_input = try {
    ignore(cell.apply(@tensor.ones([2, 5])))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(bad_input)
}

///|
test "embedding maps indices and keeps every leading axis" {
  let table = Embedding::new(5, 3, seed=11)
  let indices = @tensor.Tensor::from_data([0.0, 2.0, 2.0, 4.0], [2, 2])
  let out = table.apply(indices)
  assert_eq(out.shape, [2, 2, 3])
  // Row 2 appears twice, so both positions must repeat the same vector.
  for d in 0..<3 {
    assert_eq(out.data[3 + d], table.weight.data[6 + d])
    assert_eq(out.data[6 + d], table.weight.data[6 + d])
  }
  let params = (table : &Module).parameters()
  assert_eq(params.length(), 1)
  assert_eq(params[0].numel(), 15)
}

///|
test "embedding gradients accumulate on repeated rows" {
  let table = Embedding::new(4, 2, seed=12)
  let indices = @tensor.Tensor::from_data([1.0, 1.0, 3.0], [3])
  let out = table.apply(indices)
  let loss = @ops.sum(out)
  loss.backward()
  let g = table.weight.grad.unwrap()
  // Row 1 is written twice, so it collects 2 per column; row 3 once.
  assert_eq(g, [0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 1.0, 1.0])
  // Loading a table of the wrong shape is rejected instead of silently resized.
  let bad = try {
    table.load_table(@tensor.zeros([4, 3]))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(bad)
}

///|
test "embedding rejects an out-of-range index and an empty batch" {
  let table = Embedding::new(3, 2, seed=13)
  let out_of_range = try {
    ignore(table.apply(@tensor.Tensor::from_data([0.0, 3.0], [2])))
    false
  } catch {
    @core.IndexOutOfBounds(_) => true
    _ => false
  }
  assert_true(out_of_range)
  let empty = try {
    ignore(table.apply(@tensor.zeros([0])))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(empty)
  let zero_rows = try {
    ignore(Embedding::new(0, 4))
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(zero_rows)
}

///|
test "a checkpoint round trip reproduces the model exactly" {
  let source = Sequential::new([
    Linear::new(4, 6, seed=41),
    ReLU::new(),
    Linear::new(6, 2, seed=42),
  ])
  let target = Sequential::new([
    Linear::new(4, 6, seed=81),
    ReLU::new(),
    Linear::new(6, 2, seed=82),
  ])
  let x = @tensor.randn([3, 4], seed=43)
  // Two seeded models start apart, so identical output after loading is a real
  // assertion about the copy rather than about the initialisation.
  assert_true(
    (source.apply(x).data[0] - target.apply(x).data[0]).abs() > 1.0e-12,
  )
  let payload = save_parameters((source : &Module))
  let restored = load_parameters((target : &Module), payload)
  assert_eq(restored, 4)
  let a = source.apply(x)
  let b = target.apply(x)
  for i in 0..<a.numel() {
    assert_true((a.data[i] - b.data[i]).abs() < 1.0e-12)
  }
}

///|
test "loading rejects a truncated, foreign or misshaped checkpoint" {
  let model = Sequential::new([
    Linear::new(3, 3, seed=51),
    ReLU::new(),
    Linear::new(3, 1, seed=52),
  ])
  let short = Sequential::new([Linear::new(3, 3, seed=53)])
  let short_payload = save_parameters((short : &Module))
  let count_mismatch = try {
    ignore(load_parameters((model : &Module), short_payload))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(count_mismatch)
  let wide = Sequential::new([
    Linear::new(3, 4, seed=51),
    ReLU::new(),
    Linear::new(4, 1, seed=52),
  ])
  let wide_payload = save_parameters((wide : &Module))
  let shape_mismatch = try {
    ignore(load_parameters((model : &Module), wide_payload))
    false
  } catch {
    @core.ShapeMismatch(_) => true
    _ => false
  }
  assert_true(shape_mismatch)
  let foreign = try {
    ignore(
      load_parameters(
        (model : &Module),
        "{\"format\":\"other/1\",\"tensors\":[]}",
      ),
    )
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(foreign)
  let malformed = try {
    ignore(load_parameters((model : &Module), "not json"))
    false
  } catch {
    @core.IoError(_) => true
    _ => false
  }
  assert_true(malformed)
}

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

///|
/// Small convolutional classifier used to exercise `Conv2d`, pooling and
/// `Linear` composition on a 6x6 single-channel image.
pub fn cnn_logits(
  image : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let conv = @nn.Conv2d::new(1, 2, 3, padding=1, seed=41)
  let pool = @ops.max_pool2d(@ops.relu(conv.apply(image)), 2)
  let flat = pool.flatten_from(1)
  let fc = @nn.Linear::new(2 * 3 * 3, 3, seed=42)
  fc.apply(flat)
}

///|
test "cnn inference produces logits of the right shape" {
  let image = @tensor.randn([1, 1, 6, 6], seed=43)
  let logits = cnn_logits(image)
  assert_eq(logits.shape, [1, 3])
  for v in logits.data {
    assert_true(v == v)
  }
}

///|
test "conv grads reach the kernel" {
  let conv = @nn.Conv2d::new(1, 2, 3, padding=1, seed=44)
  let image = @tensor.randn([1, 1, 6, 6], seed=45)
  let out = conv.apply(image)
  let loss = @ops.sum(out)
  loss.backward()
  match conv.weight.grad {
    Some(g) => {
      let mut total = 0.0
      for v in g {
        total = total + v.abs()
      }
      assert_true(total > 0.0)
    }
    None => fail("conv weight has no gradient")
  }
}

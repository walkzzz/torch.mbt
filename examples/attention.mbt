///|
/// Single-head self-attention over a `[1, T, D]` sequence, built from the
/// learned projections (`Linear`) plus `scaled_dot_product_attention`.
///
/// The point of the example is that attention needs no bespoke layer: the
/// projection, the scaled dot product and the residual are all ordinary tracked
/// operators, so `backward()` walks straight through it.
pub struct SelfAttention {
  q : @nn.Linear
  k : @nn.Linear
  v : @nn.Linear
}

///|
pub fn SelfAttention::new(
  dim : Int32,
  seed~ : Int32 = -1,
) -> SelfAttention raise @core.TorchError {
  let base = if seed < 0 { 101 } else { seed }
  {
    q: @nn.Linear::new(dim, dim, seed=base),
    k: @nn.Linear::new(dim, dim, seed=base + 1),
    v: @nn.Linear::new(dim, dim, seed=base + 2),
  }
}

///|
/// `x` is `[1, T, D]`; the result is `x + attention(q, k, v)`.
pub fn SelfAttention::apply(
  self : SelfAttention,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let b = x.shape[0]
  let t = x.shape[1]
  let d = x.shape[2]
  if b != 1 {
    raise @core.InvalidArgument("SelfAttention example only handles batch 1")
  }
  let flat = x.reshape([t, d])
  let q = self.q.apply(flat).reshape([1, t, d])
  let k = self.k.apply(flat).reshape([1, t, d])
  let v = self.v.apply(flat).reshape([1, t, d])
  let attn = @ops.scaled_dot_product_attention(q, k, v)
  @ops.add(x, attn)
}

///|
/// Parameters of all three projections, for an optimizer.
pub fn SelfAttention::parameters(self : SelfAttention) -> Array[@tensor.Tensor] {
  let out : Array[@tensor.Tensor] = []
  for p in (self.q : &@nn.Module).parameters() {
    out.push(p)
  }
  for p in (self.k : &@nn.Module).parameters() {
    out.push(p)
  }
  for p in (self.v : &@nn.Module).parameters() {
    out.push(p)
  }
  out
}

///|
test "self attention keeps the sequence shape and is finite" {
  let layer = SelfAttention::new(8, seed=51)
  let x = @tensor.randn([1, 4, 8], seed=52)
  let y = layer.apply(x)
  assert_eq(y.shape, [1, 4, 8])
  for v in y.data {
    assert_true(v == v)
  }
}

///|
test "attention parameters receive gradients through the residual" {
  let layer = SelfAttention::new(4, seed=53)
  let x = @tensor.randn([1, 3, 4], seed=54)
  let y = layer.apply(x)
  let loss = @ops.sum(y)
  loss.backward()
  let mut positives = 0
  for p in layer.parameters() {
    match p.grad {
      Some(g) => {
        let mut total = 0.0
        for v in g {
          total = total + v.abs()
        }
        if total > 0.0 {
          positives = positives + 1
        }
      }
      None => ()
    }
  }
  // 3 projections x (weight + bias)
  assert_true(positives == 6)
}

///|
test "one attention training step lowers the loss" {
  let layer = SelfAttention::new(4, seed=55)
  let x = @tensor.randn([1, 3, 4], seed=56)
  let opt = @optim.SGD::new(layer.parameters(), 0.05)
  let before = @ops.sum(@ops.mul(layer.apply(x), layer.apply(x))).data[0]
  let mut i = 0
  while i < 5 {
    opt.zero_grad()
    let out = layer.apply(x)
    let loss = @ops.sum(@ops.mul(out, out))
    loss.backward()
    opt.step()
    i = i + 1
  }
  let after = @ops.sum(@ops.mul(layer.apply(x), layer.apply(x))).data[0]
  assert_true(after < before)
}

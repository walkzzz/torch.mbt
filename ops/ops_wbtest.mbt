///|
fn scalar_of(t : @tensor.Tensor) -> Double {
  t.data[0]
}

///|
/// Compare analytic gradients against central finite differences.
fn check_grad(
  f : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError,
  x : @tensor.Tensor,
  tolerance~ : Double = 2.0e-2,
) -> Unit raise {
  x.zero_grad()
  let loss = f(x)
  loss.backward()
  let analytic = match x.grad {
    Some(g) => g
    None => abort("backward did not produce a gradient")
  }
  let eps = 1.0e-3
  for i in 0..<x.data.length() {
    let original = x.data[i]
    x.data[i] = original + eps
    let up = scalar_of(f(x))
    x.data[i] = original - eps
    let down = scalar_of(f(x))
    x.data[i] = original
    let numeric = (up - down) / (2.0 * eps)
    assert_true(
      (analytic[i] - numeric).abs() < tolerance * (1.0 + numeric.abs()),
      msg="grad mismatch at \{i}: analytic=\{analytic[i]} numeric=\{numeric}",
    )
  }
}

///|
test "arange and metadata" {
  let t = @tensor.arange(0.0, 5.0)
  assert_eq(t.numel(), 5)
  assert_eq(t.shape.length(), 1)
  assert_true(t.get1(4) == 4.0)
  assert_eq(t.describe(), "Tensor<f32>[5] cpu")
}

///|
test "broadcast add forward and grad" {
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data([10.0, 20.0, 30.0], [3], requires_grad=true)
  let c = add(a, b)
  assert_eq(c.shape.length(), 2)
  assert_true(c.get2(1, 2) == 36.0)
  check_grad(x => sum(mul(add(x, b), add(x, b))), a)
  check_grad(x => sum(mul(add(a, x), neg(a))), b)
}

///|
test "matmul forward and grad" {
  let a = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [2, 3],
    requires_grad=true,
  )
  let b = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [3, 2],
    requires_grad=true,
  )
  let c = matmul(a, b)
  assert_true(c.get2(0, 0) == 22.0)
  assert_true(c.get2(1, 1) == 64.0)
  check_grad(x => sum(matmul(x, b)), a)
  check_grad(x => sum(matmul(a, x)), b)
}

///|
test "activations and softmax" {
  let x = @tensor.Tensor::from_data(
    [-2.0, -1.0, 1.0, 2.0],
    [2, 2],
    requires_grad=true,
  )
  check_grad(t => sum(relu(t)), x)
  check_grad(t => sum(sigmoid(t)), x)
  check_grad(t => sum(tanh(t)), x)
  let s = softmax(x, dim=1)
  assert_true((s.get2(0, 0) + s.get2(0, 1) - 1.0).abs() < 1.0e-5)
  check_grad(t => sum(mul(softmax(t, dim=1), softmax(t, dim=1))), x)
}

///|
test "2d convolution forward and grad" {
  let input = @tensor.Tensor::from_data(
    [
      1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 0.0, 0.0, 1.0, 0.0,
      1.0,
    ],
    [1, 1, 4, 4],
    requires_grad=true,
  )
  let weight = @tensor.Tensor::from_data(
    [1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
    [1, 1, 3, 3],
    requires_grad=true,
  )
  let out = conv2d(input, weight, None)
  assert_eq(out.shape[2], 2)
  assert_eq(out.shape[3], 2)
  assert_true((out.data[0] - 12.0).abs() < 1.0e-5)
  check_grad(t => sum(conv2d(t, weight, None)), input, tolerance=5.0e-2)
  check_grad(w => sum(conv2d(input, w, None)), weight, tolerance=5.0e-2)
}

///|
test "max pool" {
  let input = @tensor.Tensor::from_data(
    [1.0, 5.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0],
    [1, 1, 3, 3],
    requires_grad=true,
  )
  let out = max_pool2d(input, 2)
  assert_eq(out.shape[2], 1)
  assert_true(out.data[0] == 5.0)
  sum(out).backward()
  match input.grad {
    Some(g) => {
      assert_true(g[1] == 1.0)
      assert_true(g[0] == 0.0)
    }
    None => abort("no gradient")
  }
}

///|
test "normalization layers" {
  let x = @tensor.randn([2, 3, 4, 4], seed=7, requires_grad=true)
  let gamma = @tensor.ones([3])
  let beta = @tensor.zeros([3])
  let y = batch_norm(x, gamma, beta)
  let mean_c = mean_dim(mean_dim(mean_dim(y, 0), 1), 1)
  for i in 0..<3 {
    assert_true(mean_c.get1(i).abs() < 1.0e-3)
  }
  let ln = layer_norm(x, @tensor.ones([4]), @tensor.zeros([4]))
  let mean_last = mean_dim(ln, 3)
  assert_true(mean_last.at([1, 2, 3]).abs() < 1.0e-3)
  check_grad(
    t => {
      sum(
        mul(
          layer_norm(t, @tensor.ones([4]), @tensor.zeros([4])),
          @tensor.ones([2, 3, 4, 4]),
        ),
      )
    },
    x,
  )
}

///|
test "cross entropy and mse" {
  let logits = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 1.0, 0.0, 0.0],
    [2, 3],
    requires_grad=true,
  )
  let target = @tensor.Tensor::from_data([2.0, 0.0], [2])
  let loss = cross_entropy(logits, target)
  let s = softmax(logits, dim=1)
  let expected = -(@math.ln(s.get2(0, 2)) + @math.ln(s.get2(1, 0))) / 2.0
  assert_true((loss.data[0] - expected).abs() < 1.0e-4)
  check_grad(t => cross_entropy(t, target), logits)
  let pred = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let truth = @tensor.Tensor::from_data([1.0, 4.0], [2])
  check_grad(t => mse_loss(t, truth), pred)
}

///|
test "no_grad stops recording" {
  let x = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let y = @core.no_grad(() => mul(x, x))
  assert_false(y.requires_grad)
  assert_true(y.graph_size() == 1)
}

///|
test "serialization roundtrip" {
  let t = @tensor.Tensor::from_data([1.5, 2.5, 3.5, 4.5], [2, 2])
  let text = t.serialize()
  let back = @tensor.deserialize(text)
  assert_true(back.shape[0] == 2)
  assert_true((back.get2(1, 1) - 4.5).abs() < 1.0e-6)
}

///|
test "log_softmax matches log of softmax and survives large logits" {
  let x = @tensor.Tensor::from_data(
    [-2.0, -1.0, 1.0, 2.0],
    [2, 2],
    requires_grad=true,
  )
  let lp = log_softmax(x, dim=1)
  let s = softmax(x, dim=1)
  for i in 0..<4 {
    assert_true((lp.data[i] - @math.ln(s.data[i])).abs() < 1.0e-5)
  }
  check_grad(t => sum(log_softmax(t, dim=1)), x)
  // log(softmax(x)) underflows to -inf here; the direct form stays finite.
  let big = @tensor.Tensor::from_data([1000.0, 0.0, -1000.0, 0.0], [2, 2])
  let lb = log_softmax(big, dim=1)
  assert_true((lb.data[0] - 0.0).abs() < 1.0e-6)
  assert_true((lb.data[1] + 1000.0).abs() < 1.0e-3)
  assert_true((lb.data[2] + 1000.0).abs() < 1.0e-3)
  assert_true((lb.data[3] - 0.0).abs() < 1.0e-6)
}

///|
/// The tiled kernel processes 4x4 output blocks, so shapes that are not
/// multiples of four exercise the edge paths; compare against the textbook
/// triple loop.
fn assert_matmul_matches_naive(m : Int32, k : Int32, n : Int32) -> Unit raise {
  let a_vals = []
  for i in 0..<(m * k) {
    a_vals.push((i % 7).to_double() - 3.0)
  }
  let b_vals = []
  for i in 0..<(k * n) {
    b_vals.push((i % 5).to_double() - 2.0)
  }
  let a = @tensor.Tensor::from_data(a_vals, [m, k])
  let b = @tensor.Tensor::from_data(b_vals, [k, n])
  let c = matmul(a, b)
  for i in 0..<m {
    for j in 0..<n {
      let mut expected = 0.0
      for p in 0..<k {
        expected = expected + a_vals[i * k + p] * b_vals[p * n + j]
      }
      assert_true(
        (c.data[i * n + j] - expected).abs() < 1.0e-9,
        msg="matmul [\{m},\{k}]x[\{k},\{n}] mismatch at (\{i},\{j}): \{c.data[i * n + j]} vs \{expected}",
      )
    }
  }
}

///|
test "matmul tile edges" {
  assert_matmul_matches_naive(5, 3, 7)
  assert_matmul_matches_naive(3, 5, 5)
  assert_matmul_matches_naive(8, 8, 8)
  assert_matmul_matches_naive(1, 9, 1)
  assert_matmul_matches_naive(9, 1, 9)
}

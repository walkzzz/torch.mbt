///|
/// S170: the layers that own a weight judged nothing at construction.
///
/// `MaxPool2d` / `AvgPool2d` / `Embedding` / `GroupNorm` / `LayerNorm` /
/// `LSTMCell` / `GRUCell` / `Dropout` all refuse a meaningless size where the
/// size arrives. `Conv2d`, `Linear`, `BatchNorm2d` (and so `BatchNorm1d`) and
/// `MultiheadAttention`'s `embed_dim` did not — and a zero there is not caught
/// downstream, because zero is a *legal* tensor shape: `[out, 0]` has numel 0,
/// passes `numel`, divides fine in `Init::fans`, and multiplies.
fn ctor_message(f : () -> Unit raise) -> String {
  try {
    f()
    "<no error>"
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    @core.IndexOutOfBounds(m) => m
    _ => "<other error>"
  }
}

///|
test "Conv2d refuses a meaningless size at construction" {
  let in_channels = ctor_message(fn() raise { ignore(Conv2d::new(0, 8, 3)) })
  assert_true(in_channels == "Conv2d in_channels must be positive")
  let out_channels = ctor_message(fn() raise { ignore(Conv2d::new(3, 0, 3)) })
  assert_true(out_channels == "Conv2d out_channels must be positive")
  let kernel_zero = ctor_message(fn() raise { ignore(Conv2d::new(3, 8, 0)) })
  assert_true(kernel_zero == "Conv2d kernel must be positive")
  let kernel_negative = ctor_message(fn() raise {
    ignore(Conv2d::new(3, 8, -1))
  })
  assert_true(kernel_negative == "Conv2d kernel must be positive")
  let stride_zero = ctor_message(fn() raise {
    ignore(Conv2d::new(3, 8, 3, stride=0))
  })
  assert_true(stride_zero == "Conv2d stride must be positive")
  let padding_negative = ctor_message(fn() raise {
    ignore(Conv2d::new(3, 8, 3, padding=-1))
  })
  assert_true(padding_negative == "Conv2d padding must not be negative")
  // The legal shape still builds, with the kernel it was asked for.
  let layer = Conv2d::new(3, 8, 3)
  assert_true(layer.weight().shape == [8, 3, 3, 3])
}

///|
/// The reason `kernel_size = 0` had to be refused at construction rather than at
/// `apply`: an empty kernel accumulates nothing, so the convolution degenerates
/// into "broadcast the bias over a grid". The grid is also *larger* than the
/// input, because the output height is `padded_h - k + 1` and `k = 0` adds one
/// row and one column of reach. Constructed before this fix, that layer trained
/// — every cell holding the same constant.
test "a zero kernel would have widened the output, not failed" {
  let mut message = ""
  ignore(Conv2d::new(1, 1, 0)) catch {
    @core.InvalidArgument(m) => message = m
    _ => ()
  }
  assert_true(message == "Conv2d kernel must be positive")
  // What a 1x1 kernel does on the same input, for contrast: same size, and the
  // kernel is the whole multiply.
  let ok = Conv2d::new(1, 1, 1)
  assert_true(ok.apply(@tensor.ones([1, 1, 4, 4])).shape == [1, 1, 4, 4])
}

///|
test "Linear refuses empty feature counts" {
  let in_features = ctor_message(fn() raise { ignore(Linear::new(0, 4)) })
  assert_true(in_features == "Linear in_features must be positive")
  let out_features = ctor_message(fn() raise { ignore(Linear::new(4, 0)) })
  assert_true(out_features == "Linear out_features must be positive")
  let legal = Linear::new(4, 3)
  assert_true(legal.weight().shape == [3, 4])
}

///|
test "BatchNorm refuses zero features, both ranks" {
  let two_d = ctor_message(fn() raise { ignore(BatchNorm2d::new(0)) })
  assert_true(two_d == "BatchNorm2d needs a positive num_features, got 0")
  // BatchNorm1d delegates the arithmetic, but not the blame: its own message
  // names its own type, or the reader goes looking for a layer they never wrote.
  let one_d = ctor_message(fn() raise { ignore(BatchNorm1d::new(0)) })
  assert_true(one_d == "BatchNorm1d needs a positive num_features, got 0")
  let legal = BatchNorm1d::new(3)
  assert_true(legal.affine()[0].shape == [3])
}

///|
test "MultiheadAttention refuses a zero embed_dim" {
  // `0 % heads` is 0, so the divisibility test alone let this through.
  let embed_dim = ctor_message(fn() raise {
    ignore(MultiheadAttention::new(0, 2))
  })
  assert_true(
    embed_dim == "MultiheadAttention needs a positive embed_dim, got 0",
  )
  let heads = ctor_message(fn() raise { ignore(MultiheadAttention::new(6, 0)) })
  assert_true(heads == "MultiheadAttention needs at least one head")
}

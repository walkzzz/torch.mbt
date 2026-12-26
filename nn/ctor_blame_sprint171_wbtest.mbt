///|
/// S171: a judgement is only as good as the noun in it.
///
/// Two ways a correct judgement still misleads, both found in the layer that
/// wraps other layers:
///
/// 1. **Wrong argument.** `ffn_dim` defaults to 0, and 0 *means* "4 x embed_dim".
///    With `embed_dim = 0` the derived width is 0 too, so the ffn judgement fired
///    first: `TransformerBlock::new(0, 2)` answered "needs a positive ffn width",
///    about the one parameter the caller left at its default. Same shape as the
///    `accum` family in 0.1.325.
/// 2. **Wrong layer.** A bad `heads` reached `MultiheadAttention` and was reported
///    under that name; a bad `num_features` reached `BatchNorm2d` and was reported
///    under that name. The reader wrote the wrapper and has to be told about the
///    wrapper.
fn blame_message(f : () -> Unit raise) -> String {
  try {
    f()
    "<no error>"
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "<other error>"
  }
}

///|
test "TransformerBlock blames its own embed_dim, not the defaulted ffn width" {
  let zero = blame_message(fn() raise { ignore(TransformerBlock::new(0, 2)) })
  assert_true(zero == "TransformerBlock needs a positive embed_dim, got 0")
  let negative = blame_message(fn() raise {
    ignore(TransformerBlock::new(-4, 2))
  })
  assert_true(negative == "TransformerBlock needs a positive embed_dim, got -4")
  // An explicit bad ffn width still speaks for itself — the new judgement is
  // ordered ahead of it, not on top of it.
  let ffn = blame_message(fn() raise {
    ignore(TransformerBlock::new(8, 2, ffn_dim=-3))
  })
  assert_true(ffn == "TransformerBlock needs a positive ffn width")
}

///|
test "TransformerBlock blames its own heads, not MultiheadAttention's" {
  let heads = blame_message(fn() raise { ignore(TransformerBlock::new(8, 0)) })
  assert_true(heads == "TransformerBlock needs at least one head")
  // Divisibility is a relation between two of the wrapper's own arguments, so
  // the delegate's sentence ("embed_dim 6 must be divisible by heads 4") names
  // both correctly and is left alone.
  let uneven = blame_message(fn() raise { ignore(TransformerBlock::new(6, 4)) })
  assert_true(uneven == "embed_dim 6 must be divisible by heads 4")
}

///|
test "TransformerBlock still builds a legal block" {
  let block = TransformerBlock::new(8, 2)
  // ffn_dim = 0 means 4 x embed_dim, the default the judgement above protects.
  assert_true(block.apply(@tensor.zeros([1, 3, 8])).shape == [1, 3, 8])
}

///|
test "BatchNorm1d blames itself, though BatchNorm2d does the arithmetic" {
  let message = blame_message(fn() raise { ignore(BatchNorm1d::new(0)) })
  assert_true(message == "BatchNorm1d needs a positive num_features, got 0")
  // The delegate keeps its own sentence when it is the layer being built.
  let inner = blame_message(fn() raise { ignore(BatchNorm2d::new(0)) })
  assert_true(inner == "BatchNorm2d needs a positive num_features, got 0")
}

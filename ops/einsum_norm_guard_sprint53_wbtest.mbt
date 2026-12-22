///|
/// S53: the refusal surface of `einsum` and of the two normalisations.
///
/// `einsum`'s spec is parsed before any arithmetic, and each rejection is a
/// different kind of mistake, so each gets its own message: an operand count
/// (one, or more than two), a character that is not a letter, a dtype that does
/// not match, and an output label nothing carries. Collapsing them into one
/// "bad spec" would leave the caller to guess which of the five they hit --
/// and a spec is usually assembled from strings, so "which one" is the whole
/// question.
///
/// The normalisations are the simpler pair: `layer_norm` is defined over the last
/// dimension and `batch_norm` over `[N, C, H, W]`, and both take per-dimension
/// affine parameters whose length is a contract. A wrong length would otherwise
/// broadcast and scale the *first* channels only, which trains and reports
/// nothing unusual.

///|
test "einsum needs exactly two operands, one comma, and it says which" {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let one = try {
    ignore(einsum("ij->ji", a, b))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    one, "InvalidArgument: einsum accepts exactly two operands, got one",
  )
  let three = try {
    ignore(einsum("ij,jk,kl->il", a, b))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    three, "InvalidArgument: einsum accepts exactly two operands, got more",
  )
  // No arrow at all is reported before the operand count is even considered.
  let no_arrow = try {
    ignore(einsum("ij,jk", a, b))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    no_arrow, "InvalidArgument: einsum needs an explicit \"->\", got ij,jk",
  )
}

///|
test "a non-letter label, mismatched dtypes and a label nothing carries are named" {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  // `1` is an axis reference in some notations, and accepting it silently would
  // make the spec ambiguous; it is rejected with the offending character quoted.
  let digit = try {
    ignore(einsum("i1,jk->ik", a, b))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(digit, "InvalidArgument: einsum label '1' is not an ASCII letter")
  // Mixing dtypes is refused rather than promoted: the accumulation order that
  // makes f32 results reproducible does not survive a silent widening.
  let integers = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0],
    [2, 2],
    dtype=@core.DType::I32,
  )
  let mixed = try {
    ignore(einsum("ij,jk->ik", a, integers))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(mixed, "DTypeMismatch: einsum requires equal dtypes")
  // `z` appears in the output but in neither operand: the product would be over
  // nothing and the size lookup returns 0, which is exactly what is reported.
  let orphan = try {
    ignore(einsum("ij,jk->iz", a, b))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    orphan, "InvalidArgument: einsum output label 'z' is not in any operand",
  )
}

///|
test "layer_norm rejects a rank-0 input and mismatched affine parameters" {
  let scalar = @tensor.Tensor::from_data([1.0], [])
  let gamma = @tensor.Tensor::from_data([1.0], [1])
  let beta = @tensor.Tensor::from_data([0.0], [1])
  let rank = try {
    ignore(layer_norm(scalar, gamma, beta))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    rank, "InvalidArgument: layer_norm expects at least a rank-1 tensor",
  )
  // A [2, 3] input normalises over the last dim, so both parameters need 3
  // entries; two would scale only the first two features of each row.
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let short = @tensor.Tensor::from_data([1.0, 1.0], [2])
  let affine = try {
    ignore(layer_norm(x, short, beta))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    affine, "ShapeMismatch: layer_norm affine parameters must match the last dim",
  )
  // The unnormalised call still works, so the guard is not rejecting the shape.
  let ones = @tensor.Tensor::from_data([1.0, 1.0, 1.0], [3])
  let zeros = @tensor.Tensor::from_data([0.0, 0.0, 0.0], [3])
  let ok = layer_norm(x, ones, zeros)
  assert_eq(ok.shape[1], 3)
  // Row 0 is [1, 2, 3]: mean 2, variance 2/3, so the first entry is -1 / sqrt(2/3).
  assert_true((ok.data[0] + 1.224744871391589).abs() < 1.0e-5)
  assert_true(ok.data[1].abs() < 1.0e-6)
}

///|
test "batch_norm rejects a non-4-D input and mismatched channels" {
  // [N, C] looks like a batch of vectors, which is exactly the mistake: batch
  // norm is defined over the spatial axes and there would be nothing to average.
  let flat = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let gamma = @tensor.Tensor::from_data([1.0, 1.0], [2])
  let beta = @tensor.Tensor::from_data([0.0, 0.0], [2])
  let rank = try {
    ignore(batch_norm(flat, gamma, beta))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(rank, "InvalidArgument: batch_norm expects a 4-D tensor")
  // [1, 2, 2, 1]: two channels of two values each, so the statistics are the
  // hand-computable -1 / +1.
  let image = @tensor.Tensor::from_data([1.0, 5.0, 3.0, 7.0], [1, 2, 2, 1])
  let one = @tensor.Tensor::from_data([1.0], [1])
  let channels = try {
    ignore(batch_norm(image, one, beta))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    channels, "ShapeMismatch: batch_norm affine parameters must match channels",
  )
  // With the right length the call goes through and centres each channel.
  let out = batch_norm(image, gamma, beta)
  assert_eq(out.shape[3], 1)
  assert_true((out.data[0] + 1.0).abs() < 1.0e-4)
  assert_true((out.data[1] - 1.0).abs() < 1.0e-4)
}

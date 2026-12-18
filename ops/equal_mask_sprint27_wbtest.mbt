///|
/// S27: the equality mask that feeds `select`.
///
/// `equal_mask` is the one comparison operator in the library, and its job is
/// to produce the `condition` operand of `select` -- the standard way to apply
/// a causal or padding mask to attention scores. Two properties matter and
/// neither is visible from the type: the mask must broadcast the same way the
/// arithmetic operators do (otherwise a per-row mask cannot be compared against
/// a per-element tensor), and the mask must be a constant (a mask that carried
/// a gradient would send one back into the comparison, which is not a
/// differentiable operation).
///
/// The operator was exported but had no test at all before this file.

///|
test "equal_mask marks equal entries with one and the rest with zero" {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let b = @tensor.Tensor::from_data([1.0, 2.0, 4.0], [3])
  let mask = equal_mask(a, b)
  assert_eq(mask.shape, [3])
  // The middle entry is equal, so it survives the mask; 3.0 vs 4.0 does not.
  assert_eq(mask.data, [1.0, 1.0, 0.0])
}

///|
test "the mask broadcasts like the arithmetic operators" {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 1.0, 5.0, 3.0], [2, 3])
  let b = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let mask = equal_mask(a, b)
  assert_eq(mask.shape, [2, 3])
  // Row 0 matches the broadcast row everywhere; row 1 differs at two positions.
  assert_eq(mask.data, [1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
}

///|
test "the mask is a constant, whatever the operands were" {
  let a = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let b = @tensor.Tensor::from_data([1.0, 9.0], [2], requires_grad=true)
  let mask = equal_mask(a, b)
  // A comparison has no derivative, so it must not join the graph even when
  // both operands do -- otherwise backward would look for a gradient of a mask.
  assert_false(mask.requires_grad)
  assert_eq(mask.grad, None)
  // Neither DType nor Device implements Debug, so compare their printed forms.
  assert_eq(mask.dtype.to_str(), "f32")
  assert_eq(mask.device.to_str(), "cpu")
}

///|
test "the mask drives select, and the gradient follows the branch taken" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  let pad = @tensor.full([1, 3], -1.0e9, requires_grad=true)
  let keep = @tensor.Tensor::from_data([1.0, 0.0, 1.0], [3])
  let mask = equal_mask(keep, @tensor.ones([3]))
  assert_eq(mask.data, [1.0, 0.0, 1.0])
  let out = select(mask, x, pad)
  assert_eq(out.shape, [1, 3])
  assert_eq(out.data, [1.0, -1.0e9, 3.0])
  sum(out).backward()
  // The masked position went to `pad`, so its unit gradient lands there.
  assert_eq(x.grad.unwrap(), [1.0, 0.0, 1.0])
  assert_eq(pad.grad.unwrap(), [0.0, 1.0, 0.0])
}

///|
test "a mask cannot be built from operands of different types" {
  let a = @tensor.Tensor::from_data([1.0, 2.0], [2])
  let b = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.I32)
  let err = try {
    let _ = equal_mask(a, b)
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(err, "DTypeMismatch: operands have different dtypes: f32 vs i32")
}

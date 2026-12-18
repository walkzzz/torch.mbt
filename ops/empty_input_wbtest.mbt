///|
/// Empty and single-element tensors are the shapes a training run actually
/// reaches at its edges: a validation split with no rows, a batch whose
/// trailing dimension collapsed, a one-class metric. The reductions had never
/// been asked about them, and three of them answered by panicking
/// (`data[0]` on an empty buffer), while `mean` answered `NaN`.
///
/// The behaviour is now explicit: `sum` keeps its additive identity, and every
/// reduction whose value is undefined on an empty set raises with the shape in
/// the message instead of panicking or returning a NaN that poisons the loss.
fn empty_text(f : () -> @tensor.Tensor raise @core.TorchError) -> String {
  try {
    ignore(f())
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    @core.ShapeMismatch(m) => m
    _ => "wrong error type"
  }
}

///|
test "sum absorbs the empty case while mean refuses it" {
  let zero_rows : @tensor.Tensor = @tensor.zeros([0])
  assert_eq(sum(zero_rows).data[0], 0.0)
  assert_eq(
    empty_text(() => mean(zero_rows)),
    "mean of an empty tensor is undefined, got shape [0]",
  )
  // A trailing empty dimension is empty too, and the message keeps the shape.
  let trailing : @tensor.Tensor = @tensor.zeros([2, 0])
  assert_eq(sum(trailing).data[0], 0.0)
  assert_eq(
    empty_text(() => mean(trailing)),
    "mean of an empty tensor is undefined, got shape [2, 0]",
  )
}

///|
test "max min and argmax refuse an empty tensor instead of panicking" {
  let zero_rows : @tensor.Tensor = @tensor.zeros([0])
  assert_eq(
    empty_text(() => max(zero_rows)),
    "max of an empty tensor is undefined, got shape [0]",
  )
  assert_eq(
    empty_text(() => min(zero_rows)),
    "min of an empty tensor is undefined, got shape [0]",
  )
  assert_eq(
    empty_text(() => argmax(zero_rows)),
    "argmax of an empty tensor is undefined, got shape [0]",
  )
  // A trailing empty dimension reads the same way.
  assert_eq(
    empty_text(() => max(@tensor.zeros([3, 0]))),
    "max of an empty tensor is undefined, got shape [3, 0]",
  )
}

///|
test "mean_dim refuses an empty dimension and names it" {
  let trailing : @tensor.Tensor = @tensor.zeros([2, 0])
  assert_eq(
    empty_text(() => mean_dim(trailing, 1)),
    "mean_dim of an empty dimension is undefined, got shape [2, 0] at dim 1",
  )
  // Averaging over the non-empty axis stays legal: two rows of nothing.
  let over_rows = mean_dim(trailing, 0)
  assert_eq(over_rows.shape.length(), 1)
  assert_eq(over_rows.shape[0], 0)
  assert_eq(over_rows.numel(), 0)
  // sum_dim over an empty axis is the additive identity, not an error.
  let summed = sum_dim(@tensor.zeros([0]), 0)
  assert_eq(summed.data[0], 0.0)
  assert_eq(summed.shape.length(), 0)
}

///|
test "a one-element tensor reduces to itself" {
  let one : @tensor.Tensor = @tensor.Tensor::from_data([3.0], [1])
  assert_eq(sum(one).data[0], 3.0)
  assert_eq(mean(one).data[0], 3.0)
  assert_eq(max(one).data[0], 3.0)
  assert_eq(min(one).data[0], 3.0)
  assert_eq(argmax(one).data[0], 0.0)
  // The same holds when the single element is the innermost of a [1, 1] shape.
  let square : @tensor.Tensor = @tensor.Tensor::from_data([-2.5], [1, 1])
  assert_eq(max(square).data[0], -2.5)
  assert_eq(min(square).data[0], -2.5)
  assert_eq(mean(square).data[0], -2.5)
}

///|
test "broadcasting aligns the trailing dimensions" {
  let grid : @tensor.Tensor = @tensor.ones([2, 3])
  let row : @tensor.Tensor = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
  let wide = add(grid, row)
  assert_eq(wide.shape[0], 2)
  assert_eq(wide.shape[1], 3)
  assert_eq(wide.data, [2.0, 3.0, 4.0, 2.0, 3.0, 4.0])
  // A [2, 1] operand broadcasts along the wide axis.
  let column : @tensor.Tensor = @tensor.ones([2, 1])
  let tall = add(column, row)
  assert_eq(tall.shape[0], 2)
  assert_eq(tall.shape[1], 3)
  assert_eq(tall.data, [2.0, 3.0, 4.0, 2.0, 3.0, 4.0])
  // A rank-0 operand broadcasts to every element.
  let scalared = add(grid, @tensor.scalar(2.0))
  assert_eq(scalared.shape[0], 2)
  assert_eq(scalared.shape[1], 3)
  assert_eq(scalared.data, [3.0, 3.0, 3.0, 3.0, 3.0, 3.0])
  // Multiplication keeps the same rule.
  let scaled = mul(
    @tensor.scalar(3.0),
    @tensor.Tensor::from_data([1.0, 2.0], [2]),
  )
  assert_eq(scaled.shape[0], 2)
  assert_eq(scaled.data, [3.0, 6.0])
}

///|
test "a mismatched broadcast names both shapes" {
  let grid : @tensor.Tensor = @tensor.ones([2, 3])
  assert_eq(
    empty_text(() => add(grid, @tensor.Tensor::from_data([1.0, 2.0], [2]))),
    "cannot broadcast shapes [2, 3] and [2]",
  )
  assert_eq(
    empty_text(() => add(grid, @tensor.ones([2, 3, 4]))),
    "cannot broadcast shapes [2, 3] and [2, 3, 4]",
  )
  // Two operands of different rank where the longer one is not a suffix.
  assert_eq(
    empty_text(() => add(@tensor.ones([3, 1]), @tensor.ones([2, 3]))),
    "cannot broadcast shapes [3, 1] and [2, 3]",
  )
}

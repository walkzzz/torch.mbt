///|
/// `at` / `set_at` / `flat_index` are how a caller reads a single cell, and they
/// had no tests at all: every existing assertion went through whole-tensor
/// helpers, so the bounds checks and the dtype cast on the way in were unverified.
fn index_message(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.IndexOutOfBounds(m) => m
    _ => "wrong error type"
  }
}

///|
test "at and set_at address row-major offsets" {
  let x = Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  assert_eq(x.at([0, 0]), 1.0)
  assert_eq(x.at([0, 2]), 3.0)
  assert_eq(x.at([1, 0]), 4.0)
  // The last cell is index 5 in storage order.
  assert_eq(x.at([1, 2]), 6.0)
  x.set_at([1, 2], 60.0)
  assert_eq(x.data[5], 60.0)
  assert_eq(x.at([1, 2]), 60.0)
  x.set_at([0, 1], -2.0)
  assert_eq(x.data[1], -2.0)
}

///|
test "an index list of the wrong length is refused with both counts" {
  let x = Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  assert_eq(index_message(() => ignore(x.at([0]))), "expected 2 indices, got 1")
  assert_eq(
    index_message(() => ignore(x.at([0, 0, 0]))),
    "expected 2 indices, got 3",
  )
  // The write path goes through the same check, so a bad index cannot land in
  // the wrong cell.
  assert_eq(
    index_message(() => x.set_at([0], 1.0)),
    "expected 2 indices, got 1",
  )
}

///|
test "each dimension is bounds checked on its own" {
  let x = Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  assert_eq(
    index_message(() => ignore(x.at([2, 0]))),
    "index 2 out of range for dim 0 of size 2",
  )
  // A negative index is refused rather than counting from the end.
  assert_eq(
    index_message(() => ignore(x.at([0, -1]))),
    "index -1 out of range for dim 1 of size 3",
  )
  assert_eq(
    index_message(() => ignore(x.at([1, 3]))),
    "index 3 out of range for dim 1 of size 3",
  )
}

///|
test "set_at casts through the tensor dtype, not around it" {
  // 2^24 + 1 is not representable in f32: the stored value must be 2^24.
  let f32 = Tensor::from_data([0.0], [1])
  f32.set_at([0], 16777217.0)
  assert_eq(f32.at([0]), 16777216.0)
  // An integer tensor truncates instead, which shows the cast is the dtype's and
  // not something `set_at` decides on its own.
  let ints = Tensor::from_data([0.0], [1], dtype=@core.I32)
  ints.set_at([0], 2.7)
  assert_eq(ints.at([0]), 2.0)
  ints.set_at([0], -2.7)
  assert_eq(ints.at([0]), -2.0)
}

///|
test "a transpose is a contiguous copy that does not alias the source" {
  let x = Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let t = x.transpose(0, 1)
  assert_eq(t.shape, [3, 2])
  // Materialised, so it reports contiguous and reads through plain offsets.
  assert_true(t.is_contiguous())
  assert_true(x.is_contiguous())
  assert_eq(t.at([0, 1]), 4.0)
  assert_eq(t.at([2, 1]), 6.0)
  // And it is a copy: writing through the view must not reach the source.
  t.set_at([0, 1], 99.0)
  assert_eq(x.at([1, 0]), 4.0)
}

///|
test "set_name and requires_grad_ return the tensor they changed" {
  let x = Tensor::from_data([1.0, 2.0], [2])
  assert_true(!x.requires_grad)
  let same = x.set_name("weight").requires_grad_(true)
  // Builder style: the same object comes back, already updated.
  assert_eq(same.name, "weight")
  assert_true(same.requires_grad)
  assert_eq(same.rank(), 1)
}

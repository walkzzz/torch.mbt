///|
/// `unsqueeze` and `squeeze` are the two shape edits the pooling and attention
/// code reach for, and neither had a test; `cat` had no test and, as the last
/// test below shows, no guard on its trailing dimensions either.
test "unsqueeze inserts a unit axis wherever it is asked" {
  let x = Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  let front = x.unsqueeze(0)
  assert_eq(front.shape, [1, 2, 3])
  let middle = x.unsqueeze(1)
  assert_eq(middle.shape, [2, 1, 3])
  let back = x.unsqueeze(2)
  assert_eq(back.shape, [2, 3, 1])
  // The three insertions are views of the same buffer, so every one of them
  // must read back in the original order.
  for i in 0..<6 {
    assert_eq(front.flatten().get1(i), x.flatten().get1(i))
    assert_eq(middle.flatten().get1(i), x.flatten().get1(i))
    assert_eq(back.flatten().get1(i), x.flatten().get1(i))
  }
}

///|
test "unsqueeze rejects an axis past the new rank" {
  let x = ones([2, 3])
  let rejected = try {
    ignore(x.unsqueeze(3))
    false
  } catch {
    @core.InvalidArgument(msg) => msg == "unsqueeze dimension out of range"
    _ => false
  }
  assert_true(rejected)
}

///|
test "squeeze drops every unit axis and keeps the rest" {
  let x = Tensor::from_data([1.0, 2.0, 3.0], [1, 3, 1])
  let flat = x.squeeze()
  assert_eq(flat.shape, [3])
  assert_eq(flat.get1(0), 1.0)
  assert_eq(flat.get1(2), 3.0)
  // A tensor with no unit axis is returned unchanged rather than becoming a
  // scalar, which is what an empty product would otherwise give.
  let untouched = ones([2, 3]).squeeze()
  assert_eq(untouched.shape, [2, 3])
}

///|
test "cat joins along the first axis in argument order" {
  let a = Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = Tensor::from_data([5.0, 6.0], [1, 2])
  let joined = cat([a, b])
  assert_eq(joined.shape, [3, 2])
  assert_eq(joined.get2(0, 0), 1.0)
  assert_eq(joined.get2(1, 1), 4.0)
  assert_eq(joined.get2(2, 0), 5.0)
  assert_eq(joined.get2(2, 1), 6.0)
}

///|
test "cat rejects an empty argument list" {
  let rejected = try {
    let empty : Array[Tensor] = []
    ignore(cat(empty))
    false
  } catch {
    @core.InvalidArgument(msg) => msg == "cat expects at least one tensor"
    _ => false
  }
  assert_true(rejected)
}

///|
test "cat rejects tensors of different ranks" {
  let a = ones([2, 2])
  let b = ones([2])
  let rejected = try {
    ignore(cat([a, b]))
    false
  } catch {
    @core.ShapeMismatch(msg) => msg == "cat requires equal ranks"
    _ => false
  }
  assert_true(rejected)
}

///|
/// This test is why the guard exists: before it, joining `[2, 2]` with `[1, 3]`
/// returned a well-shaped `[3, 2]` tensor whose second row was silently dropped
/// and whose first row held the wrong columns.  A shape check that only looks at
/// the rank cannot see this.
test "cat rejects tensors that disagree on a trailing dimension" {
  let a = Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let b = Tensor::from_data([5.0, 6.0, 7.0], [1, 3])
  let rejected = try {
    ignore(cat([a, b]))
    false
  } catch {
    @core.ShapeMismatch(msg) => msg == "cat requires equal trailing dimensions"
    _ => false
  }
  assert_true(rejected)
}

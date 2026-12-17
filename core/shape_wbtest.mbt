///|
test "numel multiplies dimensions and refuses negatives" {
  assert_true(numel([2, 3, 4]) == 24)
  assert_true(numel([5]) == 5)
  // The scalar case: the empty product is one.
  assert_true(numel([]) == 1)
  // A zero-length dimension collapses the whole thing to zero.
  assert_true(numel([2, 0, 3]) == 0)
  let mut message = ""
  let mut kind_is_argument = false
  ignore(numel([2, -3])) catch {
    InvalidArgument(m) => {
      kind_is_argument = true
      message = m
    }
    _ => ()
  }
  assert_true(kind_is_argument)
  assert_true(message == "negative dimension in shape")
}

///|
test "contiguous strides count from the right" {
  assert_true(contiguous_strides([2, 3, 4]) == [12, 4, 1])
  assert_true(contiguous_strides([5]) == [1])
  assert_true(contiguous_strides([]) == [])
  // Inner dimension zero gives an outer stride of zero, not an error.
  assert_true(contiguous_strides([2, 0]) == [0, 1])
}

///|
test "broadcast aligns trailing dimensions and widens ones" {
  // The shorter operand is read right aligned.
  assert_true(broadcast_shape([2, 3], [3]) == [2, 3])
  assert_true(broadcast_shape([2, 1], [1, 3]) == [2, 3])
  assert_true(broadcast_shape([], [2, 3]) == [2, 3])
  assert_true(broadcast_shape([4, 2, 3], [2, 1]) == [4, 2, 3])
  // Equal ranks that agree pass through unchanged.
  assert_true(broadcast_shape([2, 3], [2, 3]) == [2, 3])
}

///|
test "broadcast reports the pair it could not reconcile" {
  let mut message = ""
  let mut kind_is_shape = false
  ignore(broadcast_shape([2, 3], [4])) catch {
    ShapeMismatch(m) => {
      kind_is_shape = true
      message = m
    }
    _ => ()
  }
  assert_true(kind_is_shape)
  // The message names both operands in their rendered form, so a user can
  // find the offending call site without a debugger.
  assert_true(message == "cannot broadcast shapes [2, 3] and [4]")
}

///|
test "shape_to_str separates dimensions with a comma and a space" {
  assert_true(shape_to_str([]) == "[]")
  assert_true(shape_to_str([7]) == "[7]")
  // The separator only appears from the second dimension onwards.
  assert_true(shape_to_str([1, 2, 3]) == "[1, 2, 3]")
}

///|
test "unravel_index walks the row-major digits" {
  assert_true(unravel_index(5, [2, 3]) == [1, 2])
  assert_true(unravel_index(0, [2, 3]) == [0, 0])
  // Three dimensions, last index of the buffer.
  assert_true(unravel_index(23, [2, 3, 4]) == [1, 2, 3])
  assert_true(unravel_index(7, [4, 2, 3]) == [1, 0, 1])
}

///|
test "reduce_grad_to_shape copies when nothing was broadcast" {
  let grad = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let same = reduce_grad_to_shape(grad, [2, 3], [2, 3])
  assert_true(same == grad)
  // A copy, not the same buffer: mutating the result must not touch the input.
  same[0] = 99.0
  assert_true(grad[0] == 1.0)
}

///|
test "reduce_grad_to_shape sums the axes that were widened" {
  let grad = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  // [2, 3] back to [3]: add the two rows.
  assert_true(reduce_grad_to_shape(grad, [2, 3], [3]) == [5.0, 7.0, 9.0])
  // [2, 3] back to [2, 1]: add the three columns.
  assert_true(reduce_grad_to_shape(grad, [2, 3], [2, 1]) == [6.0, 15.0])
  // [2, 3] back to [1]: a scalar gradient is the total.
  assert_true(reduce_grad_to_shape(grad, [2, 3], [1]) == [21.0])
  // A single row reduces to itself: nothing to add along the widened axis.
  assert_true(reduce_grad_to_shape(grad, [1, 3], [3]) == [1.0, 2.0, 3.0])
}

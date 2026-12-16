///|
test "take rows copies whole rows in the requested order" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])
  let y = take_rows(x, [2, 0])
  assert_eq(y.shape, [2, 2])
  assert_eq(y.get2(0, 0), 5.0)
  assert_eq(y.get2(0, 1), 6.0)
  assert_eq(y.get2(1, 0), 1.0)
  assert_eq(y.get2(1, 1), 2.0)
}

///|
test "take rows keeps trailing dimensions" {
  let x = @tensor.zeros([4, 3, 2])
  let y = take_rows(x, [1, 1, 3])
  assert_eq(y.shape, [3, 3, 2])
}

///|
test "take rows accumulates gradient for repeated indices" {
  let x = @tensor.Tensor::from_data(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [3, 2],
    requires_grad=true,
  )
  let y = take_rows(x, [0, 0, 2])
  sum(y).backward()
  match x.grad {
    None => fail("gradient missing")
    Some(g) => {
      assert_eq(g[0], 2.0)
      assert_eq(g[1], 2.0)
      assert_eq(g[2], 0.0)
      assert_eq(g[3], 0.0)
      assert_eq(g[4], 1.0)
      assert_eq(g[5], 1.0)
    }
  }
}

///|
test "take rows rejects an out of range index" {
  let x = @tensor.zeros([2, 3])
  let mut rejected = false
  ignore(take_rows(x, [0, 2])) catch {
    _ => rejected = true
  }
  assert_true(rejected)
  let mut rejected_negative = false
  ignore(take_rows(x, [-1])) catch {
    _ => rejected_negative = true
  }
  assert_true(rejected_negative)
}

///|
test "take rows with an empty index list is an empty batch" {
  let x = @tensor.zeros([4, 3])
  let none : Array[Int32] = []
  let y = take_rows(x, none)
  assert_eq(y.shape, [0, 3])
  assert_eq(y.numel(), 0)
}

///|
test "take rows rejects a scalar" {
  let scalar = @tensor.Tensor::from_data([1.0], [])
  let mut rejected = false
  ignore(take_rows(scalar, [0])) catch {
    _ => rejected = true
  }
  assert_true(rejected)
}

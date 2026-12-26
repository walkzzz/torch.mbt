///|
/// S63: an index tensor has to hold integers, and `embedding_gather` was the one
/// lookup that never said so.
///
/// `gather` has refused `1.5` and `NaN` since sprint 52, but `embedding_gather`
/// went straight through `Double::to_int`, which truncates toward zero and maps
/// `NaN` to `0`. A token id of `3.5` therefore read row 3, and a divergence that
/// turned an id into `NaN` silently read row 0 -- a wrong embedding and, through
/// the backward pass, a gradient accumulated into row 0.
test "embedding_gather refuses a non-integer index" {
  let table = @tensor.Tensor::from_data(
    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    [4, 2],
  )
  assert_eq(
    ops_guard_message(() => {
      ignore(embedding_gather(table, @tensor.Tensor::from_data([3.5], [1])))
    }),
    "InvalidArgument: embedding index 3.5 is not an integer",
  )
  assert_eq(
    ops_guard_message(() => {
      ignore(
        embedding_gather(table, @tensor.Tensor::from_data([0.0 / 0.0], [1])),
      )
    }),
    "InvalidArgument: embedding index NaN is not an integer",
  )
  assert_eq(
    ops_guard_message(() => {
      ignore(embedding_gather(table, @tensor.Tensor::from_data([-0.5], [1])))
    }),
    "InvalidArgument: embedding index -0.5 is not an integer",
  )
}

///|
test "embedding_gather still reads whole indices, and refuses the ones outside the table" {
  let table = @tensor.Tensor::from_data(
    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    [4, 2],
  )
  let y = embedding_gather(table, @tensor.Tensor::from_data([2.0, 0.0], [2]))
  assert_eq(y.data, [4.0, 5.0, 0.0, 1.0])
  assert_eq(
    ops_guard_message(() => {
      ignore(embedding_gather(table, @tensor.Tensor::from_data([4.0], [1])))
    }),
    "IndexOutOfBounds: embedding index 4 outside [0, 4)",
  )
  assert_eq(
    ops_guard_message(() => {
      ignore(embedding_gather(table, @tensor.Tensor::from_data([-1.0], [1])))
    }),
    "IndexOutOfBounds: embedding index -1 outside [0, 4)",
  )
}

///|
/// The boundary before the guard runs: `+inf` is not an integer either, but it
/// already failed as out of range, and the message says so. Keeping that shape
/// means a token id of `inf` keeps reporting a range problem, not a type one.
///
/// The message quotes `Infinity`, not `2147483647`. It used to quote the latter:
/// the range test sat *after* `to_int`, which saturates, so the caller who wrote
/// `inf` was told about a number they never wrote. The test had pinned the
/// saturator's output as if it were the contract. Judging range in the `Double`
/// domain fixes both the message and the fact that the test was measuring
/// `to_int` instead of the index.
test "embedding_gather reports an infinite index as out of range" {
  let table = @tensor.Tensor::from_data([0.0, 1.0], [1, 2])
  assert_eq(
    ops_guard_message(() => {
      ignore(
        embedding_gather(table, @tensor.Tensor::from_data([1.0 / 0.0], [1])),
      )
    }),
    "IndexOutOfBounds: embedding index Infinity outside [0, 1)",
  )
}

///|
test "the embedding gradient lands on the rows the indices named" {
  let table = @tensor.Tensor::from_data(
    [0.0, 1.0, 2.0, 3.0],
    [2, 2],
    requires_grad=true,
  )
  let y = embedding_gather(table, @tensor.Tensor::from_data([1.0, 1.0], [2]))
  sum(y).backward()
  match table.grad {
    Some(g) => assert_eq(g, [0.0, 0.0, 2.0, 2.0])
    None => fail("embedding_gather produced no gradient")
  }
}

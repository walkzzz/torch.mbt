///|
/// S202: `NaN` is the largest value for `topk`, in both directions.
///
/// Before 0.1.358 the sort compared with bare `>` / `<` / `==`. `NaN` answers
/// false to all three, so it slid left past every finite value and was then
/// pushed back right by the next one: `[1, NaN, 2]` and `[NaN, 1, 2]` both came
/// back as values `[2, NaN, 1]`. `docs/limits.md` described that as "按索引顺序
/// 退化排列", which no input in this file ever produced.
///
/// The rule now matches `max` / `argmax`, which propagate NaN: it is larger than
/// every number and equal to itself, and equal NaNs keep their index order.
test "topk treats NaN as the largest value in both directions" {
  let nan = 0.0 / 0.0
  let t = @tensor.Tensor::from_data([1.0, nan, 2.0], [3])
  let largest = topk(t, 3)
  // NaN first, then the finite values descending.
  assert_eq(largest.indices, [1, 2, 0])
  assert_true(largest.values.data[0].is_nan())
  assert_eq(largest.values.data[1], 2.0)
  assert_eq(largest.values.data[2], 1.0)
  // ... and last when the smallest are wanted. Same tensor, same comparison.
  let smallest = topk(t, 3, largest=false)
  assert_eq(smallest.indices, [0, 2, 1])
  assert_eq(smallest.values.data[0], 1.0)
  assert_eq(smallest.values.data[1], 2.0)
  assert_true(smallest.values.data[2].is_nan())
}

///|
/// A NaN at either end of the line is the same value now: position no longer
/// decides whether it wins. Measured before 0.1.358, the two spellings disagreed
/// with each other depending on which way the insertion happened to walk.
test "a NaN at the front and at the end rank the same" {
  let nan = 0.0 / 0.0
  let front = topk(@tensor.Tensor::from_data([nan, 1.0, 2.0], [3]), 3)
  let back = topk(@tensor.Tensor::from_data([1.0, 2.0, nan], [3]), 3)
  assert_eq(front.indices, [0, 2, 1])
  assert_eq(back.indices, [2, 1, 0])
  // Both picked NaN first; only the finite tail differs, and it is descending.
  assert_true(front.values.data[0].is_nan())
  assert_true(back.values.data[0].is_nan())
  assert_eq(front.values.data[1], 2.0)
  assert_eq(back.values.data[1], 2.0)
}

///|
/// Several NaNs keep their index order among themselves — the tie rule that makes
/// the whole ranking stable has to cover them too, and `NaN == NaN` is false.
test "several NaNs keep their index order" {
  let nan = 0.0 / 0.0
  let t = @tensor.Tensor::from_data([nan, 0.5, nan], [3])
  let r = topk(t, 3)
  assert_eq(r.indices, [0, 2, 1])
  assert_true(r.values.data[0].is_nan())
  assert_true(r.values.data[1].is_nan())
  assert_eq(r.values.data[2], 0.5)
}

///|
/// The gradient still lands on the selected slots: a NaN that now wins must not
/// take the gradient of the finite value it displaced.
test "the NaN ranking still routes the gradient to the selected positions" {
  let nan = 0.0 / 0.0
  let x = @tensor.Tensor::from_data([1.0, nan, 2.0], [3], requires_grad=true)
  let picked = topk(x, 2)
  sum(picked.values).backward()
  match x.grad_tensor() {
    Some(g) => {
      assert_eq(g.get1(0), 0.0)
      assert_eq(g.get1(1), 1.0)
      assert_eq(g.get1(2), 1.0)
    }
    None => assert_true(false)
  }
}

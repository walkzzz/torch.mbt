///|
/// `cat` built its output with `Tensor::from_data`, which starts a fresh tape
/// rather than linking one: the joined tensor came back with
/// `requires_grad = false` even when every chunk required a gradient, and
/// `backward()` on it raised `backward() called on a tensor that does not
/// require grad`. `concat` on the same two chunks answers 2 for each element --
/// both uses of `x` count.
test "cat routes a gradient back into every chunk" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3], requires_grad=true)
  let joined = @tensor.cat([x, x])
  assert_true(joined.requires_grad)
  sum(joined).backward()
  match x.grad_tensor() {
    Some(g) => {
      assert_eq(g.shape, [3])
      assert_eq(g.get1(0), 2.0)
      assert_eq(g.get1(1), 2.0)
      assert_eq(g.get1(2), 2.0)
    }
    None => assert_true(false)
  }
}

///|
/// Asymmetric weights catch a backward pass that assigns slices in the wrong
/// order or forgets one: with `w` masked per chunk, chunk 0 must receive 1 and
/// chunk 1 must receive 1 only for the columns it contributed.
test "cat sends each slice of the incoming gradient to its own chunk" {
  let a = @tensor.Tensor::from_data([1.0, 2.0], [1, 2], requires_grad=true)
  let b = @tensor.Tensor::from_data([3.0, 4.0], [1, 2], requires_grad=true)
  let joined = @tensor.cat([a, b])
  let weights = @tensor.Tensor::from_data([10.0, 20.0, 30.0, 40.0], [2, 2])
  sum(mul(joined, weights)).backward()
  match (a.grad_tensor(), b.grad_tensor()) {
    (Some(ga), Some(gb)) => {
      assert_eq(ga.get2(0, 0), 10.0)
      assert_eq(ga.get2(0, 1), 20.0)
      assert_eq(gb.get2(0, 0), 30.0)
      assert_eq(gb.get2(0, 1), 40.0)
    }
    _ => assert_true(false)
  }
}

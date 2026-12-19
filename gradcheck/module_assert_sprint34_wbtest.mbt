///|
/// S34: the module check that raises, and the zero vector for an unused parameter.
///
/// `check_module` returns a table so a caller can see every tensor; the raising
/// wrapper is a different contract and was the untested half. Two things matter
/// about it: it reports *which* tensor failed (index and shape, not just
/// "failed"), and it stops at the first one, because a module with a bad branch
/// usually has exactly one wrong tensor.
///
/// The second property is subtler. A parameter the loss never touches has no
/// gradient at all -- `backward` leaves `grad` as `None`, not as zeros. Comparing
/// an empty vector against the numeric side would silently skip it, so the check
/// substitutes an explicit zero vector. That keeps the row present and passing,
/// which is the honest outcome: perturbing an unused parameter really does not
/// move the loss, and the check cannot claim more than that.

///|
fn sprint34_mlp() -> &@nn.Module raise @core.TorchError {
  @nn.Sequential::new([
    @nn.Linear::new(2, 3, seed=3401),
    @nn.ReLU::new(),
    @nn.Linear::new(3, 1, seed=3402),
  ])
}

///|
test "the raising wrapper returns the number of parameter tensors it checked" {
  let model = sprint34_mlp()
  let x = @tensor.Tensor::from_data([1.0, 2.0, -1.0, 0.5], [2, 2])
  // The target sits far from the output on purpose: gradients above one in
  // magnitude take the relative-error branch that scales by the numeric value
  // instead of by one, which a tiny loss never reaches.
  let target = @tensor.Tensor::from_data([9.0, -7.0], [2, 1])
  let checked = assert_module_check(model, () => {
    @ops.mse_loss(model.forward(x), target)
  })
  // Two Linears, weight and bias each.
  assert_eq(checked, 4)
}

///|
test "a failure names the tensor and stops there" {
  let model = sprint34_mlp()
  let x = @tensor.Tensor::from_data([1.0, 2.0, -1.0, 0.5], [2, 2])
  let target = @tensor.Tensor::from_data([9.0, -7.0], [2, 1])
  // Both tolerances are negative. A negative `atol` alone is not enough: the
  // report also accepts a small *relative* error, and a correct module's relative
  // error is tiny, so the module would still pass.
  let message = try {
    ignore(
      assert_module_check(
        model,
        () => @ops.mse_loss(model.forward(x), target),
        atol=-1.0,
        rtol=-1.0,
      ),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_true(
    message.contains("module gradcheck failed at param 0 [3, 2]: max_abs="),
  )
  assert_true(message.contains(", max_rel="))
}

///|
test "a parameter the loss never reads is compared against zeros, not skipped" {
  let model = sprint34_mlp()
  let params = model.parameters()
  // The loss is built from the first weight tensor directly, so the other three
  // parameters never enter the graph and `backward` leaves their `grad` as `None`.
  // The loss still requires grad, which is the difference between this case and
  // "the loss ignores the model altogether" (that one cannot be differentiated
  // at all, and `backward` refuses it).
  let target = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])
  let rows = check_module(model, () => @ops.mse_loss(params[0], target))
  assert_eq(rows.length(), 4)
  assert_eq(rows[0].name(), "param 0 [3, 2]")
  assert_true(rows[0].ok())
  // The untouched tensors are present with both sides exactly zero: a skipped
  // tensor would shorten the table, which is how "wired nothing" would hide.
  for i in 1..<4 {
    assert_eq(rows[i].report().max_abs_error, 0.0)
    assert_true(rows[i].ok())
  }
  // And nothing was left behind: the analysis zeroes gradients on the way out.
  for p in params {
    assert_true(p.grad is None)
  }
}

///|
test "a frozen parameter is refused before the perturbation starts" {
  let model = sprint34_mlp()
  let params = model.parameters()
  params[0].set_requires_grad(false)
  let x = @tensor.Tensor::from_data([1.0, 2.0, -1.0, 0.5], [2, 2])
  let target = @tensor.Tensor::from_data([9.0, -7.0], [2, 1])
  let message = try {
    ignore(check_module(model, () => @ops.mse_loss(model.forward(x), target)))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    message, "InvalidArgument: check_module needs parameters with requires_grad=true",
  )
  // The same sentence guards the raising wrapper, before any work is done.
  let wrapped = try {
    ignore(
      assert_module_check(model, () => @ops.mse_loss(model.forward(x), target)),
    )
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    wrapped, "InvalidArgument: check_module needs parameters with requires_grad=true",
  )
}

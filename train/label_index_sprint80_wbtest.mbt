///|
/// S80: the metrics and the confusion matrix read labels with `to_int` and never
/// ask whether the label was a whole number.
///
/// S79 fixed the two losses, where `-0.5` slipped past a range test that ran on
/// the truncated zero. The same read happens in three more places, and one of
/// them produces a *better-looking* number rather than an error:
///
/// - `accuracy([0], [-0.5])` returned `1.0` -- a label that names no class was
///   counted as a hit on class 0;
/// - `top_k_accuracy` did the same through `contains`;
/// - `confusion_matrix` filed that row under class 0, and since `class0_model`
///   predicts class 0, a broken label became a correct prediction.
///
/// `confusion_matrix` is the reachable one: the drivers validate their labels in
/// the loss before they get to accuracy, but `confusion_matrix` never computes a
/// loss -- it only reads the logits -- so nothing upstream had checked.
///
/// The rule and the sentence are the same as the losses': `1.5` and `-0.5` raise
/// `... target class <value> is not an integer`. Whole-number labels -- including
/// `I32` targets, the normal case -- keep scoring exactly as before, and the
/// negative-whole-label paths keep their existing sentences (`target class -1
/// outside [0, 2)` is pinned by an earlier test).

///|
test "accuracy does not count a fractional label as a hit on class zero" {
  let target = @tensor.Tensor::from_data([-0.5], [1])
  let msg = try {
    ignore(accuracy([0], target))
    ""
  } catch {
    e => e.to_str()
  }
  // Before: 1.0 -- the label named no class and still scored.
  assert_eq(
    msg, "InvalidArgument: accuracy target class -0.5 is not an integer",
  )
}

///|
test "accuracy refuses 1.5 instead of scoring it as class one" {
  let target = @tensor.Tensor::from_data([1.5], [1])
  let msg = try {
    ignore(accuracy([1], target))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(msg, "InvalidArgument: accuracy target class 1.5 is not an integer")
}

///|
test "top_k_accuracy refuses the same labels" {
  let ranked : Array[Array[Int32]] = [[0], [1]]
  let and_a_half = @tensor.Tensor::from_data([-0.25, 2.5], [2])
  let msg = try {
    ignore(top_k_accuracy(ranked, and_a_half))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: top_k_accuracy target class -0.25 is not an integer",
  )
}

///|
test "confusion_matrix does not file a fractional label under class zero" {
  let (inputs, targets) = four_rows()
  let model = class0_model()
  let m : &@nn.Module = model
  assert_eq(targets.numel(), 4)
  let fractional = @tensor.Tensor::from_data([-0.5, 0.0, 1.0, 0.0], [4])
  let msg = try {
    ignore(confusion_matrix(m, inputs, fractional))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(
    msg, "InvalidArgument: confusion_matrix target class -0.5 is not an integer",
  )
}

///|
test "whole-number labels keep scoring the same numbers" {
  let target = @tensor.Tensor::from_data([1.0, 0.0, 1.0, 1.0], [4])
  assert_eq(accuracy([1, 0, 0, 1], target), 0.75)
  assert_eq(
    accuracy_of_logits(
      @tensor.Tensor::from_data([0.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0.0, 5.0], [4, 2]),
      target,
    ),
    0.75,
  )
  let ranked : Array[Array[Int32]] = [[0, 1], [0, 1], [0, 1], [0, 1]]
  assert_eq(top_k_accuracy(ranked, target), 1.0)
  // `I32` targets -- the normal case -- take the same path.
  let as_i32 = @tensor.Tensor::from_data(
    [1.0, 0.0, 1.0, 1.0],
    [4],
    dtype=@core.DType::I32,
  )
  assert_eq(accuracy([1, 0, 0, 1], as_i32), 0.75)
}

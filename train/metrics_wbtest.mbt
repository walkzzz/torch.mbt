///|
test "row argmax picks the largest column per row" {
  let scores = @tensor.Tensor::from_data([0.1, 0.9, 0.0, 0.5, 0.2, 0.3], [2, 3])
  assert_eq(row_argmax(scores), [1, 0])
}

///|
test "row argmax breaks ties toward the first column" {
  let scores = @tensor.Tensor::from_data([1.0, 1.0, 0.5, 0.5], [2, 2])
  assert_eq(row_argmax(scores), [0, 0])
}

///|
test "row argmax rejects a vector" {
  let v = @tensor.ones([3])
  let mut rejected = false
  ignore(row_argmax(v)) catch {
    _ => rejected = true
  }
  assert_true(rejected)
}

///|
test "accuracy counts hits over batches" {
  let target = @tensor.Tensor::from_data([0.0, 2.0, 1.0, 1.0], [4])
  assert_eq(accuracy([0, 2, 0, 1], target), 0.75)
  assert_eq(accuracy([1, 1, 0, 0], target), 0.0)
  assert_eq(accuracy([0, 2, 1, 1], target), 1.0)
}

///|
test "accuracy rejects a mismatched target length" {
  let target = @tensor.Tensor::from_data([0.0], [1])
  let mut rejected = false
  ignore(accuracy([0, 1], target)) catch {
    _ => rejected = true
  }
  assert_true(rejected)
}

///|
test "accuracy of an empty batch is zero rather than a division" {
  let target = @tensor.Tensor::from_data([], [0])
  let pred : Array[Int32] = []
  assert_eq(accuracy(pred, target), 0.0)
}

///|
test "accuracy_of_logits agrees with the two-step form" {
  let logits = @tensor.Tensor::from_data([0.1, 0.9, 0.8, 0.2], [2, 2])
  let target = @tensor.Tensor::from_data([1.0, 0.0], [2])
  assert_eq(accuracy_of_logits(logits, target), 1.0)
}

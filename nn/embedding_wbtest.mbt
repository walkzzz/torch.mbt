///|
test "an embedding table refuses a size of zero" {
  let mut rows_message = ""
  ignore(Embedding::new(0, 4)) catch {
    @core.InvalidArgument(m) => rows_message = m
    _ => ()
  }
  assert_true(
    rows_message == "Embedding needs positive sizes, got 0 rows and dim 4",
  )
  let mut dim_message = ""
  ignore(Embedding::new(4, 0)) catch {
    @core.InvalidArgument(m) => dim_message = m
    _ => ()
  }
  assert_true(
    dim_message == "Embedding needs positive sizes, got 4 rows and dim 0",
  )
}

///|
test "load_table copies in a table of the right shape" {
  let emb = Embedding::new(4, 3, seed=17)
  let source = @tensor.Tensor::from_data(
    Array::make(12, 1.5),
    [4, 3],
    dtype=@core.DType::F32,
    device=@core.CPU,
  )
  emb.load_table(source)
  assert_true(emb.table().data[0] == 1.5)
  assert_true(emb.table().data[11] == 1.5)
  // The copy is by value: writing into the caller's buffer afterwards must
  // not rewrite the table.
  source.data[0] = -9.0
  assert_true(emb.table().data[0] == 1.5)
}

///|
test "load_table refuses a table of the wrong shape and names both" {
  let emb = Embedding::new(4, 3, seed=18)
  let wrong = @tensor.Tensor::from_data(
    Array::make(6, 0.0),
    [2, 3],
    dtype=@core.DType::F32,
    device=@core.CPU,
  )
  let mut message = ""
  ignore(emb.load_table(wrong)) catch {
    @core.ShapeMismatch(m) => message = m
    _ => ()
  }
  assert_true(message == "Embedding table must be [4, 3], got [2, 3]")
}

///|
test "an embedding forward refuses an empty index tensor" {
  let emb = Embedding::new(4, 3, seed=19)
  let empty = @tensor.Tensor::from_data([], [0], dtype=@core.DType::I32)
  let mut message = ""
  ignore(emb.apply(empty)) catch {
    @core.InvalidArgument(m) => message = m
    _ => ()
  }
  assert_true(message == "Embedding needs at least one index")
}

///|
test "an embedding reports its geometry and owns one parameter" {
  let emb = Embedding::new(5, 2, seed=20)
  let m : &Module = emb
  assert_true(m.name() == "Embedding(5, 2)")
  assert_eq(m.parameters().length(), 1)
  let idx = @tensor.Tensor::from_data([1.0, 3.0], [2], dtype=@core.DType::I32)
  let direct = emb.apply(idx)
  let via_trait = m.forward(idx)
  assert_eq(direct.shape, [2, 2])
  assert_true(via_trait.allclose(direct))
  // Training mode changes nothing: a lookup has no statistics to switch.
  m.set_training(true)
  assert_true(m.forward(idx).allclose(direct))
}

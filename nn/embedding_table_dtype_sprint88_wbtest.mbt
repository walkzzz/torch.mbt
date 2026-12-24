///|
/// S88: `load_table` compares shapes and nothing else.  A pretrained table is
/// meant to be a table of *vectors*, but the loader will happily install an
/// integer or boolean tensor: it copies `table.data` element by element into
/// the f32 weight, so `[1, 2, 3, 4, 5, 6, 7, 8]` as `i32` becomes the f32
/// weight `[1, 2, 3, 4, 5, 6, 7, 8]` and `apply([0, 2])` answers `[1, 2, 5, 6]`.
///
/// The probe behind this file (deleted after reading) built
/// `Embedding::new(4, 2, seed=0)` (weight dtype `f32`), loaded a `f16` table
/// (accepted, values stay f16-rounded -- `f16` is inside `f32`, so nothing is
/// lost) and then an `i32` table (also accepted, integer values installed as
/// if they were vectors).  The first is the documented direction of the
/// checkpoint loader; the second is a type error that no one gets told about.
///
/// So the loader requires a floating-point table.  `f16` / `bf16` tables keep
/// working (their values are exactly representable in the `f32` weight), while
/// `i32` / `i64` / `bool` tables are refused with the dtype in the message.

///|
test "an integer or boolean table is refused, with the dtype in the message" {
  let emb = Embedding::new(4, 2, seed=0)
  let rows : Array[Double] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
  // Collect before asserting, so one red run shows every dtype still accepted.
  let got = []
  for dtype in [@core.I32, @core.I64, @core.BOOL] {
    let table = @tensor.Tensor::from_data(rows, [4, 2], dtype~)
    got.push(
      try {
        emb.load_table(table)
        ""
      } catch {
        e => e.to_str()
      },
    )
  }
  assert_eq(got, [
    "InvalidArgument: Embedding table must hold floating-point values, got i32",
    "InvalidArgument: Embedding table must hold floating-point values, got i64",
    "InvalidArgument: Embedding table must hold floating-point values, got bool",
  ])
  // A refused load must not have touched the weight: still the seed=0 values.
  assert_true(emb.table().data[0] < 0.0)
}

///|
test "float tables still load: f32 exactly, f16 as its rounded values" {
  let emb = Embedding::new(4, 2, seed=0)
  let exact : Array[Double] = [0.25, -0.5, 0.75, -1.0, 1.25, -1.5, 1.75, -2.0]
  emb.load_table(@tensor.Tensor::from_data(exact, [4, 2]))
  assert_eq(emb.table().data[0], 0.25)
  assert_eq(emb.table().data[7], -2.0)
  let idx = @tensor.Tensor::from_data([0.0, 3.0], [2], dtype=@core.I32)
  assert_eq(emb.apply(idx).data, [0.25, -0.5, 1.75, -2.0])

  // f16 is a subset of f32: the values arrive already rounded by the other
  // tensor's storage precision, and the loader does not re-round them.
  let half = @tensor.Tensor::from_data(
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    [4, 2],
    dtype=@core.F16,
  )
  emb.load_table(half)
  assert_true(emb.table().dtype == @core.F32)
  assert_eq(emb.table().data[0], 0.0999755859375)
  assert_eq(emb.apply(idx).data, [
    0.0999755859375, 0.199951171875, 0.7001953125, 0.7998046875,
  ])
}

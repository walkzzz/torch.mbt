///|
/// The flat offset of chunk `k` is the trailing product of one tensor times the
/// summed leading sizes before it. Deriving the trailing product from
/// `first.numel() / first.shape[0]` divides by zero-guarded-by-`if`, and when the
/// first tensor's leading axis is empty (`[0, 3]`) the guard yields `0`: every
/// later chunk then starts at offset 0, overwrites its predecessor, and leaves
/// the tail of the buffer at zero. The shape still looks right, so nothing
/// downstream can tell.
test "cat keeps every chunk when the first tensor has an empty leading axis" {
  let a = zeros([0, 3])
  let b = full([1, 3], 1.0)
  let c = full([1, 3], 2.0)
  let joined = cat([a, b, c])
  assert_eq(joined.shape, [2, 3])
  assert_eq(joined.get2(0, 0), 1.0)
  assert_eq(joined.get2(0, 2), 1.0)
  assert_eq(joined.get2(1, 0), 2.0)
  assert_eq(joined.get2(1, 2), 2.0)
  // Three non-empty chunks behind one empty one: before the fix every write
  // landed at 0, so the last chunk won and the rest of the buffer stayed 0.
  let three = cat([
    zeros([0, 2]),
    full([1, 2], 7.0),
    full([1, 2], 8.0),
    full([1, 2], 9.0),
  ])
  assert_eq(three.shape, [3, 2])
  assert_eq(three.get2(0, 0), 7.0)
  assert_eq(three.get2(0, 1), 7.0)
  assert_eq(three.get2(1, 0), 8.0)
  assert_eq(three.get2(1, 1), 8.0)
  assert_eq(three.get2(2, 0), 9.0)
  assert_eq(three.get2(2, 1), 9.0)
}

///|
/// `cat` takes its dtype from the first tensor and hands every other buffer to
/// `from_data`, which rounds each value into that dtype. Joining an `i32` chunk
/// with an `f32` one therefore truncated 3.7 to 3 without a word -- the values
/// and the declared dtype both look like a deliberate `i32` concatenation.
test "cat rejects mixed dtypes" {
  let ints = Tensor::from_data([1.0, 2.0], [2], dtype=@core.I32)
  let floats = Tensor::from_data([3.0], [1], dtype=@core.F32)
  let rejected = try {
    ignore(cat([ints, floats]))
    false
  } catch {
    @core.DTypeMismatch(msg) => msg == "cat requires equal dtypes"
    _ => false
  }
  assert_true(rejected)
}

///|
/// Same argument for devices: the result lives wherever the first tensor lives,
/// and the rest are copied as if they were already there.
test "cat rejects mixed devices" {
  let cpu = full([1, 2], 1.0)
  let wasm = Tensor::from_data([3.0, 4.0], [1, 2], device=@core.WASM)
  let rejected = try {
    ignore(cat([cpu, wasm]))
    false
  } catch {
    @core.InvalidArgument(msg) => msg == "cat requires equal devices"
    _ => false
  }
  assert_true(rejected)
}

///|
/// The result is a copy, so it does not have to share an identity with its
/// inputs -- but it does have to stay on the tape: `concat` and `stack` both
/// return tracked tensors, and a model that assembles a batch with `cat` would
/// otherwise be silently cut off from its parameters.
test "cat stays on the autograd tape" {
  let x = Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
  let joined = cat([x, x])
  assert_true(joined.requires_grad)
}

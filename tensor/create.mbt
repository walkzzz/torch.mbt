///|
/// Create a tensor filled with zeros.
pub fn zeros(
  shape : Array[Int32],
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
  requires_grad~ : Bool = false,
) -> Tensor raise @core.TorchError {
  Tensor::from_owned(
    Array::make(@core.numel(shape), 0.0),
    shape,
    dtype~,
    device~,
    requires_grad~,
  )
}

///|
pub fn ones(
  shape : Array[Int32],
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
  requires_grad~ : Bool = false,
) -> Tensor raise @core.TorchError {
  Tensor::from_owned(
    Array::make(@core.numel(shape), 1.0),
    shape,
    dtype~,
    device~,
    requires_grad~,
  )
}

///|
pub fn full(
  shape : Array[Int32],
  value : Double,
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
  requires_grad~ : Bool = false,
) -> Tensor raise @core.TorchError {
  Tensor::from_owned(
    Array::make(@core.numel(shape), value),
    shape,
    dtype~,
    device~,
    requires_grad~,
  )
}

///|
/// Half-open range `[start, end)` with a positive `step`.
pub fn arange(
  start : Double,
  end : Double,
  step~ : Double = 1.0,
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
) -> Tensor raise @core.TorchError {
  // 正向写法：`step <= 0.0` 对 `NaN` 为 `false`，而 `ceil((end - start) / NaN)`
  // 是 `NaN`、`NaN.to_int()` 是 `0`，于是 `arange(0, 10, step = NaN)` 会"成功"
  // 返回一个空张量——一个无法与「区间本来就空」区分的结果。
  if !(step > 0.0) {
    raise @core.InvalidArgument("arange step must be positive")
  }
  // `step > 0.0` 拦不住 `+inf`（`inf > 0` 为真），而 `start` / `end` 此前从没被要求有限：
  // `arange(NaN, 3)`、`arange(0, NaN)`、`arange(0, 3, step = inf)` 三个都得到 `(end-start)/step`
  // 为 `NaN` 或 `0`，`ceil(...).to_int()` 是 `0`——**成功返回一个空张量**，与「区间本来就空」
  // 形状一模一样。空区间是合法答案，所以调用方拿到 `[0]` 时无法区分「范围是空的」和「参数不是数」。
  // `±inf` 不是「很长」，是「长度无法表示」。判据沿用同文件 `uniform` 的写法：
  // `is_nan` / `is_inf` 而不是 `is_finite`（后者接受 `Float`）。
  if start.is_nan() || start.is_inf() {
    raise @core.InvalidArgument("arange start must be finite")
  }
  if end.is_nan() || end.is_inf() {
    raise @core.InvalidArgument("arange end must be finite")
  }
  if step.is_inf() {
    raise @core.InvalidArgument("arange step must be finite")
  }
  // 长度必须**在这里**判上限，不能指望 `Tensor::from_owned` 的 `numel`。
  // `4.0e9` 的 `to_int()` 回绕成负数（`4e9 - 2^32`），`if n < 0 { 0 }` 再把它吞成 0，
  // 于是 `numel([0])` 看到的是一个完全合法的空形状——上限判据拿到了回绕后的结果，
  // 永远不会有话说。若回绕成正数（`1.0e10` → `1410065408`），`numel` 会认为形状合法
  // 并真的去分配十几 GB：一个写在参数里的量词错误被读成一次合法的大分配。
  // `(end - start)` 自己也可能溢出成 `+inf`，那时 `ceil(inf)` 没有有限答案。
  let span = (end - start) / step
  let count_d = @math.ceil(span)
  if count_d.is_nan() ||
    count_d.is_inf() ||
    count_d > @core.numel_cap().to_double() {
    raise @core.InvalidArgument(
      "arange range needs \{count_d} elements, above the \{@core.numel_cap()} limit",
    )
  }
  let n = count_d.to_int()
  let count = if n < 0 { 0 } else { n }
  let data = Array::make(count, 0.0)
  for i in 0..<count {
    data[i] = start + step * i.to_double()
  }
  Tensor::from_owned(data, [count], dtype~, device~)
}

///|
/// 1-D identity-like tensor with ones on the diagonal.
pub fn eye(
  n : Int32,
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
) -> Tensor raise @core.TorchError {
  let t = zeros([n, n], dtype~, device~)
  for i in 0..<n {
    t.data[i * n + i] = t.dtype.cast_value(1.0)
  }
  t
}

///|
/// Scalar (rank-0) tensor.
pub fn scalar(
  value : Double,
  dtype~ : @core.DType = @core.F32,
  requires_grad~ : Bool = false,
) -> Tensor raise @core.TorchError {
  Tensor::from_owned([value], [], dtype~, requires_grad~)
}

///|
/// Deterministic 32-byte seed derived from an integer.
///
/// Public because the key width is a property of `@random.Rand::chacha8`, not of
/// this package: `nn` builds a stream for a stateful layer (`Dropout`) and must
/// produce a key of the same shape (S193).
/// S192: the digits are the *whole* `Int32`. An earlier version folded the seed
/// through `seed % 100000000` first, so `seed=1` and `seed=100000001` produced the
/// same ChaCha8 key and the same stream -- a seed that silently ignores its upper
/// digits is worse than no seed at all. The widest case is `-2147483648`, which is
/// 11 characters with the sign, so `12 + 11 = 23 <= 32` still pads; that is why
/// the `pad < 0` clamp this function used to carry was both unreachable and
/// unnecessary (and `for 0..<pad` iterates zero times for a negative bound
/// anyway, so the clamp never changed an outcome even if it had been reached).
pub fn seed_bytes(seed : Int32) -> Bytes {
  let prefix = "mtorch-seed-"
  let digits = seed.to_string()
  let used = prefix.length() + digits.length()
  let pad = 32 - used
  let buf = StringBuilder()
  buf.write_string(prefix)
  buf.write_string(digits)
  for _ in 0..<pad {
    buf.write_string(".")
  }
  @utf8.encode(buf.to_string())
}

///|
fn new_rand(seed : Int32) -> @random.Rand {
  if seed < 0 {
    @random.Rand::chacha8()
  } else {
    @random.Rand::chacha8(seed=seed_bytes(seed))
  }
}

///|
/// Uniform samples in [0, 1).
pub fn rand(
  shape : Array[Int32],
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
  seed~ : Int32 = -1,
) -> Tensor raise @core.TorchError {
  let n = @core.numel(shape)
  let rng = new_rand(seed)
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = rng.double(min=0.0, max=1.0)
  }
  Tensor::from_owned(data, shape, dtype~, device~)
}

///|
/// Standard normal samples via the Box-Muller transform.
///
/// Each pair of uniforms yields two samples, so the transform pays one `ln` and
/// one `sin`/`cos` per two elements. `fast_ln` (see package `numerics`) is used
/// instead of `@math.ln`: the latter is ~79 ns per call on native while the
/// rest of the transform is ~10 ns, making it the entire cost of this routine.
pub fn randn(
  shape : Array[Int32],
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
  requires_grad~ : Bool = false,
  seed~ : Int32 = -1,
) -> Tensor raise @core.TorchError {
  let n = @core.numel(shape)
  let rng = new_rand(seed)
  let data = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    let u1 = rng.double(min=0.0, max=1.0).max(1.0e-12)
    let u2 = rng.double(min=0.0, max=1.0)
    let r = (-2.0 * @numerics.fast_ln(u1)).sqrt()
    data[i] = r * @numerics.cos_turns(u2)
    if i + 1 < n {
      data[i + 1] = r * @numerics.sin_turns(u2)
    }
    i = i + 2
  }
  Tensor::from_owned(data, shape, dtype~, device~, requires_grad~)
}

///|
/// Uniform samples in [low, high).
///
/// The generator behind this call requires `min < max`, and reaching it with a
/// reversed range, a non-finite bound or `low == high` used to end the process
/// with `PanicError` instead of raising -- an input mistake a caller cannot catch
/// or recover from. So the bounds are judged here, before any sampling:
///
///   - non-finite bounds are refused first, because `NaN` defeats the ordering
///     test and `[Infinity, Infinity]` passes it;
///   - `low > high` is refused with both bounds named;
///   - `low == high` is a one-point range, which is legal and fills a constant
///     without touching the generator (PyTorch's `uniform_(c, c)` does the same).
///
/// A legal range draws exactly the stream `rand` draws from the same seed.
pub fn uniform(
  shape : Array[Int32],
  low : Double,
  high : Double,
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
  requires_grad~ : Bool = false,
  seed~ : Int32 = -1,
) -> Tensor raise @core.TorchError {
  // `is_nan` and `is_inf` rather than `is_finite`: the latter takes a Float.
  if low.is_nan() || high.is_nan() || low.is_inf() || high.is_inf() {
    raise @core.InvalidArgument(
      "uniform expects finite bounds, got low=\{low}, high=\{high}",
    )
  }
  if low > high {
    raise @core.InvalidArgument(
      "uniform expects low <= high, got low=\{low}, high=\{high}",
    )
  }
  let n = @core.numel(shape)
  if low == high {
    return Tensor::from_owned(
      Array::make(n, low),
      shape,
      dtype~,
      device~,
      requires_grad~,
    )
  }
  let rng = new_rand(seed)
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = rng.double(min=low, max=high)
  }
  Tensor::from_owned(data, shape, dtype~, device~, requires_grad~)
}

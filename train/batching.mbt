///|
/// Deterministic shuffling and batching over sample indices.
///
/// Training loops in this repository used to walk samples in index order, which
/// is the one ordering guaranteed to be wrong: a dataset sorted by label turns
/// every mini-batch into a single class and the gradient with it. The fix is a
/// permutation, and the reason this lives in the library rather than in each
/// example is that a permutation has to be reproducible -- the same seed must
/// produce the same epoch on native, wasm and js, or a reported training run
/// cannot be replayed.
///
/// The generator is a 32-bit linear congruential step masked to stay positive.
/// It is deliberately not the tensor RNG: this layer must not depend on how the
/// float generator is implemented, and integer arithmetic is the only part of
/// the language whose results are guaranteed identical across backends.
fn lcg_next(state : Int32) -> Int32 {
  (state * 1103515245 + 12345) & 0x7fffffff
}

///|
fn lcg_seed(seed : Int32) -> Int32 {
  let s = seed & 0x7fffffff
  if s == 0 {
    12345
  } else {
    s
  }
}

///|
/// A permutation of `0 .. n-1`, shuffled by Fisher-Yates.
pub fn shuffled_indices(
  n : Int32,
  seed~ : Int32 = 0,
) -> Array[Int32] raise @core.TorchError {
  if n < 0 {
    raise @core.InvalidArgument("shuffled_indices: n must be non-negative")
  }
  let out : Array[Int32] = []
  for i in 0..<n {
    out.push(i)
  }
  let mut state = lcg_seed(seed)
  let mut i = n - 1
  while i > 0 {
    state = lcg_next(state)
    let j = state % (i + 1)
    let tmp = out[i]
    out[i] = out[j]
    out[j] = tmp
    i = i - 1
  }
  out
}

///|
/// Splits `0 .. n-1` into batches of `batch_size` sample indices, optionally
/// dropping the final short batch.
///
/// `drop_last` exists because a batch-norm layer cannot compute a variance over
/// a batch of one and a loss averaged over uneven batches is not the average
/// loss; when the tail is dropped the caller gets `batches_per_epoch` batches of
/// identical size and can scale the learning rate by a constant.
pub fn epoch_batches(
  n : Int32,
  batch_size~ : Int32,
  seed~ : Int32 = 0,
  drop_last~ : Bool = false,
) -> Array[Array[Int32]] raise @core.TorchError {
  if batch_size <= 0 {
    raise @core.InvalidArgument("epoch_batches: batch_size must be positive")
  }
  let order = shuffled_indices(n, seed~)
  let batches : Array[Array[Int32]] = []
  let mut start = 0
  while start < n {
    let stop = if start + batch_size < n { start + batch_size } else { n }
    if stop - start == batch_size || !drop_last {
      let batch : Array[Int32] = []
      for k in start..<stop {
        batch.push(order[k])
      }
      batches.push(batch)
    }
    start = stop
  }
  batches
}

///|
/// Number of batches `epoch_batches` will return for the same arguments.
pub fn batches_per_epoch(
  n : Int32,
  batch_size~ : Int32,
  drop_last~ : Bool = false,
) -> Int32 raise @core.TorchError {
  if batch_size <= 0 {
    raise @core.InvalidArgument(
      "batches_per_epoch: batch_size must be positive",
    )
  }
  if n < 0 {
    raise @core.InvalidArgument("batches_per_epoch: n must be non-negative")
  }
  if drop_last {
    n / batch_size
  } else {
    (n + batch_size - 1) / batch_size
  }
}

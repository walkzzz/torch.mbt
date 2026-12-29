///|
/// `chunk(t, chunks, dim=...)` / `split(t, sizes, dim=...)`.
///
/// The audit (`mtorch-缺口总清单-0.1.397.md`, G11) listed `chunk` / `split` as
/// missing, and they were why a batching loop had to recompute its own index
/// arithmetic: `take_rows` cuts rows, `narrow` cuts one window, but nothing
/// answered "give me the pieces" -- and the hand-written loop that did is where
/// an off-by-one silently drops the tail batch.
///
/// Both are thin compositions of the existing `narrow`, so they inherit its
/// gradient routing (untouched positions receive exactly 0) instead of growing
/// a second copy of the same index arithmetic.

///|
/// `split(t, sizes, dim=...)`: consecutive slices of the given lengths.
///
/// The sizes must add up to the axis exactly -- a short sum would silently drop
/// a tail, which is the same class of bug as a masking loop that forgets a pad.
pub fn split(
  t : @tensor.Tensor,
  sizes : Array[Int32],
  dim~ : Int32 = 0,
) -> Array[@tensor.Tensor] raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("split needs at least one axis")
  }
  let axis = resolve_dim(dim, rank)
  let mut total = 0
  for s in sizes {
    if s < 0 {
      raise @core.InvalidArgument("split size \{s} is negative")
    }
    total = total + s
  }
  if total != t.shape[axis] {
    raise @core.InvalidArgument(
      "split sizes sum to \{total} but the axis is \{t.shape[axis]}",
    )
  }
  let pieces = Array(capacity=sizes.length())
  let mut at = 0
  for s in sizes {
    pieces.push(narrow(t, axis, at, s))
    at = at + s
  }
  pieces
}

///|
/// `chunk(t, chunks, dim=...)`: `chunks` pieces of near-equal size.
///
/// The pieces are `ceil(size / chunks)` wide except the last, which keeps the
/// remainder -- the same rule PyTorch follows, so a loop written as
/// `for piece in chunk(x, 4)` gets the count it asked for even when the axis
/// does not divide evenly.
pub fn chunk(
  t : @tensor.Tensor,
  chunks : Int32,
  dim~ : Int32 = 0,
) -> Array[@tensor.Tensor] raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("chunk needs at least one axis")
  }
  if chunks < 1 {
    raise @core.InvalidArgument("chunk count \{chunks} must be positive")
  }
  let axis = resolve_dim(dim, rank)
  let size = t.shape[axis]
  // Empty axis: answer with the requested number of empty pieces rather than
  // guessing. A zero-size width would divide by zero on the next line.
  if size == 0 {
    let pieces = Array(capacity=chunks)
    for _ in 0..<chunks {
      pieces.push(narrow(t, axis, 0, 0))
    }
    return pieces
  }
  let width = (size + chunks - 1) / chunks
  let pieces = Array(capacity=chunks)
  let mut at = 0
  while at < size {
    let len = if at + width > size { size - at } else { width }
    pieces.push(narrow(t, axis, at, len))
    at = at + len
  }
  pieces
}

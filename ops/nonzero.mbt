///|
/// `nonzero(t)`: the coordinates of every non-zero entry, as an `I32` tensor of
/// shape `[count, rank]`, in row-major order.
///
/// The shape follows `torch.nonzero`: a 1-D mask of `n` entries gives
/// `[count, 1]`, not `[count]`. That extra column is what makes the result
/// composable — the same call answers "which rows" for a vector and "which
/// (row, col) pairs" for a matrix, and a caller that only wants row ids reads
/// column `0` or uses `nonzero_indices` below.
///
/// `count` is discovered, so the output width on axis 0 is data-dependent. That
/// is why this operator has no graph node: a node's output shape has to be known
/// before the forward pass runs, and here it is not. The downstream that needs
/// per-expert row lists calls this eagerly, once per expert, before building its
/// step graph — the scan it replaces was eager too.
///
/// `NaN` counts as non-zero (`NaN != 0.0` is true) and `-0.0` does not
/// (`-0.0 == 0.0`), which is exactly `torch.nonzero`'s rule: the test is
/// "is this a zero", not "is this bit pattern clean".
pub fn nonzero(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    // A scalar has no coordinate to report. Returning `[]` would be a valid
    // answer to a question nobody can act on, so the call is refused instead.
    raise @core.InvalidArgument("nonzero needs at least one axis")
  }
  let in_strides = t.strides
  let n = t.numel()
  // Two passes, one rule: the first counts, the second places. Both read
  // `t.data` through `in_strides`.
  //
  // Read that caveat honestly: in this library every op materializes, so
  // `strides` is always contiguous and `t.data[flat]` gives the same multiset
  // as the strided read — measured 2026-12-29, the mutation "count on flat
  // positions" survives the whole suite (M1), because a permutation is a
  // bijection and every other view op copies. The strided read is not dead
  // weight kept on a hunch: it is the form that stays correct the day a padded
  // view appears, and it costs one multiply per axis. What is *not* defensible
  // is claiming the test suite proves it.
  //
  // 0.1.462: both passes walk the coordinates as an odometer instead of
  // recomputing `flat / logical[k] % shape[k]` per axis of every element (two
  // divisions per axis per pass). The rightmost axis advances `src` by
  // `in_strides[k]` and the coordinate by one; a wrap resets the coordinate,
  // subtracts `(dim - 1) * in_strides[k]` and carries left. The coordinates
  // themselves are the same `coords[k]` the division form produced (the
  // odometer counts from zero in row-major order), so the output data is the
  // same numbers in the same row-major order and the strided read keeps its
  // multiply-per-axis form for a future padded view.
  let mut count = 0
  if n > 0 {
    let coords = Array::make(rank, 0)
    let mut src = 0
    let mut flat = 0
    while flat < n {
      if t.data[src] != 0.0 {
        count = count + 1
      }
      flat = flat + 1
      if flat < n {
        let mut k = rank - 1
        while k >= 0 {
          let next = coords[k] + 1
          if next == t.shape[k] {
            coords[k] = 0
            src = src - (t.shape[k] - 1) * in_strides[k]
            k = k - 1
          } else {
            coords[k] = next
            src = src + in_strides[k]
            break
          }
        }
      }
    }
  }
  let out_shape : Array[Int32] = [count, rank]
  let data = Array::make(count * rank, 0.0)
  if count > 0 {
    let coords = Array::make(rank, 0)
    let mut src = 0
    let mut row = 0
    let mut flat = 0
    while flat < n {
      if t.data[src] != 0.0 {
        for k in 0..<rank {
          data[row * rank + k] = coords[k].to_double()
        }
        row = row + 1
      }
      flat = flat + 1
      if flat < n {
        let mut k = rank - 1
        while k >= 0 {
          let next = coords[k] + 1
          if next == t.shape[k] {
            coords[k] = 0
            src = src - (t.shape[k] - 1) * in_strides[k]
            k = k - 1
          } else {
            coords[k] = next
            src = src + in_strides[k]
            break
          }
        }
      }
    }
  }
  @tensor.Tensor::from_owned(data, out_shape, dtype=@core.I32, device=t.device)
}

///|
/// `argwhere(t)`: the same coordinates as `nonzero`, spelled the way the
/// downstream review list asked for them (`ops.argwhere`).
///
/// Kept as its own name rather than only a doc alias because the two names carry
/// different reading: `nonzero` answers "which entries are non-zero", `argwhere`
/// answers "where do the non-zeros live". They return the identical tensor --
/// asserting that in the test suite is the point, not a formality: two spellings
/// of one rule that drift is the failure mode this repository has hit before.
pub fn argwhere(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  nonzero(t)
}

///|
/// `nonzero_indices(t)`: for a 1-D tensor, the positions of the non-zero entries
/// as a plain `Array[Int32]`, ascending.
///
/// This is the shape a caller wants when the answer is immediately fed to
/// `take_rows` / `index_select`: those take `Array[Int32]`, not a tensor, so
/// `nonzero` would have to be unpacked one element at a time. Doing the unpack
/// here keeps the `[count, 1]` tensor as the general form and this as the 1-D
/// shortcut, rather than making every caller unroll the general form.
///
/// Rank is checked instead of inferred: a caller that passes a `[n, e]` mask by
/// mistake gets a message naming the rank it got, not a silently flattened index
/// that happens to point somewhere in the mask.
///
/// A `[n, 1]` column is accepted as well as a vector, because that is exactly
/// what `narrow(mask, 1, j, 1)` returns — the natural way to ask "which rows
/// have expert `j`" — and its non-zeros are the row numbers themselves. Anything
/// wider stays refused: this library has no `squeeze`, so refusing the column
/// would leave the caller with no way to state the question at all.
pub fn nonzero_indices(
  t : @tensor.Tensor,
) -> Array[Int32] raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("nonzero_indices needs at least one axis")
  }
  if rank > 2 || (rank == 2 && t.shape[1] != 1) {
    raise @core.InvalidArgument(
      "nonzero_indices needs a 1-D tensor or a [n, 1] column, got rank \{rank} with last axis \{t.shape[rank - 1]}",
    )
  }
  let out : Array[Int32] = []
  let stride = t.strides[0]
  for i in 0..<t.shape[0] {
    if t.data[i * stride] != 0.0 {
      out.push(i)
    }
  }
  out
}

///|
/// `index_select(t, dim, indices)`: takes `indices.length()` slices along `dim`,
/// in the order given, and keeps every other axis whole.
///
/// This is `take_rows` generalized off the leading axis. `take_rows` exists
/// because `gather` needs an index tensor as wide as the data; `index_select`
/// exists for the same reason one axis over — a MoE router wants the columns of
/// an `[n, e]` expert mask, and building a `[n, e]` index tensor to `gather` a
/// single column is more index than data.
///
/// Negative indices are resolved against the axis length (`-1` is the last
/// slice), which `take_rows` does not do. Repeated indices are legal and the
/// backward pass scatter-adds, so a slice drawn twice receives twice the
/// gradient — the same contract `gather` and `take_rows` already state.
///
/// `indices` is `Array[Int32]` for the reason `take_rows` states: the caller
/// almost always has the list already (`nonzero_indices` produces exactly this
/// type), and a tensor would only be converted back to a list inside this loop.
pub fn index_select(
  t : @tensor.Tensor,
  dim : Int32,
  indices : Array[Int32],
) -> @tensor.Tensor raise @core.TorchError {
  let rank = t.rank()
  if rank == 0 {
    raise @core.InvalidArgument("index_select needs at least one axis")
  }
  let d = resolve_dim(dim, rank)
  let limit = t.shape[d]
  let m = indices.length()
  let out_shape = t.shape.copy()
  out_shape[d] = m
  let n = numel_of(out_shape)
  let in_strides = t.strides
  let data = Array::make(n, 0.0)
  // Resolve every source offset once, for the reason `gather` states: the
  // backward pass reads the same list, and two independent derivations is how
  // the two directions come to disagree about what the forward pass saw.
  let offsets = Array::make(n, 0)
  // 0.1.460: the old loop recomputed `flat / out_strides[k] % out_shape[k]`
  // for every axis of every output element. Now the selected indices are
  // resolved (and range-checked, with the caller's own number quoted) once in
  // index order, then the output is walked as a coordinate odometer: the axis
  // at `d` steps by `(resolved[next] - resolved[old]) * in_strides[d]`, every
  // other axis by its stride. An empty output stays untouched, so no index is
  // consulted when the output has no elements -- same as the old loop.
  if n > 0 {
    let resolved = Array::make(m, 0)
    for i in 0..<m {
      let raw = indices[i]
      let idx = if raw < 0 { raw + limit } else { raw }
      if idx < 0 || idx >= limit {
        // Quote the caller's number, not the resolved one: `-3` on a
        // length-2 axis is the thing they typed, and reporting `-1` here
        // would send them looking for a `-1` they never wrote.
        raise @core.IndexOutOfBounds(
          "index_select index \{raw} outside [0, \{limit}) on axis \{d}",
        )
      }
      resolved[i] = idx
    }
    let coords = Array::make(rank, 0)
    let mut src = resolved[0] * in_strides[d]
    let mut flat = 0
    while flat < n {
      offsets[flat] = src
      data[flat] = t.data[src]
      flat = flat + 1
      if flat < n {
        let mut k = rank - 1
        while k >= 0 {
          let old = coords[k]
          let next = old + 1
          if next == out_shape[k] {
            coords[k] = 0
            if k == d {
              src = src + (resolved[0] - resolved[old]) * in_strides[k]
            } else {
              src = src - (out_shape[k] - 1) * in_strides[k]
            }
            k = k - 1
          } else {
            coords[k] = next
            if k == d {
              src = src + (resolved[next] - resolved[old]) * in_strides[k]
            } else {
              src = src + in_strides[k]
            }
            break
          }
        }
      }
    }
  }
  @tensor.tracked_output(data, out_shape, t.dtype, t.device, [t], fn(g) {
    let gt = Array::make(t.numel(), 0.0)
    for flat in 0..<n {
      gt[offsets[flat]] = gt[offsets[flat]] + g[flat]
    }
    @tensor.acc_grad(t, gt)
  })
}

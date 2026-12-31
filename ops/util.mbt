///|
/// 「这个形状一共多少元素」——**这一份现在只是入口，判据只有 `@core.numel` 一处**。
///
/// 0.1.316 之前是 `n = n * d` 的 Int32 累乘；0.1.320 之前这里和 `tensor/view.mbt` 各写一遍
/// 「0 轴短路 + Int64 逐步累乘 + 超 cap 抛」。三份代码写着同一件事，改上限口径就得改三处。
///
/// 0.1.321 收敛时撞见真正的差异：`@core.numel` 会拒**负轴**（`negative dimension in shape`），
/// 而这两份手写的 numel 不会——`numel_of([-1, 4])` 一路算到 -4 并原样返回，
/// 接着 `Array::make(-4)` 以 `PanicError` 打死进程。原来「三份判据」不是三个写法，
/// 是**三份不同的规矩**。
pub fn numel_of(shape : Array[Int32]) -> Int32 raise @core.TorchError {
  @core.numel(shape)
}

///|
/// Map every flat index of `out_shape` to the flat index of a (possibly
/// broadcast) operand with shape `target`.
///
/// 0.1.455: walk the output as an odometer instead of recomputing every target
/// coordinate as `flat / out_stride % out_dim` (two divisions per axis per
/// element). The map value depends only on the trailing `target` axes, so the
/// leading axes need no coordinates at all: on each step the rightmost trailing
/// axis advances by one and adds `target_strides[d]` (or nothing when
/// `target[d] == 1`, the stretched axis), and a wrap subtracts
/// `(out_dim - 1) * target_strides[d]` and carries left. Amortised work per
/// element is O(1) instead of O(rank), and the map is the same array of values
/// the division form produced. (`numel_of` is still the single shape judge, so
/// the oversized-shape refusal is unchanged.)
pub fn broadcast_index_map(
  out_shape : Array[Int32],
  target : Array[Int32],
) -> Array[Int32] raise @core.TorchError {
  let n = numel_of(out_shape)
  let map = Array::make(n, 0)
  let trank = target.length()
  let offset = out_shape.length() - trank
  let target_strides = @core.contiguous_strides(target)
  let coords = Array::make(trank, 0)
  let mut ti = 0
  let mut flat = 0
  while flat < n {
    map[flat] = ti
    let mut d = trank - 1
    while d >= 0 {
      let dim = out_shape[d + offset]
      let next = coords[d] + 1
      if next == dim {
        coords[d] = 0
        if target[d] != 1 {
          ti = ti - (dim - 1) * target_strides[d]
        }
        d = d - 1
      } else {
        coords[d] = next
        if target[d] != 1 {
          ti = ti + target_strides[d]
        }
        break
      }
    }
    flat = flat + 1
  }
  map
}

///|
/// `Some` map for an operand shorter than the output, `None` when `target`
/// already equals `out_shape`.
///
/// 0.1.455 introduced the "identity means no map" rule inside `binary_op`;
/// 0.1.456 lifts it here so every broadcast pass (binary arithmetic, comparison
/// masks, `maximum`/`minimum`, `select`, `masked_fill`, `masked_select`) reads
/// the flat index directly when the operand already has the output shape —
/// skipping one `n`-entry allocation and fill per full-shape operand. Callers
/// only call this after `broadcast_shape` accepted the pair, so `target` is
/// never wider than `out_shape` and the `None` arm's `k` is in bounds.
fn optional_broadcast_index_map(
  out_shape : Array[Int32],
  target : Array[Int32],
) -> Array[Int32]? raise @core.TorchError {
  if target == out_shape {
    None
  } else {
    Some(broadcast_index_map(out_shape, target))
  }
}

///|
/// Source offset of every row-major flat index of `out_shape` when output axis
/// `k` steps the source buffer by `strides[k]` (an arbitrary strided view: a
/// permutation, a crop offset by the caller, a zero-stride axis masked out).
///
/// 0.1.457: walk an odometer over the output coordinates instead of recomputing
/// `flat / out_stride % out_dim` and `coord * strides[k]` for every axis of
/// every element. Advancing the rightmost axis adds `strides[k]`; a wrap resets
/// that coordinate and subtracts `(out_dim - 1) * strides[k]` before carrying
/// left. Amortised O(1) per element instead of O(rank) divisions, and the
/// returned offsets are the same numbers in the same ascending order, so the
/// forward copy and the backward scatter (which reads the same table) stay
/// bit-for-bit where they were. `numel_of` is still the single shape judge.
fn strided_offsets(
  out_shape : Array[Int32],
  strides : Array[Int32],
) -> Array[Int32] raise @core.TorchError {
  let rank = out_shape.length()
  let n = numel_of(out_shape)
  let offsets = Array::make(n, 0)
  if n > 0 {
    let coords = Array::make(rank, 0)
    let mut s = 0
    let mut flat = 0
    while flat < n {
      offsets[flat] = s
      flat = flat + 1
      if flat < n {
        let mut k = rank - 1
        while k >= 0 {
          let next = coords[k] + 1
          if next == out_shape[k] {
            coords[k] = 0
            s = s - (out_shape[k] - 1) * strides[k]
            k = k - 1
          } else {
            coords[k] = next
            s = s + strides[k]
            break
          }
        }
      }
    }
  }
  offsets
}

///|
/// Coordinates of a flat index within `shape` (row-major).
pub fn coords_of(
  flat : Int32,
  shape : Array[Int32],
  strides : Array[Int32],
) -> Array[Int32] {
  let coords = Array::make(shape.length(), 0)
  let mut d = 0
  while d < shape.length() {
    coords[d] = flat / strides[d] % shape[d]
    d = d + 1
  }
  coords
}

///|
/// Resolve a possibly negative dimension index.
pub fn resolve_dim(dim : Int32, rank : Int32) -> Int32 raise @core.TorchError {
  let d = if dim < 0 { dim + rank } else { dim }
  if d < 0 || d >= rank {
    raise @core.InvalidArgument(
      "dimension \{dim} out of range for rank \{rank}",
    )
  }
  d
}

///|
/// Require matching dtype and device for a binary operator.
fn check_compatible(
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> Unit raise @core.TorchError {
  if a.dtype != b.dtype {
    raise @core.DTypeMismatch(
      "operands have different dtypes: \{a.dtype.to_str()} vs \{b.dtype.to_str()}",
    )
  }
  if a.device != b.device {
    raise @core.InvalidArgument(
      "operands live on different devices: \{a.device.to_str()} vs \{b.device.to_str()}",
    )
  }
}

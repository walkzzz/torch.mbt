///|
/// Refuse a BOOL mask whose rows leave no visible key, using the same row-major
/// order and wording as the composed path's `combined_block`.
fn sdpa_4d_prefill_check_bool_rows(
  mask_data : Array[Double],
  mask_base : Int32,
  causal : Bool,
  t : Int32,
  s : Int32,
) -> Unit raise @core.TorchError {
  let mut row = 0
  while row < t {
    let mut kept = 0
    let mut col = 0
    while col < s {
      let keep = mask_data.unsafe_get(mask_base + row * s + col) != 0.0
      if keep && !(causal && col > row) {
        kept = kept + 1
      }
      col = col + 1
    }
    if kept == 0 {
      raise @core.InvalidArgument(
        "attention mask leaves query row \{row} with no key",
      )
    }
    row = row + 1
  }
}

///|
/// Shared inference-only fused SDPA core used by both the 3-D and 4-D entries.
/// Computes each head straight into the final output buffer, without per-head
/// `reshape`/`narrow` copies, a transposed K copy, temporary score/prob/mask
/// tensors, or the final `concat`.
///
/// Every arithmetic boundary reproduces the composed path bit for bit: QK uses
/// the same 8-term dot chain as `matmul`'s row path for `T <= 64` and the same
/// 4x4 tiled kernel directly on K for `T > 64` (skipping the two transposes the
/// composed path performs around it). Scaling, additive masks, causal/BOOL
/// blocking, softmax, and `P @ V` apply the same casts in the same order; the
/// `P @ V` row path calls `matvec_into`, and the tiled path transposes V once
/// per KV head and calls the shared tiled kernel.
fn sdpa_fused_core(
  out_shape : Array[Int32],
  b : Int32,
  heads : Int32,
  kv_heads : Int32,
  t : Int32,
  dh : Int32,
  s : Int32,
  dv : Int32,
  dtype : @core.DType,
  device : @core.Device,
  qd : Array[Double],
  kd : Array[Double],
  vd : Array[Double],
  mask : @tensor.Tensor?,
  causal : Bool,
  sc : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let n_rep = heads / kv_heads
  let has_mask = match mask {
    Some(_) => true
    None => false
  }
  let bool_mask = match mask {
    Some(m) => m.dtype == @core.BOOL
    None => false
  }
  let per_head_mask = match mask {
    Some(m) => m.rank() == 4
    None => false
  }
  let mask_shape : Array[Int32] = match mask {
    Some(m) => m.shape
    None => []
  }
  let mask_data : Array[Double] = match mask {
    Some(m) => m.data
    None => []
  }
  // A shared rank-2 BOOL mask is validated once before any head is written,
  // matching `combined_block`'s placement in the composed path.
  if bool_mask && !per_head_mask {
    sdpa_4d_prefill_check_bool_rows(mask_data, 0, causal, t, s)
  }
  let data = Array::make(b * heads * t * dv, 0.0)
  let scores = Array::make(t * s, 0.0)
  let out_raw = Array::make(t * dv, 0.0)
  let tiled = t > 64
  let vt = if tiled { Array::make(dv * s, 0.0) } else { [] }
  let mut cached_kv = -1
  let mut bi = 0
  while bi < b {
    let mut h = 0
    while h < heads {
      let flat = bi * heads + h
      let kv = bi * kv_heads + h / n_rep
      if bool_mask && per_head_mask {
        sdpa_4d_prefill_check_bool_rows(
          mask_data,
          sdpa_4d_mask_block_offset(mask_shape, bi, h, heads, kv_heads, t, s),
          causal,
          t,
          s,
        )
      }
      let q_off = flat * t * dh
      let k_base = kv * s * dh
      let v_base = kv * s * dv
      if tiled {
        if kv != cached_kv {
          transpose2d_into(vd, v_base, s, dv, vt, 0)
          cached_kv = kv
        }
        // Public `matmul` transposes `k.transpose(0, 1)` back to K's original
        // `[S, Dh]` layout before the tiled kernel; pass K directly instead.
        matmul_kernel_into(qd, q_off, t, dh, kd, k_base, dh, s, scores, 0)
        let mut idx = 0
        while idx < t * s {
          scores.unsafe_set(
            idx,
            dtype.cast_value(dtype.cast_value(scores.unsafe_get(idx)) * sc),
          )
          idx = idx + 1
        }
      } else {
        let mut row = 0
        while row < t {
          let q_row = q_off + row * dh
          let mut col = 0
          while col < s {
            let k_row = k_base + col * dh
            let mut acc = 0.0
            let mut p = 0
            while p + 8 <= dh {
              acc = acc +
                qd.unsafe_get(q_row + p) * kd.unsafe_get(k_row + p) +
                qd.unsafe_get(q_row + p + 1) * kd.unsafe_get(k_row + p + 1) +
                qd.unsafe_get(q_row + p + 2) * kd.unsafe_get(k_row + p + 2) +
                qd.unsafe_get(q_row + p + 3) * kd.unsafe_get(k_row + p + 3) +
                qd.unsafe_get(q_row + p + 4) * kd.unsafe_get(k_row + p + 4) +
                qd.unsafe_get(q_row + p + 5) * kd.unsafe_get(k_row + p + 5) +
                qd.unsafe_get(q_row + p + 6) * kd.unsafe_get(k_row + p + 6) +
                qd.unsafe_get(q_row + p + 7) * kd.unsafe_get(k_row + p + 7)
              p = p + 8
            }
            while p < dh {
              acc = acc + qd.unsafe_get(q_row + p) * kd.unsafe_get(k_row + p)
              p = p + 1
            }
            scores.unsafe_set(
              row * s + col,
              dtype.cast_value(dtype.cast_value(acc) * sc),
            )
            col = col + 1
          }
          row = row + 1
        }
      }
      if has_mask || causal {
        let mask_head_base = if per_head_mask {
          sdpa_4d_mask_block_offset(mask_shape, bi, h, heads, kv_heads, t, s)
        } else {
          0
        }
        let mut row = 0
        while row < t {
          let mut col = 0
          while col < s {
            let idx = row * s + col
            let blocked = if bool_mask {
              let keep = mask_data.unsafe_get(mask_head_base + row * s + col) !=
                0.0
              !keep || (causal && col > row)
            } else {
              causal && col > row
            }
            let mut val = scores.unsafe_get(idx)
            if has_mask && !bool_mask {
              val = dtype.cast_value(
                val + mask_data.unsafe_get(mask_head_base + row * s + col),
              )
            }
            scores.unsafe_set(
              idx,
              if blocked {
                dtype.cast_value(-1.0e30)
              } else {
                val
              },
            )
            col = col + 1
          }
          row = row + 1
        }
      }
      let mut row2 = 0
      while row2 < t {
        let base = row2 * s
        let mut max_v = scores.unsafe_get(base)
        let mut k = 1
        while k < s {
          let v = scores.unsafe_get(base + k)
          if v > max_v {
            max_v = v
          }
          k = k + 1
        }
        let mut sum = 0.0
        let mut k2 = 0
        while k2 < s {
          let e = exp_kernel(scores.unsafe_get(base + k2) - max_v)
          scores.unsafe_set(base + k2, e)
          sum = sum + e
          k2 = k2 + 1
        }
        let inv = 1.0 / sum
        let mut k3 = 0
        while k3 < s {
          scores.unsafe_set(
            base + k3,
            dtype.cast_value(scores.unsafe_get(base + k3) * inv),
          )
          k3 = k3 + 1
        }
        row2 = row2 + 1
      }
      if tiled {
        matmul_kernel_into(scores, 0, t, s, vt, 0, s, dv, out_raw, 0)
      } else {
        let mut out_row = 0
        while out_row < t {
          matvec_into(
            vd,
            v_base,
            s,
            dv,
            scores,
            out_row * s,
            out_raw,
            out_row * dv,
          )
          out_row = out_row + 1
        }
      }
      let out_off = flat * t * dv
      let mut oi = 0
      while oi < t * dv {
        data.unsafe_set(out_off + oi, dtype.cast_value(out_raw.unsafe_get(oi)))
        oi = oi + 1
      }
      h = h + 1
    }
    bi = bi + 1
  }
  @tensor.Tensor::from_buffer(data, out_shape, dtype~, device~)
}

///|
/// Inference-only fast path for 4-D prefill shapes (`T > 1`, `S > 0`, no
/// recording and no input requires gradients). See `sdpa_fused_core` for the
/// arithmetic and mask contract.
fn sdpa_4d_prefill_fused(
  query : @tensor.Tensor,
  key : @tensor.Tensor,
  value : @tensor.Tensor,
  mask : @tensor.Tensor?,
  causal : Bool,
  sc : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let b = query.shape[0]
  let heads = query.shape[1]
  let kv_heads = key.shape[1]
  let t = query.shape[2]
  let dh = query.shape[3]
  let s = key.shape[2]
  let dv = value.shape[3]
  sdpa_fused_core(
    [b, heads, t, dv],
    b,
    heads,
    kv_heads,
    t,
    dh,
    s,
    dv,
    query.dtype,
    query.device,
    query.data,
    key.data,
    value.data,
    mask,
    causal,
    sc,
  )
}

///|
/// Inference-only fast path for the 3-D entry (`S > 0`, no recording and no
/// input requires gradients). A 3-D call is one head per batch, no mask and no
/// causal block, so it shares `sdpa_fused_core` and writes `[B, T, D]` directly
/// instead of copying each batch slice and concatenating the results.
fn sdpa_3d_fused(
  query : @tensor.Tensor,
  key : @tensor.Tensor,
  value : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let b = query.shape[0]
  let t = query.shape[1]
  let d = query.shape[2]
  let s = key.shape[1]
  let sc = 1.0 / d.to_double().sqrt()
  sdpa_fused_core(
    [b, t, d],
    b,
    1,
    1,
    t,
    d,
    s,
    d,
    query.dtype,
    query.device,
    query.data,
    key.data,
    value.data,
    None,
    false,
    sc,
  )
}

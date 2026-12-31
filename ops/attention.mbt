///|
/// Source head index of a 4-D mask for query head `h`. Three head axis lengths
/// are legal (validated at entry): `1` broadcasts to every head, `heads` is a
/// per-query-head mask, and `kv_heads` (under grouped-query attention, when it
/// differs from both) shares one block per KV group — query head `h` reads the
/// block of KV head `h / (heads / kv_heads)`, the same mapping the KV slices
/// use.
fn sdpa_4d_mask_head_source(
  m_heads : Int32,
  h : Int32,
  heads : Int32,
  kv_heads : Int32,
) -> Int32 {
  if m_heads == 1 {
    0
  } else if m_heads == heads {
    h
  } else {
    h / (heads / kv_heads)
  }
}

///|
/// Element offset of the `[T, S]` mask block read by query head `h` of batch
/// `bi`. Rank-2 masks are shared by every head (offset 0); a 4-D mask whose
/// batch axis is 1 broadcasts over batch, and its head axis is read through
/// `sdpa_4d_mask_head_source` (`1`, `heads`, or `kv_heads`), so one shared
/// block never has to be materialised `B * H` times. `t` is always the mask's
/// own row count (the decode path passes 1).
fn sdpa_4d_mask_block_offset(
  mask_shape : Array[Int32],
  bi : Int32,
  h : Int32,
  heads : Int32,
  kv_heads : Int32,
  t : Int32,
  s : Int32,
) -> Int32 {
  if mask_shape.length() != 4 {
    return 0
  }
  let m_heads = mask_shape[1]
  let b_src = if mask_shape[0] == 1 { 0 } else { bi }
  let h_src = sdpa_4d_mask_head_source(m_heads, h, heads, kv_heads)
  (b_src * m_heads + h_src) * (t * s)
}

///|
/// Scaled dot-product attention over `[B, T, D]` query/key/value tensors.
///
/// Implemented as a composition of existing tracked operators
/// (`narrow` → `reshape` → `matmul` → `softmax` → `mul_scalar` → `matmul` →
/// `stack`) instead of a hand-written kernel: the backward pass then comes from
/// the autograd graph, so there is no second derivative formula to keep in sync
/// with the forward one.
///
/// `matmul` in this library is 2-D, so the batch axis is peeled off and stitched
/// back with `stack`. Query and key must share a feature width, and value must
/// have as many rows as key has positions. The result is `[B, T, D]`.
pub fn scaled_dot_product_attention(
  query : @tensor.Tensor,
  key : @tensor.Tensor,
  value : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if query.rank() != 3 || key.rank() != 3 || value.rank() != 3 {
    raise @core.InvalidArgument(
      "scaled_dot_product_attention expects [B, T, D] tensors",
    )
  }
  let b = query.shape[0]
  let t = query.shape[1]
  let d = query.shape[2]
  if key.shape[0] != b || value.shape[0] != b {
    raise @core.ShapeMismatch("attention batch sizes differ")
  }
  if key.shape[2] != d || value.shape[2] != d {
    raise @core.ShapeMismatch(
      "attention feature widths differ: query \{d}, key \{key.shape[2]}, value \{value.shape[2]}",
    )
  }
  let s = key.shape[1]
  if value.shape[1] != s {
    raise @core.ShapeMismatch(
      "attention value rows \{value.shape[1]} must match key rows \{s}",
    )
  }
  // An empty batch is a legitimate input — a drained loader, a filtered eval set.
  // Every other operator in the library answers `N = 0` with an empty tensor of
  // the declared shape, and this kernel has to as well: the loop below starts
  // from `heads[0]`, and with `B = 0` there is no slice 0, so the join used to
  // reach into an empty array and take the process down with a `PanicError`.
  if b == 0 {
    return @tensor.zeros([0, t, d], dtype=query.dtype, device=query.device)
  }
  let needs_grad = @core.is_grad_enabled() &&
    (query.requires_grad || key.requires_grad || value.requires_grad)
  if t > 0 && s > 0 && !needs_grad && query.dtype.is_float() {
    // Keep dtype/device refusals in the same order as the composed path's two
    // matmuls; non-float inputs fall through to softmax so its registered
    // "softmax expects a float dtype" refusal stays the one the caller sees.
    check_compatible(query, key)
    check_compatible(query, value)
    return sdpa_3d_fused(query, key, value)
  }
  let scale = 1.0 / d.to_double().sqrt()
  let heads : Array[@tensor.Tensor] = []
  let mut i = 0
  while i < b {
    let q = narrow(query, 0, i, 1).reshape([t, d])
    let k = narrow(key, 0, i, 1).reshape([s, d])
    let v = narrow(value, 0, i, 1).reshape([s, d])
    let scores = mul_scalar(matmul(q, k.transpose(0, 1)), scale)
    let probs = softmax(scores, dim=-1)
    let out = matmul(probs, v)
    heads.push(out.reshape([1, t, d]))
    i = i + 1
  }
  // `stack` would add a new axis; the batch axis already exists, so the heads
  // are joined with `concat` instead.
  let mut acc = heads[0]
  let mut j = 1
  while j < b {
    acc = concat(acc, heads[j], dim=0)
    j = j + 1
  }
  acc
}

///|
/// Scaled dot-product attention over `[B, H, T, Dh]` — the 4-D layout a decoder
/// actually calls (batch × heads × time × head-dim), with the mask and causal
/// switches the 3-D entry point above does not have.
///
/// `B * H` is peeled the same way the 3-D version peels `B`, so the per-slice
/// body — and its gradient — is the one already exercised there, not a second
/// kernel kept in sync by hand.
///
/// Grouped-query attention is accepted directly: `key` and `value` may have
/// `H_kv` heads with `H % H_kv == 0`, and each KV head is shared by the
/// `H / H_kv` consecutive query heads in its group (the same mapping as
/// PyTorch's `enable_gqa`). With `H_kv == H` every head keeps its own KV slice
/// and the computation is unchanged.
///
/// `mask` takes the following shapes and two dtypes, and the combination is the
/// point:
///
///   - `[T, S]` shared by every head, `[B, H, T, S]` per head, `[B, H_kv, T, S]`
///     per KV head under grouped-query attention (each KV block is shared by
///     its `H / H_kv` query heads), or a 4-D mask whose batch axis and/or head
///     axis is `1` (`[1, 1, T, S]`, `[B, 1, T, S]`, `[1, H, T, S]`) — a size-1
///     axis broadcasts over that axis, so one mask shared by all heads never
///     has to be materialised `H` times;
///   - `BOOL`, where a non-zero entry means **attend** and a zero excludes that
///     key (PyTorch's polarity, and the opposite of `masked_fill`'s "non-zero
///     means replace" — the two are bridged below rather than left to the
///     caller to get backwards);
///   - or the score dtype, where the mask is an **additive bias** (`-inf` for a
///     padding mask, a learned relative-position table, `log(0.5)` for a
///     randomised one).
///
/// `causal` blocks key `j` for query `i` when `j > i`. It composes with `mask`
/// by conjunction, and the block is applied *after* scaling, so `scale` cannot
/// push a masked score back into the visible range.
///
/// A query row that ends up with **no key at all** is refused instead of
/// answered. Softmax over an all-blocked row returns the uniform distribution:
/// the mean of the values under a mask that said "attend to nothing" — a
/// plausible-looking number with no meaning, and one that trains silently wrong.
/// `T > S` with `causal` is refused for exactly that reason, named as such.
/// The refusal is computed from the block structure actually applied, so causal
/// and a `BOOL` mask that each leave a key but together leave none still raise.
/// A float bias mask is *not* checked: `-inf` and `-1e30` are indistinguishable
/// from "a very unlikely key" without guessing a threshold, so that case stays
/// the caller's to keep well-formed.
///
/// `dropout` is deliberately absent. This layer has no training flag, so an
/// argument named `dropout` would either always fire (eval numbers that move
/// every call, no seed to reproduce them) or never fire (a silently ignored
/// argument, which is the failure mode this file's sibling guards exist to
/// avoid). Put `nn.Dropout` on the attention weights in the caller instead.
pub fn scaled_dot_product_attention_4d(
  query : @tensor.Tensor,
  key : @tensor.Tensor,
  value : @tensor.Tensor,
  mask? : @tensor.Tensor,
  causal~ : Bool = false,
  scale? : Double,
) -> @tensor.Tensor raise @core.TorchError {
  if query.rank() != 4 || key.rank() != 4 || value.rank() != 4 {
    raise @core.InvalidArgument(
      "scaled_dot_product_attention_4d expects [B, H, T, D] tensors, got \{@core.shape_to_str(query.shape)}, \{@core.shape_to_str(key.shape)}, \{@core.shape_to_str(value.shape)}",
    )
  }
  check_compatible(query, key)
  check_compatible(query, value)
  let b = query.shape[0]
  let heads = query.shape[1]
  let kv_heads = key.shape[1]
  let t = query.shape[2]
  let dh = query.shape[3]
  let s = key.shape[2]
  let dv = value.shape[3]
  if key.shape[0] != b || key.shape[3] != dh {
    raise @core.ShapeMismatch(
      "attention key shape \{@core.shape_to_str(key.shape)} must be [\{b}, H_kv, S, \{dh}]",
    )
  }
  if heads == 0 {
    if kv_heads != 0 {
      raise @core.ShapeMismatch(
        "attention query has 0 heads but key has \{kv_heads} heads",
      )
    }
  } else if kv_heads == 0 || heads % kv_heads != 0 {
    raise @core.ShapeMismatch(
      "attention query heads \{heads} must be a multiple of key heads \{kv_heads}",
    )
  }
  if value.shape[0] != b || value.shape[1] != kv_heads || value.shape[2] != s {
    raise @core.ShapeMismatch(
      "attention value shape \{@core.shape_to_str(value.shape)} must be [\{b}, \{kv_heads}, \{s}, Dv]",
    )
  }
  let sc = match scale {
    Some(v) => v
    None => 1.0 / dh.to_double().sqrt()
  }
  // The mask is judged before any of it is used, so a wrong rank or dtype is
  // named once instead of surfacing as a shape error from inside a head loop.
  let per_head_mask = match mask {
    None => false
    Some(m) =>
      if m.rank() == 2 {
        if m.shape[0] != t || m.shape[1] != s {
          raise @core.ShapeMismatch(
            "attention mask shape \{@core.shape_to_str(m.shape)} must be [\{t}, \{s}]",
          )
        }
        false
      } else if m.rank() == 4 {
        // A size-1 batch axis broadcasts over batch. The head axis may be `1`
        // (all heads share one block), `H` (one block per query head), or
        // `H_kv` under GQA (one block per KV group, read by the query heads
        // that share that KV head). Accepting `[1, 1, T, S]` and `[B, H_kv, T, S]`
        // keeps a caller from materialising `B * H` copies of one block.
        let head_ok = m.shape[1] == 1 ||
          m.shape[1] == heads ||
          m.shape[1] == kv_heads
        if (m.shape[0] != 1 && m.shape[0] != b) ||
          !head_ok ||
          m.shape[2] != t ||
          m.shape[3] != s {
          let head_desc = if kv_heads == heads || kv_heads == 1 {
            "\{heads} or 1"
          } else {
            "\{heads} or \{kv_heads} or 1"
          }
          raise @core.ShapeMismatch(
            "attention mask shape \{@core.shape_to_str(m.shape)} must be [\{t}, \{s}] or [\{b} or 1, \{head_desc}, \{t}, \{s}]",
          )
        }
        true
      } else {
        raise @core.InvalidArgument(
          "attention mask must be [T, S] or [B, H, T, S], got rank \{m.rank()}",
        )
      }
  }
  let bool_mask = match mask {
    None => false
    Some(m) => m.dtype == @core.BOOL
  }
  if !bool_mask {
    match mask {
      None => ()
      Some(m) =>
        if m.dtype != query.dtype {
          raise @core.DTypeMismatch(
            "attention mask dtype \{m.dtype.to_str()} must be bool or the score dtype \{query.dtype.to_str()}",
          )
        }
    }
  }
  // An empty batch × head is a legitimate input (a drained loader, a filtered
  // eval set), and every other operator answers `N = 0` with an empty tensor of
  // the declared shape rather than reaching into `slices[0]`.
  if b * heads == 0 {
    return @tensor.zeros(
      [b, heads, t, dv],
      dtype=query.dtype,
      device=query.device,
    )
  }
  if causal && t > s {
    raise @core.InvalidArgument(
      "causal attention with T = \{t} query rows over S = \{s} keys leaves row \{s} with no key",
    )
  }
  let mask_needs_grad = match mask {
    Some(m) => !bool_mask && m.requires_grad
    None => false
  }
  let needs_grad = @core.is_grad_enabled() &&
    (
      query.requires_grad ||
      key.requires_grad ||
      value.requires_grad ||
      mask_needs_grad
    )
  if t == 1 && s > 0 && !needs_grad {
    return sdpa_4d_decode_fused(query, key, value, mask, causal, sc)
  }
  if t > 1 && s > 0 && !needs_grad {
    return sdpa_4d_prefill_fused(query, key, value, mask, causal, sc)
  }
  let n_rep = if kv_heads == 0 { 0 } else { heads / kv_heads }
  let qf = query.reshape([b * heads, t, dh])
  let kf = key.reshape([b * kv_heads, s, dh])
  let vf = value.reshape([b * kv_heads, s, dv])
  // A block shared by every head is built once: causal-only and `[T, S]` BOOL
  // masks are the two common cases, and rebuilding them per head is `B * H` copies
  // of the same `T * S` loop. A float `[T, S]` mask is an additive bias, not a
  // keep/block mask: it is added to every head below, and causal stays a separate
  // blocker applied after the bias.
  let causal_only = if causal {
    Some(causal_block(t, s, query.dtype))
  } else {
    None
  }
  let shared_block = match mask {
    None => causal_only
    Some(m) =>
      if m.rank() == 2 {
        if bool_mask {
          Some(combined_block(m, causal, t, s, query.dtype))
        } else {
          causal_only
        }
      } else {
        None
      }
  }
  let slices : Array[@tensor.Tensor] = []
  let mut i = 0
  while i < b * heads {
    let batch_idx = i / heads
    let head_idx = i % heads
    let kv_idx = batch_idx * kv_heads + head_idx / n_rep
    let q = narrow(qf, 0, i, 1).reshape([t, dh])
    let k = narrow(kf, 0, kv_idx, 1).reshape([s, dh])
    let v = narrow(vf, 0, kv_idx, 1).reshape([s, dv])
    let mut scores = mul_scalar(matmul(q, k.transpose(0, 1)), sc)
    let mut block : @tensor.Tensor? = shared_block
    match mask {
      None => ()
      Some(m) =>
        if per_head_mask {
          // A 4-D mask may broadcast its batch axis (length 1) and may share a
          // head block across a KV group (head axis = H_kv), so both indices go
          // through the same mapping the fused paths use.
          let m_batch = if m.shape[0] == 1 { 0 } else { i / heads }
          let m_head = sdpa_4d_mask_head_source(
            m.shape[1],
            i % heads,
            heads,
            kv_heads,
          )
          let mh = narrow(narrow(m, 0, m_batch, 1), 1, m_head, 1).reshape([t, s])
          if bool_mask {
            block = Some(combined_block(mh, causal, t, s, query.dtype))
          } else {
            scores = add(scores, mh)
            block = causal_only
          }
        } else if !bool_mask {
          scores = add(scores, m)
          block = causal_only
        }
    }
    match block {
      Some(blk) => scores = masked_fill(scores, blk, value=-1.0e30)
      None => ()
    }
    let probs = softmax(scores, dim=-1)
    slices.push(matmul(probs, v).reshape([1, t, dv]))
    i = i + 1
  }
  let mut acc = slices[0]
  let mut j = 1
  while j < b * heads {
    acc = concat(acc, slices[j], dim=0)
    j = j + 1
  }
  acc.reshape([b, heads, t, dv])
}

///|
/// Inference-only fast path for the decode shape `T = 1` (no recording and no
/// input requires gradients): computes each head straight into the final output
/// buffer, without the per-head `reshape`/`narrow` copies, transposed K, temporary
/// score/prob tensors, or final `concat`.
///
/// Every arithmetic boundary reproduces the composed path bit for bit: the QK dot
/// uses `matvec_into`'s 8-term `p`-block expression, each op boundary applies
/// `dtype.cast_value` like `tracked_output`, softmax scans the row in the same
/// order and casts probabilities, and `probs @ V` uses the same 8-row `matvec_into`
/// accumulation. BOOL masks and causal keep the composed path's keep/block rule
/// and its `no key` refusal; float masks stay additive before the causal overwrite.
fn sdpa_4d_decode_fused(
  query : @tensor.Tensor,
  key : @tensor.Tensor,
  value : @tensor.Tensor,
  mask : @tensor.Tensor?,
  causal : Bool,
  sc : Double,
) -> @tensor.Tensor raise @core.TorchError {
  let b = query.shape[0]
  let heads = query.shape[1]
  let dh = query.shape[3]
  let kv_heads = key.shape[1]
  let s = key.shape[2]
  let dv = value.shape[3]
  let n_rep = heads / kv_heads
  let dtype = query.dtype
  let qd = query.data
  let kd = key.data
  let vd = value.data
  let has_mask = match mask {
    Some(_) => true
    None => false
  }
  let bool_mask = match mask {
    Some(m) => m.dtype == @core.BOOL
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
  let data = Array::make(b * heads * dv, 0.0)
  let mut bi = 0
  while bi < b {
    let mut h = 0
    while h < heads {
      let flat = bi * heads + h
      let kv = bi * kv_heads + h / n_rep
      let q_off = flat * dh
      let k_base = kv * s * dh
      let v_base = kv * s * dv
      let mask_base = sdpa_4d_mask_block_offset(
        mask_shape, bi, h, heads, kv_heads, 1, s,
      )
      let scores = Array::make(s, 0.0)
      let mut kept = 0
      let mut j = 0
      while j < s {
        let k_row = k_base + j * dh
        let mut acc = 0.0
        let mut p = 0
        while p + 8 <= dh {
          acc = acc +
            qd.unsafe_get(q_off + p) * kd.unsafe_get(k_row + p) +
            qd.unsafe_get(q_off + p + 1) * kd.unsafe_get(k_row + p + 1) +
            qd.unsafe_get(q_off + p + 2) * kd.unsafe_get(k_row + p + 2) +
            qd.unsafe_get(q_off + p + 3) * kd.unsafe_get(k_row + p + 3) +
            qd.unsafe_get(q_off + p + 4) * kd.unsafe_get(k_row + p + 4) +
            qd.unsafe_get(q_off + p + 5) * kd.unsafe_get(k_row + p + 5) +
            qd.unsafe_get(q_off + p + 6) * kd.unsafe_get(k_row + p + 6) +
            qd.unsafe_get(q_off + p + 7) * kd.unsafe_get(k_row + p + 7)
          p = p + 8
        }
        while p < dh {
          acc = acc + qd.unsafe_get(q_off + p) * kd.unsafe_get(k_row + p)
          p = p + 1
        }
        let mut val = dtype.cast_value(dtype.cast_value(acc) * sc)
        if has_mask && !bool_mask {
          val = dtype.cast_value(val + mask_data.unsafe_get(mask_base + j))
        }
        let blocked = if bool_mask {
          let keep = mask_data.unsafe_get(mask_base + j) != 0.0
          if keep && !(causal && j > 0) {
            kept = kept + 1
          }
          !keep || (causal && j > 0)
        } else {
          causal && j > 0
        }
        scores.unsafe_set(
          j,
          if blocked {
            dtype.cast_value(-1.0e30)
          } else {
            val
          },
        )
        j = j + 1
      }
      if bool_mask && kept == 0 {
        let row = 0
        raise @core.InvalidArgument(
          "attention mask leaves query row \{row} with no key",
        )
      }
      let mut max_v = scores.unsafe_get(0)
      let mut k = 1
      while k < s {
        let v = scores.unsafe_get(k)
        if v > max_v {
          max_v = v
        }
        k = k + 1
      }
      let mut sum = 0.0
      let mut k2 = 0
      while k2 < s {
        let e = exp_kernel(scores.unsafe_get(k2) - max_v)
        scores.unsafe_set(k2, e)
        sum = sum + e
        k2 = k2 + 1
      }
      let inv = 1.0 / sum
      let mut k3 = 0
      while k3 < s {
        scores.unsafe_set(k3, dtype.cast_value(scores.unsafe_get(k3) * inv))
        k3 = k3 + 1
      }
      let out = Array::make(dv, 0.0)
      let mut p = 0
      while p + 8 <= s {
        let w0 = scores.unsafe_get(p)
        let w1 = scores.unsafe_get(p + 1)
        let w2 = scores.unsafe_get(p + 2)
        let w3 = scores.unsafe_get(p + 3)
        let w4 = scores.unsafe_get(p + 4)
        let w5 = scores.unsafe_get(p + 5)
        let w6 = scores.unsafe_get(p + 6)
        let w7 = scores.unsafe_get(p + 7)
        let b0 = v_base + p * dv
        let b1 = b0 + dv
        let b2 = b1 + dv
        let b3 = b2 + dv
        let b4 = b3 + dv
        let b5 = b4 + dv
        let b6 = b5 + dv
        let b7 = b6 + dv
        let mut d = 0
        while d < dv {
          out.unsafe_set(
            d,
            out.unsafe_get(d) +
            w0 * vd.unsafe_get(b0 + d) +
            w1 * vd.unsafe_get(b1 + d) +
            w2 * vd.unsafe_get(b2 + d) +
            w3 * vd.unsafe_get(b3 + d) +
            w4 * vd.unsafe_get(b4 + d) +
            w5 * vd.unsafe_get(b5 + d) +
            w6 * vd.unsafe_get(b6 + d) +
            w7 * vd.unsafe_get(b7 + d),
          )
          d = d + 1
        }
        p = p + 8
      }
      while p < s {
        let w = scores.unsafe_get(p)
        let base = v_base + p * dv
        let mut d = 0
        while d < dv {
          out.unsafe_set(d, out.unsafe_get(d) + w * vd.unsafe_get(base + d))
          d = d + 1
        }
        p = p + 1
      }
      let out_off = flat * dv
      let mut d = 0
      while d < dv {
        data.unsafe_set(out_off + d, dtype.cast_value(out.unsafe_get(d)))
        d = d + 1
      }
      h = h + 1
    }
    bi = bi + 1
  }
  @tensor.Tensor::from_buffer(
    data,
    [b, heads, 1, dv],
    dtype~,
    device=query.device,
  )
}

///|
/// `[T, S]` blocker for a causal mask: entry `1.0` where key `j > i`.
///
/// Refuses a row that keeps nothing, because that row's softmax would be uniform.
fn causal_block(
  t : Int32,
  s : Int32,
  dtype : @core.DType,
) -> @tensor.Tensor raise @core.TorchError {
  let data = Array::make(t * s, 0.0)
  let mut row = 0
  while row < t {
    let mut kept = 0
    let mut col = 0
    while col < s {
      if col > row {
        data[row * s + col] = 1.0
      } else {
        kept = kept + 1
      }
      col = col + 1
    }
    if kept == 0 {
      raise @core.InvalidArgument(
        "causal mask leaves query row \{row} with no key",
      )
    }
    row = row + 1
  }
  @tensor.Tensor::from_data(data, [t, s], dtype~)
}

///|
/// `[T, S]` blocker for a `BOOL` mask, optionally conjoined with causal:
/// entry `1.0` where the key is excluded.
///
/// The polarity conversion lives here: `masked_fill` replaces where its mask is
/// **non-zero**, while a boolean attention mask *keeps* where it is non-zero, so
/// feeding the user's mask straight in would invert the meaning of every bit.
/// The conjunction is also where "each mask alone leaves a key, together they
/// leave none" is caught.
fn combined_block(
  mask : @tensor.Tensor,
  causal : Bool,
  t : Int32,
  s : Int32,
  dtype : @core.DType,
) -> @tensor.Tensor raise @core.TorchError {
  let data = Array::make(t * s, 0.0)
  let mut row = 0
  while row < t {
    let mut kept = 0
    let mut col = 0
    while col < s {
      let causal_block = causal && col > row
      let mask_block = mask.data[row * s + col] == 0.0
      if causal_block || mask_block {
        data[row * s + col] = 1.0
      } else {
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
  @tensor.Tensor::from_data(data, [t, s], dtype~)
}

///|

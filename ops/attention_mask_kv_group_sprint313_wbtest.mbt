///|
/// S313 / 0.1.467：`scaled_dot_product_attention_4d` 的 4-D 掩码在 GQA 下接受
/// head 轴等于 `H_kv`（`[B, H_kv, T, S]` 或 `[1, H_kv, T, S]`）：第 `kv` 个 KV 头
/// 那一块由第 `kv * (H / H_kv) .. kv * (H / H_kv) + H / H_kv - 1` 个查询头共享，
/// 与 KV 切片用的是同一个分组映射。参照仍是物化后的 `[B, H, T, S]` 逐位对拍，
/// 覆盖组合路（带梯度）、prefill 融合路（`T > 1`）与 decode 融合路（`T = 1`）。

///|
/// 把 `[sb, sh, T, S]` 的掩码按 batch / head 轴展开成 `[B, H, T, S]`：batch 轴
/// 为 1 广播；head 轴取 `1` 广播、取 `H` 逐头、取 `H_kv` 时按 GQA 组共享。
fn s313_expand(
  src : Array[Double],
  ms : Array[Int32],
  b : Int32,
  h : Int32,
  kv : Int32,
) -> Array[Double] {
  let sb = ms[0]
  let sh = ms[1]
  let t = ms[2]
  let s = ms[3]
  let out = Array::make(b * h * t * s, 0.0)
  let n = t * s
  let mut bi = 0
  while bi < b {
    let mut hi = 0
    while hi < h {
      let src_b = if sb == 1 { 0 } else { bi }
      let src_h = if sh == 1 { 0 } else if sh == h { hi } else { hi / (h / kv) }
      let src_base = (src_b * sh + src_h) * n
      let out_base = (bi * h + hi) * n
      let mut i = 0
      while i < n {
        out[out_base + i] = src[src_base + i]
        i = i + 1
      }
      hi = hi + 1
    }
    bi = bi + 1
  }
  out
}

///|
fn s313_same(a : @tensor.Tensor, b : @tensor.Tensor) -> Unit raise {
  assert_eq(a.shape, b.shape)
  assert_eq(a.numel(), b.numel())
  for i in 0..<a.numel() {
    assert_eq(a.data[i], b.data[i])
  }
}

///|
/// 对一个 4-D 掩码（广播形或 KV 组形）与它展开后的 `[B, H, T, S]` 对照跑三条路：
/// 组合路带梯度（强制不走融合核）、无梯度路按 `T` 进 prefill / decode 融合核。
/// 掩码广播版与物化版逐位相同，且无梯度路与组合路逐位相同。
fn s313_run(
  qd : Array[Double],
  kd : Array[Double],
  vd : Array[Double],
  b : Int32,
  h : Int32,
  kv : Int32,
  t : Int32,
  s : Int32,
  dh : Int32,
  dv : Int32,
  md : Array[Double],
  ms : Array[Int32],
  mdtype : @core.DType,
  causal : Bool,
  dtype : @core.DType,
) -> Unit raise {
  let qshape : Array[Int32] = [b, h, t, dh]
  let kshape : Array[Int32] = [b, kv, s, dh]
  let vshape : Array[Int32] = [b, kv, s, dv]
  let full = s313_expand(md, ms, b, h, kv)
  let full_shape : Array[Int32] = [b, h, t, s]
  let slow_b = scaled_dot_product_attention_4d(
    @tensor.Tensor::from_data(qd, qshape, dtype~, requires_grad=true),
    @tensor.Tensor::from_data(kd, kshape, dtype~),
    @tensor.Tensor::from_data(vd, vshape, dtype~),
    mask=@tensor.Tensor::from_data(md, ms, dtype=mdtype),
    causal~,
  )
  let slow_f = scaled_dot_product_attention_4d(
    @tensor.Tensor::from_data(qd, qshape, dtype~, requires_grad=true),
    @tensor.Tensor::from_data(kd, kshape, dtype~),
    @tensor.Tensor::from_data(vd, vshape, dtype~),
    mask=@tensor.Tensor::from_data(full, full_shape, dtype=mdtype),
    causal~,
  )
  s313_same(slow_b, slow_f)
  let fast_b = @core.no_grad(fn() raise @core.TorchError {
    scaled_dot_product_attention_4d(
      @tensor.Tensor::from_data(qd, qshape, dtype~),
      @tensor.Tensor::from_data(kd, kshape, dtype~),
      @tensor.Tensor::from_data(vd, vshape, dtype~),
      mask=@tensor.Tensor::from_data(md, ms, dtype=mdtype),
      causal~,
    )
  })
  let fast_f = @core.no_grad(fn() raise @core.TorchError {
    scaled_dot_product_attention_4d(
      @tensor.Tensor::from_data(qd, qshape, dtype~),
      @tensor.Tensor::from_data(kd, kshape, dtype~),
      @tensor.Tensor::from_data(vd, vshape, dtype~),
      mask=@tensor.Tensor::from_data(full, full_shape, dtype=mdtype),
      causal~,
    )
  })
  s313_same(fast_b, fast_f)
  s313_same(fast_b, slow_b)
  assert_eq(fast_b.graph_size(), 1)
  assert_false(fast_b.requires_grad)
}

///|
fn s313_make_bool(ms : Array[Int32], s : Int32) -> Array[Double] {
  let n = ms[0] * ms[1] * ms[2] * ms[3]
  Array::makei(n, i => {
    // 每行第 0 列必保留（causal 下每行至少一个 key）；其余位置按全局下标变化，
    // 使不同 batch / KV 头的块彼此不同——分组映射取错（例如把查询头号直接当
    // 掩码头号读）会让组 1 的各头读到别的块，逐位对拍立刻对不上。
    if i % s == 0 {
      1.0
    } else if (i * 7 + 3) % 5 == 0 {
      0.0
    } else {
      1.0
    }
  })
}

///|
fn s313_make_bias(ms : Array[Int32]) -> Array[Double] {
  let n = ms[0] * ms[1] * ms[2] * ms[3]
  Array::makei(n, i => ((i * 11 % 17).to_double() - 8.0) * 0.125)
}

///|
test "s313 a per-KV-head 4D mask equals the materialised mask on prefill and grad paths" {
  let b = 2
  let h = 4
  let kv = 2
  let t = 3
  let s = 5
  let dh = 4
  let dv = 3
  let qd = Array::makei(b * h * t * dh, i => {
    ((i * 7 % 13).to_double() - 6.0) * 0.25
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 5 % 17).to_double() - 8.0) * 0.2
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 3 % 11).to_double() - 5.0) * 0.3
  })
  let shapes : Array[Array[Int32]] = [[1, kv, t, s], [b, kv, t, s]]
  for ms in shapes {
    for causal in [false, true] {
      s313_run(
        qd,
        kd,
        vd,
        b,
        h,
        kv,
        t,
        s,
        dh,
        dv,
        s313_make_bool(ms, s),
        ms,
        @core.BOOL,
        causal,
        @core.F64,
      )
      s313_run(
        qd,
        kd,
        vd,
        b,
        h,
        kv,
        t,
        s,
        dh,
        dv,
        s313_make_bias(ms),
        ms,
        @core.F64,
        causal,
        @core.F64,
      )
      s313_run(
        qd,
        kd,
        vd,
        b,
        h,
        kv,
        t,
        s,
        dh,
        dv,
        s313_make_bias(ms),
        ms,
        @core.F32,
        causal,
        @core.F32,
      )
    }
  }
  // 对照：`H_kv == H`（MHA）时 head 轴等于 `H` 仍是逐头掩码，不被组映射改名。
  let b2 = 1
  let h2 = 2
  let t2 = 2
  let s2 = 3
  let qd2 = Array::makei(b2 * h2 * t2 * 2, i => {
    ((i * 5 % 9).to_double() - 4.0) * 0.25
  })
  let kd2 = Array::makei(b2 * h2 * s2 * 2, i => {
    ((i * 3 % 7).to_double() - 3.0) * 0.2
  })
  let vd2 = Array::makei(b2 * h2 * s2 * 2, i => {
    ((i * 7 % 11).to_double() - 5.0) * 0.3
  })
  let ms2 : Array[Int32] = [1, h2, t2, s2]
  s313_run(
    qd2,
    kd2,
    vd2,
    b2,
    h2,
    h2,
    t2,
    s2,
    2,
    2,
    s313_make_bias(ms2),
    ms2,
    @core.F64,
    false,
    @core.F64,
  )
}

///|
test "s313 per-KV-head 4D masks equal the materialised mask on the decode fused path" {
  let b = 2
  let h = 4
  let kv = 2
  let t = 1
  let s = 6
  let dh = 4
  let dv = 3
  let qd = Array::makei(b * h * t * dh, i => {
    ((i * 3 % 11).to_double() - 5.0) * 0.3
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 13 % 19).to_double() - 9.0) * 0.2
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 5 % 7).to_double() - 3.0) * 0.4
  })
  let shapes : Array[Array[Int32]] = [[1, kv, t, s], [b, kv, t, s]]
  for ms in shapes {
    for causal in [false, true] {
      s313_run(
        qd,
        kd,
        vd,
        b,
        h,
        kv,
        t,
        s,
        dh,
        dv,
        s313_make_bool(ms, s),
        ms,
        @core.BOOL,
        causal,
        @core.F64,
      )
      s313_run(
        qd,
        kd,
        vd,
        b,
        h,
        kv,
        t,
        s,
        dh,
        dv,
        s313_make_bias(ms),
        ms,
        @core.F64,
        causal,
        @core.F64,
      )
    }
  }
}

///|
test "s313 a per-KV-head additive mask accumulates the gradient of its whole group" {
  let b = 2
  let h = 4
  let kv = 2
  let t = 3
  let s = 4
  let dh = 2
  let dv = 2
  let n_rep = h / kv
  let qd = Array::makei(b * h * t * dh, i => {
    ((i * 7 % 11).to_double() - 5.0) * 0.25
  })
  let kd = Array::makei(b * kv * s * dh, i => {
    ((i * 5 % 9).to_double() - 4.0) * 0.3
  })
  let vd = Array::makei(b * kv * s * dv, i => {
    ((i * 3 % 7).to_double() - 3.0) * 0.4
  })
  let ms : Array[Int32] = [1, kv, t, s]
  let bias = s313_make_bias(ms)
  let full = s313_expand(bias, ms, b, h, kv)
  let q = @tensor.Tensor::from_data(qd, [b, h, t, dh], dtype=@core.F64)
  let k = @tensor.Tensor::from_data(kd, [b, kv, s, dh], dtype=@core.F64)
  let v = @tensor.Tensor::from_data(vd, [b, kv, s, dv], dtype=@core.F64)
  let mask = @tensor.Tensor::from_data(
    bias,
    ms,
    dtype=@core.F64,
    requires_grad=true,
  )
  let out = scaled_dot_product_attention_4d(q, k, v, mask~, causal=true)
  sum(out).backward()
  let g = match mask.grad {
    Some(g) => g
    None => abort("per-KV-head mask did not receive a gradient")
  }
  assert_eq(g.length(), kv * t * s)
  let ref_mask = @tensor.Tensor::from_data(
    full,
    [b, h, t, s],
    dtype=@core.F64,
    requires_grad=true,
  )
  let out_ref = scaled_dot_product_attention_4d(
    q,
    k,
    v,
    mask=ref_mask,
    causal=true,
  )
  sum(out_ref).backward()
  let g_ref = match ref_mask.grad {
    Some(g) => g
    None => abort("materialised mask did not receive a gradient")
  }
  let n = t * s
  let mut kv_idx = 0
  while kv_idx < kv {
    let mut i = 0
    while i < n {
      let mut expected = 0.0
      let mut bi = 0
      while bi < b {
        let mut r = 0
        while r < n_rep {
          let hi = kv_idx * n_rep + r
          expected = expected + g_ref[(bi * h + hi) * n + i]
          r = r + 1
        }
        bi = bi + 1
      }
      let at = kv_idx * n + i
      assert_true(
        (g[at] - expected).abs() < 1.0e-11,
        msg="mask gradient element \{at}: \{g[at]} != \{expected}",
      )
      i = i + 1
    }
    kv_idx = kv_idx + 1
  }
}

///|
fn s313_shape_message(
  q : @tensor.Tensor,
  k : @tensor.Tensor,
  v : @tensor.Tensor,
  mask : @tensor.Tensor,
  no_grad : Bool,
) -> String {
  try {
    let run = fn() raise @core.TorchError {
      ignore(scaled_dot_product_attention_4d(q, k, v, mask~))
    }
    if no_grad {
      @core.no_grad(run)
    } else {
      run()
    }
    "no error"
  } catch {
    @core.ShapeMismatch(m) => m
    _ => "wrong error type"
  }
}

///|
test "s313 a 4D mask head axis outside {1, H, H_kv} is refused by name" {
  // GQA：H = 4，H_kv = 2，掩码 head 槽写 `4 or 2 or 1`。
  let q = @tensor.zeros([2, 4, 3, 2], dtype=@core.F64)
  let k = @tensor.zeros([2, 2, 4, 2], dtype=@core.F64)
  let v = @tensor.zeros([2, 2, 4, 2], dtype=@core.F64)
  let gqa_cases : Array[(Array[Int32], String)] = [
    (
      [1, 3, 3, 4],
      "attention mask shape [1, 3, 3, 4] must be [3, 4] or [2 or 1, 4 or 2 or 1, 3, 4]",
    ),
    (
      [3, 2, 3, 4],
      "attention mask shape [3, 2, 3, 4] must be [3, 4] or [2 or 1, 4 or 2 or 1, 3, 4]",
    ),
    (
      [1, 2, 2, 4],
      "attention mask shape [1, 2, 2, 4] must be [3, 4] or [2 or 1, 4 or 2 or 1, 3, 4]",
    ),
  ]
  for c in gqa_cases {
    let mask = @tensor.zeros(c.0, dtype=@core.BOOL)
    assert_eq(s313_shape_message(q, k, v, mask, false), c.1)
    assert_eq(s313_shape_message(q, k, v, mask, true), c.1)
  }
  // MHA（H_kv == H）：文案不多列一个重复的 KV 头数，`[1, 2, 3, 4]` 仍被拒。
  let km = @tensor.zeros([2, 4, 4, 2], dtype=@core.F64)
  let vm = @tensor.zeros([2, 4, 4, 2], dtype=@core.F64)
  let mask_m = @tensor.zeros([1, 2, 3, 4], dtype=@core.BOOL)
  let expected_mha = "attention mask shape [1, 2, 3, 4] must be [3, 4] or [2 or 1, 4 or 1, 3, 4]"
  assert_eq(s313_shape_message(q, km, vm, mask_m, false), expected_mha)
  assert_eq(s313_shape_message(q, km, vm, mask_m, true), expected_mha)
  // 单 KV 头（H_kv = 1）：`1` 已经是广播，文案同样只列 `H or 1`。
  let k1 = @tensor.zeros([2, 1, 4, 2], dtype=@core.F64)
  let v1 = @tensor.zeros([2, 1, 4, 2], dtype=@core.F64)
  let mask_2 = @tensor.zeros([1, 2, 3, 4], dtype=@core.BOOL)
  let expected_kv1 = "attention mask shape [1, 2, 3, 4] must be [3, 4] or [2 or 1, 4 or 1, 3, 4]"
  assert_eq(s313_shape_message(q, k1, v1, mask_2, false), expected_kv1)
  assert_eq(s313_shape_message(q, k1, v1, mask_2, true), expected_kv1)
}

///|
fn s313_row_message(
  q : @tensor.Tensor,
  k : @tensor.Tensor,
  v : @tensor.Tensor,
  mask : @tensor.Tensor,
  no_grad : Bool,
) -> String {
  try {
    let run = fn() raise @core.TorchError {
      ignore(scaled_dot_product_attention_4d(q, k, v, mask~))
    }
    if no_grad {
      @core.no_grad(run)
    } else {
      run()
    }
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
}

///|
test "s313 a per-KV-head BOOL mask that blocks a whole row is refused on every path" {
  let qd = Array::makei(4 * 3 * 2, i => ((i % 5).to_double() - 2.0) * 0.25)
  let kd = Array::makei(2 * 4 * 2, i => ((i % 7).to_double() - 3.0) * 0.2)
  let vd = Array::makei(2 * 4 * 2, i => ((i % 3).to_double() - 1.0) * 0.5)
  let q = @tensor.Tensor::from_data(qd, [1, 4, 3, 2], dtype=@core.F64)
  let k = @tensor.Tensor::from_data(kd, [1, 2, 4, 2], dtype=@core.F64)
  let v = @tensor.Tensor::from_data(vd, [1, 2, 4, 2], dtype=@core.F64)
  // `[1, 2, 3, 4]`：KV 组 0 全保留；KV 组 1 的行 1 全零。查询头 0、1 读组 0，
  // 查询头 2、3 读组 1 → 只有走到组 1 时才报 row 1。偏移若没按组映射，会在
  // 头 1 或头 2 上读错块、报错/不报错正好相反。
  let blocked : Array[Double] = []
  for kv_idx in 0..<2 {
    for r in 0..<3 {
      for _c in 0..<4 {
        blocked.push(if kv_idx == 1 && r == 1 { 0.0 } else { 1.0 })
      }
    }
  }
  let mask = @tensor.Tensor::from_data(blocked, [1, 2, 3, 4], dtype=@core.BOOL)
  assert_eq(
    s313_row_message(q, k, v, mask, false),
    "attention mask leaves query row 1 with no key",
  )
  assert_eq(
    s313_row_message(q, k, v, mask, true),
    "attention mask leaves query row 1 with no key",
  )
  // 对照组：同一张掩码只把 KV 组 1 的行 1 放开，三条路都必须成功。
  let open : Array[Double] = []
  for kv_idx in 0..<2 {
    for r in 0..<3 {
      for c in 0..<4 {
        let zero = if kv_idx == 1 && r == 1 && c > 1 { 0.0 } else { 1.0 }
        open.push(zero)
      }
    }
  }
  let open_mask = @tensor.Tensor::from_data(
    open,
    [1, 2, 3, 4],
    dtype=@core.BOOL,
  )
  let qg = @tensor.Tensor::from_data(
    Array::makei(4 * 3 * 2, i => ((i % 5).to_double() - 2.0) * 0.25),
    [1, 4, 3, 2],
    dtype=@core.F64,
    requires_grad=true,
  )
  let grad_out = scaled_dot_product_attention_4d(qg, k, v, mask=open_mask)
  assert_eq(grad_out.shape, [1, 4, 3, 2])
  let fast_out = @core.no_grad(fn() raise @core.TorchError {
    scaled_dot_product_attention_4d(q, k, v, mask=open_mask)
  })
  s313_same(grad_out, fast_out)
  // decode 形状（T = 1）：KV 组 1 的那一行全零 → 头 2 报 row 0。
  let q1d = Array::makei(4 * 2, i => ((i % 5).to_double() - 2.0) * 0.25)
  let q1 = @tensor.Tensor::from_data(q1d, [1, 4, 1, 2], dtype=@core.F64)
  let zeros : Array[Double] = []
  for kv_idx in 0..<2 {
    for _c in 0..<4 {
      zeros.push(if kv_idx == 1 { 0.0 } else { 1.0 })
    }
  }
  let zero_mask = @tensor.Tensor::from_data(
    zeros,
    [1, 2, 1, 4],
    dtype=@core.BOOL,
  )
  assert_eq(
    s313_row_message(q1, k, v, zero_mask, false),
    "attention mask leaves query row 0 with no key",
  )
  assert_eq(
    s313_row_message(q1, k, v, zero_mask, true),
    "attention mask leaves query row 0 with no key",
  )
}

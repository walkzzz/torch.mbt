///|
/// A resolved two-operand einsum: the label layout of both operands, the
/// strides each label walks, and the axes that get summed away.
priv struct EinsumPlan {
  out_labels : Array[Char]
  out_dims : Array[Int32]
  a_labels : Array[Char]
  a_strides : Array[Int32]
  b_labels : Array[Char]
  b_strides : Array[Int32]
  contract : Array[Char]
  c_dims : Array[Int32]
}

///|
fn einsum_label_pos(labels : Array[Char], label : Char) -> Int32 {
  let mut i = 0
  while i < labels.length() {
    if labels[i] == label {
      return i
    }
    i = i + 1
  }
  -1
}

///|
fn einsum_char_str(ch : Char) -> String {
  let buf = StringBuilder()
  buf.write_char(ch)
  buf.to_string()
}

///|
fn einsum_dim_product(dims : Array[Int32]) -> Int32 {
  let mut n = 1
  for dim in dims {
    n = n * dim
  }
  n
}

///|
fn einsum_decompose(flat : Int32, dims : Array[Int32]) -> Array[Int32] {
  let rank = dims.length()
  let idx = Array::make(rank, 0)
  let mut rest = flat
  let mut i = rank - 1
  while i >= 0 {
    let dim = dims[i]
    if dim > 0 {
      idx[i] = rest % dim
      rest = rest / dim
    } else {
      idx[i] = 0
    }
    i = i - 1
  }
  idx
}

///|
fn einsum_chars(input : String) -> Array[Char] {
  let out = []
  for ch in input {
    out.push(ch)
  }
  out
}

///|
fn einsum_is_label(ch : Char) -> Bool {
  let code = ch.to_int()
  (code >= 65 && code <= 90) || (code >= 97 && code <= 122)
}

///|
/// Splits `"ij,jk->ik"` into its three label lists. Parsing works on the raw
/// characters so the caller never has to allocate substrings per label.
fn einsum_scan(
  spec : String,
) -> (Array[Char], Array[Char], Array[Char]) raise @core.TorchError {
  let chars = einsum_chars(spec)
  let n = chars.length()
  let mut arrow = -1
  let mut i = 0
  while i + 1 < n {
    if chars[i] == '-' && chars[i + 1] == '>' {
      arrow = i
      i = n
    } else {
      i = i + 1
    }
  }
  if arrow < 0 {
    raise @core.InvalidArgument("einsum needs an explicit \"->\", got \{spec}")
  }
  let a_labels = []
  let b_labels = []
  let out_labels = []
  let mut saw_comma = false
  for j in 0..<arrow {
    let ch = chars[j]
    if ch == ',' {
      if saw_comma {
        raise @core.InvalidArgument(
          "einsum accepts exactly two operands, got more",
        )
      }
      saw_comma = true
    } else if saw_comma {
      b_labels.push(ch)
    } else {
      a_labels.push(ch)
    }
  }
  if !saw_comma {
    raise @core.InvalidArgument("einsum accepts exactly two operands, got one")
  }
  for j in (arrow + 2)..<n {
    out_labels.push(chars[j])
  }
  (a_labels, b_labels, out_labels)
}

///|
/// Contracted tensor product (`torch.einsum`) for two operands.
///
/// The specification must be explicit — `"ij,jk->ik"`, `"bij,bjk->bik"`,
/// `"i,j->ij"` — and labels are single ASCII letters. One operand may not
/// repeat a label (no diagonals), the output may not repeat one either, and
/// every output label has to come from an operand; everything else is a
/// summation axis. Sizes are checked label by label, so `"ij,jk->ik"` with
/// mismatched inner dimensions is rejected rather than silently reinterpreted.
///
/// The reference implementation walks every output position and sums over the
/// contracted axes, which keeps it obviously correct; the backward pass runs
/// the same walk and scatters `g * other` into each operand, so gradients fall
/// out of the definition instead of being hand-derived per pattern.
pub fn einsum_impl(
  spec : String,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
  reference~ : Bool = false,
) -> @tensor.Tensor raise @core.TorchError {
  let (a_labels, b_labels, out_labels) = einsum_scan(spec)
  if a_labels.length() != a.rank() || b_labels.length() != b.rank() {
    raise @core.ShapeMismatch(
      "einsum spec \{spec} does not match ranks \{a.rank()} and \{b.rank()}",
    )
  }
  let ac = a.contiguous()
  let bc = b.contiguous()
  // Label hygiene: letters only, no repeats inside an operand or the output.
  for labels in [a_labels, b_labels, out_labels] {
    for i, label in labels {
      if !einsum_is_label(label) {
        raise @core.InvalidArgument(
          "einsum label '\{einsum_char_str(label)}' is not an ASCII letter",
        )
      }
      let mut j = i + 1
      while j < labels.length() {
        if labels[j] == label {
          raise @core.BackendUnsupported(
            "einsum label '\{einsum_char_str(label)}' is repeated; diagonals are not supported",
          )
        }
        j = j + 1
      }
    }
  }
  if a.dtype != b.dtype {
    raise @core.DTypeMismatch("einsum requires equal dtypes")
  }
  // Label sizes, taken from whichever operand carries the label first.
  let sizes = []
  for i, label in a_labels {
    sizes.push((label, ac.shape[i]))
  }
  for i, label in b_labels {
    let size = bc.shape[i]
    let mut seen = false
    for pair in sizes {
      if pair.0 == label {
        seen = true
        if pair.1 != size {
          raise @core.ShapeMismatch(
            "einsum label '\{einsum_char_str(label)}' has sizes \{pair.1} and \{size}",
          )
        }
      }
    }
    if !seen {
      sizes.push((label, size))
    }
  }
  // `-1` is the "no such label" answer, not `0`: a label whose size really is
  // zero is present, and treating the two the same made a zero-sized operand
  // look like a typo in the spec.
  let size_of = fn(label : Char) -> Int32 {
    let mut found = -1
    for pair in sizes {
      if pair.0 == label {
        found = pair.1
      }
    }
    found
  }
  let has_label = fn(label : Char) -> Bool { size_of(label) >= 0 }
  for label in out_labels {
    if !has_label(label) {
      raise @core.InvalidArgument(
        "einsum output label '\{einsum_char_str(label)}' is not in any operand",
      )
    }
  }
  // Contracted axes are shared by both operands and absent from the output.
  let contract = []
  let c_dims = []
  for label in a_labels {
    if einsum_label_pos(b_labels, label) >= 0 &&
      einsum_label_pos(out_labels, label) < 0 {
      contract.push(label)
      c_dims.push(size_of(label))
    }
  }
  let out_dims = []
  for label in out_labels {
    out_dims.push(size_of(label))
  }
  let plan = {
    out_labels,
    out_dims,
    a_labels,
    a_strides: ac.strides,
    b_labels,
    b_strides: bc.strides,
    contract,
    c_dims,
  }
  let total_out = einsum_dim_product(out_dims)
  let out = Array::make(total_out, 0.0)
  if reference {
    einsum_sweep_reference(plan, ac.data, bc.data, out, [], [], [], false)
  } else {
    einsum_sweep(plan, ac.data, bc.data, out, [], [], [], false)
  }
  @tensor.tracked_output(out, out_dims, a.dtype, a.device, [a, b], fn(g) {
    let grad_a = Array::make(ac.numel(), 0.0)
    let grad_b = Array::make(bc.numel(), 0.0)
    if reference {
      einsum_sweep_reference(
        plan,
        ac.data,
        bc.data,
        out,
        grad_a,
        grad_b,
        g,
        true,
      )
    } else {
      einsum_sweep(plan, ac.data, bc.data, out, grad_a, grad_b, g, true)
    }
    @tensor.acc_grad(a, grad_a)
    @tensor.acc_grad(b, grad_b)
  })
}

///|
/// 参考实现：每个输出位置都重新分解坐标、每个收缩项都重新查一次标签。
/// 只被测试当作 oracle 用（`einsum_sweep_wbtest.mbt` 逐位对拍），生产路径走下面的
/// `einsum_sweep`。
fn einsum_sweep_reference(
  plan : EinsumPlan,
  ad : Array[Double],
  bd : Array[Double],
  out : Array[Double],
  grad_a : Array[Double],
  grad_b : Array[Double],
  g : Array[Double],
  want_grad : Bool,
) -> Unit {
  let total_out = einsum_dim_product(plan.out_dims)
  let total_c = einsum_dim_product(plan.c_dims)
  for oi in 0..<total_out {
    let oidx = einsum_decompose(oi, plan.out_dims)
    let mut a_base = 0
    for j, label in plan.a_labels {
      let p = einsum_label_pos(plan.out_labels, label)
      if p >= 0 {
        a_base = a_base + oidx[p] * plan.a_strides[j]
      }
    }
    let mut b_base = 0
    for j, label in plan.b_labels {
      let p = einsum_label_pos(plan.out_labels, label)
      if p >= 0 {
        b_base = b_base + oidx[p] * plan.b_strides[j]
      }
    }
    let mut acc = 0.0
    for ci in 0..<total_c {
      let cidx = einsum_decompose(ci, plan.c_dims)
      let mut a_off = a_base
      for j, label in plan.a_labels {
        let p = einsum_label_pos(plan.contract, label)
        if p >= 0 {
          a_off = a_off + cidx[p] * plan.a_strides[j]
        }
      }
      let mut b_off = b_base
      for j, label in plan.b_labels {
        let p = einsum_label_pos(plan.contract, label)
        if p >= 0 {
          b_off = b_off + cidx[p] * plan.b_strides[j]
        }
      }
      let av = ad[a_off]
      let bv = bd[b_off]
      acc = acc + av * bv
      if want_grad {
        grad_a[a_off] = grad_a[a_off] + g[oi] * bv
        grad_b[b_off] = grad_b[b_off] + g[oi] * av
      }
    }
    out[oi] = acc
  }
}

///|
/// Contracted tensor product (`torch.einsum`) for two operands; 语义与校验见 `einsum_impl`。
pub fn einsum(
  spec : String,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  einsum_impl(spec, a, b)
}

///|
/// 一次输出位置上的收缩：`sum_c a[c] * b[c]`，`want_grad` 时把 `g * 另一侧` 累进两个梯度缓冲。
///
/// 三个分支按收缩轴数走，因为这条内层循环就是全部热点：`c_dims` 只有一个轴时
/// （矩阵乘、`bgrts...`/`bgrtd` 那类注意力收缩都是）用定步长直走，多轴才进位。
fn einsum_contract(
  ad : Array[Double],
  bd : Array[Double],
  a_base : Int32,
  b_base : Int32,
  a_cs : Array[Int32],
  b_cs : Array[Int32],
  c_dims : Array[Int32],
  cidx : Array[Int32],
  grad_a : Array[Double],
  grad_b : Array[Double],
  gval : Double,
  want_grad : Bool,
) -> Double {
  let rank = c_dims.length()
  if rank == 0 {
    let av = ad[a_base]
    let bv = bd[b_base]
    if want_grad {
      grad_a[a_base] = grad_a[a_base] + gval * bv
      grad_b[b_base] = grad_b[b_base] + gval * av
    }
    return av * bv
  }
  if rank == 1 {
    let n = c_dims[0]
    let a_step = a_cs[0]
    let b_step = b_cs[0]
    // 无检查访问：`a_base + (n-1)*a_step` 与 `b_base + (n-1)*b_step` 都落在各自缓冲内，
    // 因为步长与长度来自同一个连续张量的 shape（一侧缺标签时步长为 0，仍合法）。
    let mut acc = 0.0
    let mut k = 0
    while k < n {
      let ao = a_base + k * a_step
      let bo = b_base + k * b_step
      let av = ad.unsafe_get(ao)
      let bv = bd.unsafe_get(bo)
      acc = acc + av * bv
      if want_grad {
        grad_a.unsafe_set(ao, grad_a.unsafe_get(ao) + gval * bv)
        grad_b.unsafe_set(bo, grad_b.unsafe_get(bo) + gval * av)
      }
      k = k + 1
    }
    return acc
  }
  // 多轴：进位遍历。`cidx` 由调用方复用，走满一轮后自己回到全 0，不必每次清空。
  let mut a_off = a_base
  let mut b_off = b_base
  let mut acc = 0.0
  let mut done = false
  while !done {
    let av = ad[a_off]
    let bv = bd[b_off]
    acc = acc + av * bv
    if want_grad {
      grad_a[a_off] = grad_a[a_off] + gval * bv
      grad_b[b_off] = grad_b[b_off] + gval * av
    }
    let mut d = rank - 1
    let mut carried_all = true
    while d >= 0 {
      cidx[d] = cidx[d] + 1
      a_off = a_off + a_cs[d]
      b_off = b_off + b_cs[d]
      if cidx[d] < c_dims[d] {
        carried_all = false
        d = -1
      } else {
        a_off = a_off - a_cs[d] * c_dims[d]
        b_off = b_off - b_cs[d] * c_dims[d]
        cidx[d] = 0
        d = d - 1
      }
    }
    if carried_all {
      done = true
    }
  }
  acc
}

///|
/// 生产路径：不分解坐标、不查标签，只按预计算好的步长进位。
///
/// 参考实现（`einsum_sweep_reference`）对每个输出位置做一次 `einsum_decompose`
/// （分配一个坐标数组），对每个收缩项再做一次、并对每个标签线性查一次位置 —— 于是
/// 「一次 8.4k MAC 的注意力收缩」要跑几十万次字符串扫描和上万次数组分配。移山
/// （moonmind）的 `scores` / `attn@v` 两个桶合计 28.5 ms/token，而算术只有 0.1 MFLOP，
/// 差额全在这里。
///
/// 累加顺序与参考实现完全一致（输出位置升序、收缩项升序），所以结果是逐位相同，
/// 不是「接近」——`einsum_sweep_wbtest.mbt` 在两个实现之间做 `atol=0` 对拍。
fn einsum_sweep(
  plan : EinsumPlan,
  ad : Array[Double],
  bd : Array[Double],
  out : Array[Double],
  grad_a : Array[Double],
  grad_b : Array[Double],
  g : Array[Double],
  want_grad : Bool,
) -> Unit {
  let out_rank = plan.out_dims.length()
  let c_rank = plan.c_dims.length()
  // 输出轴在两个操作数里的步长；标签不在该操作数里就是 0（广播/单向轴）。
  let a_os = Array::make(out_rank, 0)
  let b_os = Array::make(out_rank, 0)
  for j, label in plan.a_labels {
    let p = einsum_label_pos(plan.out_labels, label)
    if p >= 0 {
      a_os[p.to_int()] = plan.a_strides[j]
    }
  }
  for j, label in plan.b_labels {
    let p = einsum_label_pos(plan.out_labels, label)
    if p >= 0 {
      b_os[p.to_int()] = plan.b_strides[j]
    }
  }
  // 收缩轴在两个操作数里的步长（收缩轴按定义两边都有）。
  let a_cs = Array::make(c_rank, 0)
  let b_cs = Array::make(c_rank, 0)
  for j, label in plan.a_labels {
    let p = einsum_label_pos(plan.contract, label)
    if p >= 0 {
      a_cs[p.to_int()] = plan.a_strides[j]
    }
  }
  for j, label in plan.b_labels {
    let p = einsum_label_pos(plan.contract, label)
    if p >= 0 {
      b_cs[p.to_int()] = plan.b_strides[j]
    }
  }
  let oidx = Array::make(out_rank, 0)
  let cidx = Array::make(c_rank, 0)
  let total_out = einsum_dim_product(plan.out_dims)
  let mut a_base = 0
  let mut b_base = 0
  let mut oi = 0
  while oi < total_out {
    let gval = if want_grad { g[oi] } else { 0.0 }
    out[oi] = einsum_contract(
      ad,
      bd,
      a_base,
      b_base,
      a_cs,
      b_cs,
      plan.c_dims,
      cidx,
      grad_a,
      grad_b,
      gval,
      want_grad,
    )
    // 输出进位：升序推进，走满一轮后回到全 0。
    let mut d = out_rank - 1
    while d >= 0 {
      oidx[d] = oidx[d] + 1
      a_base = a_base + a_os[d]
      b_base = b_base + b_os[d]
      if oidx[d] < plan.out_dims[d] {
        d = -1
      } else {
        a_base = a_base - a_os[d] * plan.out_dims[d]
        b_base = b_base - b_os[d] * plan.out_dims[d]
        oidx[d] = 0
        d = d - 1
      }
    }
    oi = oi + 1
  }
}

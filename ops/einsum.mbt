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
pub fn einsum(
  spec : String,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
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
  einsum_sweep(plan, ac.data, bc.data, out, [], [], [], false)
  @tensor.tracked_output(out, out_dims, a.dtype, a.device, [a, b], fn(g) {
    let grad_a = Array::make(ac.numel(), 0.0)
    let grad_b = Array::make(bc.numel(), 0.0)
    einsum_sweep(plan, ac.data, bc.data, out, grad_a, grad_b, g, true)
    @tensor.acc_grad(a, grad_a)
    @tensor.acc_grad(b, grad_b)
  })
}

///|
/// Walks every output position and sums the contracted axes. With `want_grad`
/// the same visit scatters `g * other` into the two gradient buffers, so the
/// backward pass cannot drift away from the forward definition.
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

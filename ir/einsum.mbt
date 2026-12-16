///|
/// `einsum` in the graph IR.
///
/// A contraction is described by a spec string like `"ij,jk->ik"`. That string
/// now travels in the node's `text` field: it is the form a human editing the
/// document would write, and it needs no decoding to read. `Node::spec` returns
/// it, falling back to the numeric encoding below when a document comes from
/// version 1.
///
/// The numeric encoding — three groups, each introduced by its length,
/// `[nA, a…, nB, b…, nOut, out…]` — is kept for two reasons only: reading
/// version-1 documents, and bridging to the `ops` kernels, which take a spec
/// string and are the single place the syntax is parsed. Nothing new should be
/// written in this form.

///|
/// The spec of an `einsum` node, preferring the textual form.
pub fn Node::spec(self : Node) -> String raise @core.TorchError {
  if self.text.length() > 0 {
    self.text
  } else {
    einsum_spec(self.attrs)
  }
}

///|
/// Numeric attributes equivalent to a node's spec, which is what the shape
/// inference entry point takes.
fn einsum_attrs_of(node : Node) -> Array[Double] raise @core.TorchError {
  if node.text.length() > 0 {
    einsum_attrs(node.text)
  } else {
    node.attrs
  }
}

///|
fn einsum_is_label(code : Int32) -> Bool {
  (code >= 65 && code <= 90) || (code >= 97 && code <= 122)
}

///|
/// Encodes `"ij,jk->ik"` for use as node attributes.
pub fn einsum_attrs(spec : String) -> Array[Double] raise @core.TorchError {
  let chars : Array[Char] = []
  for ch in spec {
    chars.push(ch)
  }
  let a : Array[Double] = []
  let b : Array[Double] = []
  let out : Array[Double] = []
  let mut state = 0
  let mut saw_comma = false
  let mut saw_arrow = false
  let mut i = 0
  while i < chars.length() {
    let ch = chars[i]
    if ch == '-' && i + 1 < chars.length() && chars[i + 1] == '>' {
      if saw_arrow {
        raise @core.InvalidArgument("einsum spec \{spec} has two arrows")
      }
      saw_arrow = true
      state = 2
      i = i + 2
    } else if ch == ',' {
      if saw_comma || saw_arrow {
        raise @core.InvalidArgument("einsum spec \{spec} has a misplaced comma")
      }
      saw_comma = true
      state = 1
      i = i + 1
    } else {
      let code = ch.to_int()
      if !einsum_is_label(code) {
        raise @core.InvalidArgument(
          "einsum spec \{spec} holds a non-letter label",
        )
      }
      if state == 0 {
        a.push(code.to_double())
      } else if state == 1 {
        b.push(code.to_double())
      } else {
        out.push(code.to_double())
      }
      i = i + 1
    }
  }
  if !saw_arrow {
    raise @core.InvalidArgument("einsum spec \{spec} has no \"->\"")
  }
  if a.length() == 0 || b.length() == 0 {
    raise @core.InvalidArgument("einsum spec \{spec} needs two operands")
  }
  let attrs : Array[Double] = []
  attrs.push(a.length().to_double())
  for code in a {
    attrs.push(code)
  }
  attrs.push(b.length().to_double())
  for code in b {
    attrs.push(code)
  }
  attrs.push(out.length().to_double())
  for code in out {
    attrs.push(code)
  }
  attrs
}

///|
fn einsum_codes(attrs : Array[Double]) -> Array[Int32] {
  let out : Array[Int32] = []
  for v in attrs {
    out.push(v.to_int())
  }
  out
}

///|
/// Splits the encoded attrs into the three label lists.
fn einsum_groups(
  attrs : Array[Double],
) -> (Array[Int32], Array[Int32], Array[Int32]) raise @core.TorchError {
  let codes = einsum_codes(attrs)
  let mut at = 0
  let groups : Array[Array[Int32]] = []
  for _ in 0..<3 {
    if at >= codes.length() {
      raise @core.InvalidArgument("einsum attrs end before three label groups")
    }
    let n = codes[at]
    if n < 0 || at + 1 + n > codes.length() {
      raise @core.InvalidArgument(
        "einsum attrs declare \{n} labels with \{codes.length() - at - 1} left",
      )
    }
    let group : Array[Int32] = []
    for k in 0..<n {
      let code = codes[at + 1 + k]
      if !einsum_is_label(code) {
        raise @core.InvalidArgument("einsum attrs hold a non-letter label code")
      }
      group.push(code)
    }
    groups.push(group)
    at = at + 1 + n
  }
  if at != codes.length() {
    raise @core.InvalidArgument("einsum attrs carry trailing values")
  }
  (groups[0], groups[1], groups[2])
}

///|
/// Rebuilds the spec string handed to the `ops` kernel. Labels inside one
/// operand are concatenated; the comma separates operands, not labels.
pub fn einsum_spec(attrs : Array[Double]) -> String raise @core.TorchError {
  let (a, b, out) = einsum_groups(attrs)
  let buf = StringBuilder()
  for code in a {
    buf.write_char(code.unsafe_to_char())
  }
  buf.write_string(",")
  for code in b {
    buf.write_char(code.unsafe_to_char())
  }
  buf.write_string("->")
  for code in out {
    buf.write_char(code.unsafe_to_char())
  }
  buf.to_string()
}

///|
/// Output shape implied by the encoded labels and the operand shapes.
pub fn einsum_infer_shape(
  attrs : Array[Double],
  a : Array[Int32],
  b : Array[Int32],
) -> Array[Int32] raise @core.TorchError {
  let (a_labels, b_labels, out_labels) = einsum_groups(attrs)
  if a_labels.length() != a.length() || b_labels.length() != b.length() {
    raise @core.ShapeMismatch(
      "einsum spec does not match operand ranks \{a.length()} and \{b.length()}",
    )
  }
  // Label -> dimension, indexed by the label's character code.
  let dims : Array[Int32] = Array::make(128, -1)
  let mut i = 0
  while i < a_labels.length() {
    let code = a_labels[i]
    if dims[code] >= 0 {
      raise @core.InvalidArgument(
        "einsum operand repeats a label; diagonal form is not supported",
      )
    }
    dims[code] = a[i]
    i = i + 1
  }
  let mut j = 0
  while j < b_labels.length() {
    let code = b_labels[j]
    let seen = dims[code]
    if seen >= 0 && seen != b[j] {
      raise @core.ShapeMismatch(
        "einsum label dimension disagreement: \{seen} vs \{b[j]}",
      )
    }
    // A label shared by both operands is contracted over; a repeated label
    // inside the second operand alone is again a diagonal form.
    if seen >= 0 && label_in(b_labels, code, j) {
      raise @core.InvalidArgument(
        "einsum operand repeats a label; diagonal form is not supported",
      )
    }
    dims[code] = b[j]
    j = j + 1
  }
  let out : Array[Int32] = []
  for k, code in out_labels {
    if dims[code] < 0 {
      raise @core.InvalidArgument(
        "einsum output names a label that neither operand carries",
      )
    }
    for m in 0..<k {
      if out_labels[m] == code {
        raise @core.InvalidArgument("einsum output repeats a label")
      }
    }
    out.push(dims[code])
  }
  out
}

///|
fn label_in(labels : Array[Int32], code : Int32, before : Int32) -> Bool {
  let mut found = false
  let mut i = 0
  while i < before {
    if labels[i] == code {
      found = true
      i = before
    } else {
      i = i + 1
    }
  }
  found
}

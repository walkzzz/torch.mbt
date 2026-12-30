///|
/// S29: the operator spelling table, and the fact that it is one table.
///
/// A graph document names its operators as strings, so `OpKind::to_str` and
/// `OpKind::parse` are the two halves of one contract: whatever a writer emits,
/// a reader must accept, and it must come back as the same operator. Nothing in
/// the type system connects the two functions -- add a variant, forget the
/// `parse` arm, and the writer keeps producing documents the reader rejects,
/// which only shows up on a file that went through disk.
///
/// Four of the spellings are not the variant name in snake case, and those are
/// the ones a second table would get wrong: `reduce_mean` for `DimMean`,
/// `reduce_sum_dim` for `DimSum`, `scaled_dot_product_attention` for `Sdpa`, and
/// `topk_indices` for `TopKIndex`.

///|
/// Every variant, in declaration order, so a variant added later has to be added
/// here too -- the count assertion below catches a table that grew silently.
fn sprint29_all_ops() -> Array[OpKind] {
  [
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    MatMul,
    Relu,
    Sigmoid,
    Tanh,
    Softmax,
    Sum,
    Max,
    Min,
    ArgMax,
    DimMean,
    DimSum,
    Reshape,
    Transpose,
    Conv2d,
    MaxPool2d,
    LayerNorm,
    BatchNorm,
    Linear,
    CrossEntropy,
    Embedding,
    Clamp,
    Permute,
    Narrow,
    Stack,
    AvgPool2d,
    Silu,
    Pad,
    Concat,
    TopK,
    Select,
    Sdpa,
    TopKIndex,
    Einsum,
    Gather,
    TakeRows,
    Exp,
    Log,
    Abs,
    Sqrt,
    MaskedFill,
    Repeat,
    Gelu,
    LeakyRelu,
    LogSoftmax,
    Tril,
    IndexAdd,
    IndexSelect,
    Sort,
    Argsort,
    EqualMask,
    Less,
    Greater,
    LessEqual,
    GreaterEqual,
    Cumsum,
    OneHot,
  ]
}

///|
test "every operator the writer can name, the reader gives back" {
  let ops = sprint29_all_ops()
  assert_eq(ops.length(), 61)
  for op in ops {
    let spelling = op.to_str()
    let back = OpKind::parse(spelling)
    // Comparing the spelled form rather than the variant: OpKind has no Debug,
    // and the round trip is exactly what a document does.
    assert_eq(back.to_str(), spelling)
  }
}

///|
test "the four spellings that are not the variant name in snake case" {
  assert_eq(DimMean.to_str(), "reduce_mean")
  assert_eq(DimSum.to_str(), "reduce_sum_dim")
  assert_eq(Sdpa.to_str(), "scaled_dot_product_attention")
  assert_eq(TopKIndex.to_str(), "topk_indices")
  // The rest of the non-obvious ones, for the same reason.
  assert_eq(TakeRows.to_str(), "take_rows")
  assert_eq(Sum.to_str(), "reduce_sum")
  assert_eq(ArgMax.to_str(), "argmax")
}

///|
test "no two operators share a spelling" {
  let ops = sprint29_all_ops()
  for i, a in ops {
    for j, b in ops {
      if i != j {
        // A duplicate spelling would make the document ambiguous: the reader
        // would have to pick one meaning for two operators.
        assert_true(a.to_str() != b.to_str())
      }
    }
  }
}

///|
test "a spelling is lowercase letters, digits and underscores" {
  for op in sprint29_all_ops() {
    let spelling = op.to_str()
    assert_true(spelling.length() > 0)
    for ch in spelling.to_array() {
      let ok = (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_'
      assert_true(ok)
    }
    // No leading or trailing underscore: the reader splits `->` and `,` around
    // labels, and a spelling that starts with `_` reads like a padding token.
    assert_true(spelling.get_char(0).unwrap() != '_')
    assert_true(spelling.get_char(spelling.length() - 1).unwrap() != '_')
  }
}

///|
test "an unknown operator name is refused with the name in the message" {
  let err = try {
    ignore(OpKind::parse("warp"))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(err, "InvalidArgument: unknown op warp")
  // Empty and near-miss spellings take the same sentence, and the reader reports
  // them as an argument problem rather than a malformed document: the document
  // parsed, its content did not.
  let empty = try {
    ignore(OpKind::parse(""))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(empty, "InvalidArgument: unknown op ")
  let near = try {
    ignore(OpKind::parse("Reduce_Sum"))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(near, "InvalidArgument: unknown op Reduce_Sum")
}

///|
test "the reader uses that table, so an unknown op fails at load time" {
  let text = "{\"format\":\"mtorch-graph/2\",\"inputs\":[[2,3]]," +
    "\"nodes\":[{\"op\":\"warp\",\"attrs\":[],\"shape\":[2,3],\"inputs\":[]}]," +
    "\"outputs\":[0]}"
  let err = try {
    ignore(graph_from_json_string(text))
    ""
  } catch {
    e => e.to_str()
  }
  assert_eq(err, "InvalidArgument: unknown op warp")
  // The same document with a real spelling loads, which is what makes the
  // failure above a statement about the operator and not about the document.
  let good = "{\"format\":\"mtorch-graph/2\",\"inputs\":[[2,3]]," +
    "\"nodes\":[{\"op\":\"relu\",\"inputs\":[0],\"shape\":[2,3],\"attrs\":[]}]," +
    "\"outputs\":[1]}"
  let graph = graph_from_json_string(good)
  assert_eq(graph.size(), 1)
}

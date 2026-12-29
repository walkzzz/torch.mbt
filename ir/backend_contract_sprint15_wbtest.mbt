///|
/// S15: the two backends as contracts rather than cases.
///
/// `wasm_subset_wbtest.mbt` already holds claim/reason consistency for every
/// operator. What is left is the arithmetic of the claim: how many operators
/// each backend takes, whether an exclusion names the missing machinery, whether
/// the cost model separates metadata from arithmetic, and whether the lowered
/// program is a complete description of the graph. Those are the numbers a
/// reader of `docs/limits.md` is trusting.

///|
test "the wasm subset is 49 of 58 and the nine exclusions are named" {
  let wasm = WasmBackend::new()
  let mut claimed = 0
  let excluded : Array[String] = []
  for op in every_op() {
    if (wasm : &Backend).supports_op(op) {
      claimed = claimed + 1
    } else {
      excluded.push(op.to_str())
    }
  }
  assert_eq(every_op().length(), 58)
  assert_eq(claimed, 49)
  assert_eq(excluded.length(), 9)
  assert_eq(excluded, [
    "argmax", "conv2d", "max_pool2d", "batch_norm", "cross_entropy", "avg_pool2d",
    "einsum", "sort", "argsort",
  ])
}

///|
test "each exclusion names the machinery a real port would need" {
  let wasm = WasmBackend::new()
  let reasons : Array[String] = []
  for op in every_op() {
    let reason = wasm.unsupported_reason(op)
    if reason != "" {
      // A one-word refusal ("unsupported") would pass a non-empty check but tell
      // the reader nothing, so the floor is a real sentence.
      assert_true(reason.length() > 20)
      reasons.push(reason)
    }
  }
  assert_eq(reasons.length(), 9)
  // Nine exclusions carry six distinct reasons: the three windowed operators
  // share one sentence on purpose, because one missing kernel covers all three,
  // and the two sort operators share one for the same reason one axis pass is
  // missing for both.
  let mut distinct = 0
  for i, a in reasons {
    let mut seen = false
    for j, b in reasons {
      if j < i && a == b {
        seen = true
      }
    }
    if !seen {
      distinct = distinct + 1
    }
  }
  assert_eq(distinct, 6)
  assert_eq(wasm.unsupported_reason(Conv2d), wasm.unsupported_reason(MaxPool2d))
  assert_eq(
    wasm.unsupported_reason(MaxPool2d),
    wasm.unsupported_reason(AvgPool2d),
  )
  let argmax = wasm.unsupported_reason(ArgMax)
  assert_true(argmax.contains("SIMD"))
  assert_true(wasm.unsupported_reason(Conv2d).contains("kernel"))
  assert_true(wasm.unsupported_reason(BatchNorm).contains("batch axis"))
  assert_true(wasm.unsupported_reason(Einsum).contains("contraction"))
}

///|
test "the cost model separates metadata, elementwise work and heavy work" {
  let cpu : &Backend = CpuRefBackend::new()
  let wasm : &Backend = WasmBackend::new()
  let shape : Array[Int32] = [8, 8]
  // Metadata-only operators cost nothing on either backend.
  for op in [Reshape, Transpose, Permute] {
    assert_eq(cpu.estimate_cost(op, shape), 0.0)
    assert_eq(wasm.estimate_cost(op, shape), 0.0)
  }
  // 64 elements: cpu 64 * 1.0, wasm 64 * 0.5 for elementwise.
  assert_eq(cpu.estimate_cost(Relu, shape), 64.0)
  assert_eq(wasm.estimate_cost(Relu, shape), 32.0)
  // matmul is heavy: 64 * 4.0 on cpu, 64 * 6.0 on wasm -- the one place where
  // wasm is the more expensive target.
  assert_eq(cpu.estimate_cost(MatMul, shape), 256.0)
  assert_eq(wasm.estimate_cost(MatMul, shape), 384.0)
  assert_true(
    wasm.estimate_cost(MatMul, shape) > cpu.estimate_cost(MatMul, shape),
  )
  // A rank-0 shape still costs at least one element, never zero.
  assert_eq(cpu.estimate_cost(Add, []), 1.0)
}

///|
test "the reference backend claims every operator" {
  let cpu : &Backend = CpuRefBackend::new()
  for op in every_op() {
    assert_true(cpu.supports_op(op))
  }
  assert_eq(cpu.name(), "cpu-ref")
}

///|
test "the lowered program names the backend and lists every node in order" {
  let g = split_graph()
  let cpu : &Backend = CpuRefBackend::new()
  let lines = cpu.lower(g)
  assert_true(lines.has_prefix("# lowered for cpu-ref: 2 nodes\n"))
  let relu_at = lines.find("relu -> [2]").unwrap()
  let add_at = lines.find("add -> [2]").unwrap()
  assert_true(relu_at < add_at)
  // The same graph through the other backend differs only in the header, which
  // is what makes the two programs comparable line by line.
  let wasm : &Backend = WasmBackend::new()
  let other = wasm.lower(g)
  assert_true(other.has_prefix("# lowered for wasm: 2 nodes\n"))
  assert_true(other.contains("relu -> [2]") && other.contains("add -> [2]"))
  assert_true(!other.contains("cpu-ref"))
}

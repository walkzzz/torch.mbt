///|
/// A named numerical check, so a failure points at the op that drifted rather
/// than at "self_check returned something that was not ok".
pub struct OpCheck {
  name : String
  report : GradCheckReport
  /// Non-empty when the op raised instead of producing a report. A table that
  /// aborted on the first shape error would hide the other rows, and the rows
  /// after a broken one are exactly what a caller needs to see when a refactor
  /// went wrong.
  note : String
}

///|
pub fn OpCheck::name(self : OpCheck) -> String {
  self.name
}

///|
pub fn OpCheck::report(self : OpCheck) -> GradCheckReport {
  self.report
}

///|
pub fn OpCheck::note(self : OpCheck) -> String {
  self.note
}

///|
pub fn OpCheck::ok(self : OpCheck) -> Bool {
  self.note == "" && self.report.ok
}

///|
fn empty_report() -> GradCheckReport {
  { checked: 0, max_abs_error: 0.0, max_rel_error: 0.0, ok: false, }
}

///|
fn probe(
  shape : Array[Int32],
  seed : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  @tensor.randn(shape, seed~)
}

///|
/// One table row, with a raised error turned into a failed row rather than a
/// failed table.
fn row(
  name : String,
  f : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError,
  x : @tensor.Tensor,
  atol~ : Double = 1.0e-2,
  rtol~ : Double = 1.0e-2,
) -> OpCheck {
  let mut note = ""
  let report = check(f, x, atol~, rtol~) catch {
    e => {
      note = e.to_str()
      empty_report()
    }
  }
  { name, report, note, }
}

///|
/// A row for a tensor-valued op, with the weighted contraction expressed as a
/// cotangent rather than as a hand-written wrapper.
///
/// Same numbers as `row` over `sum(mul(f, w))`, but the cotangent's shape is
/// checked against the op's real output shape first, so a probe left over from an
/// earlier layout fails loudly instead of broadcasting.
fn row_vjp(
  name : String,
  f : (@tensor.Tensor) -> @tensor.Tensor raise @core.TorchError,
  x : @tensor.Tensor,
  cotangent : @tensor.Tensor,
  atol~ : Double = 1.0e-2,
  rtol~ : Double = 1.0e-2,
) -> OpCheck {
  let mut note = ""
  let report = check_vjp(f, x, cotangent, atol~, rtol~) catch {
    e => {
      note = e.to_str()
      empty_report()
    }
  }
  { name, report, note, }
}

///|
/// Numerical checks over the operators `self_check` does not reach.
///
/// `self_check` covers the five activation/loss ops with the smallest surface.
/// The rest of the catalogue — matrix products, convolution, the two
/// normalisations, attention, gathering, the transcendental unary ops — had its
/// derivatives compared either against a closed form or against a second
/// implementation, and both of those share the writer's assumptions. Here each
/// one is compared against central differences of the forward pass instead.
///
/// The probes are weighted sums rather than plain `sum`: `sum(softmax(x))` is a
/// constant, so its gradient is zero and the check would pass on any backward
/// that returns zeros. Multiplying by a fixed non-uniform tensor first makes the
/// output depend on every input element in a way the difference can see.
pub fn ops_check() -> Array[OpCheck] raise @core.TorchError {
  let rows : Array[OpCheck] = []
  let x5 = @tensor.Tensor::from_data(
    [-1.3, -0.4, 0.3, 0.7, 1.9],
    [5],
    requires_grad=true,
  )
  let positive = @tensor.Tensor::from_data(
    [0.3, 1.1, 2.4],
    [3],
    requires_grad=true,
  )
  let mat = @tensor.randn([2, 3], seed=610, requires_grad=true)
  let w32 = probe([3, 2], 611)
  let lin_w = probe([3, 2], 612)
  let lin_b = probe([2], 613)
  rows.push(row("matmul", x => @ops.sum(@ops.matmul(x, w32)), mat))
  rows.push(
    row("linear", x => @ops.sum(@ops.linear(x, lin_w, Some(lin_b))), mat),
  )
  // Kernel smaller than the input with padding, so the backward has to place
  // overlapping contributions rather than add one term per output.
  let conv_w = probe([1, 1, 2, 2], 614)
  rows.push(
    row(
      "conv2d",
      x => @ops.sum(@ops.conv2d(x, conv_w, None, stride=1, padding=1)),
      @tensor.randn([1, 1, 3, 3], seed=615, requires_grad=true),
      atol=5.0e-2,
      rtol=5.0e-2,
    ),
  )
  let act_probe = probe([2, 2], 616)
  rows.push(
    row_vjp(
      "relu",
      x => @ops.relu(x),
      @tensor.randn([2, 2], seed=617, requires_grad=true),
      act_probe,
    ),
  )
  rows.push(
    row_vjp(
      "leaky_relu",
      x => @ops.leaky_relu(x),
      @tensor.randn([2, 2], seed=618, requires_grad=true),
      act_probe,
    ),
  )
  rows.push(
    row_vjp(
      "gelu",
      x => @ops.gelu(x),
      @tensor.randn([2, 2], seed=619, requires_grad=true),
      act_probe,
    ),
  )
  let soft_probe = probe([2, 3], 620)
  rows.push(
    row_vjp(
      "softmax",
      x => @ops.softmax(x),
      @tensor.randn([2, 3], seed=621, requires_grad=true),
      soft_probe,
    ),
  )
  rows.push(
    row_vjp(
      "log_softmax",
      x => @ops.log_softmax(x),
      @tensor.randn([2, 3], seed=622, requires_grad=true),
      soft_probe,
    ),
  )
  let norm_probe = probe([2, 3], 623)
  rows.push(
    row_vjp(
      "layer_norm",
      x => @ops.layer_norm(x, probe([3], 624), probe([3], 625)),
      @tensor.randn([2, 3], seed=626, requires_grad=true),
      norm_probe,
    ),
  )
  let bn_probe = probe([2, 3, 2, 2], 627)
  rows.push(
    row_vjp(
      "batch_norm",
      x => @ops.batch_norm(x, probe([3], 628), probe([3], 629)),
      @tensor.randn([2, 3, 2, 2], seed=630, requires_grad=true),
      bn_probe,
      atol=5.0e-2,
      rtol=5.0e-2,
    ),
  )
  // `sum(mean_dim(x))` would be a constant multiple of `sum(x)`, so the square
  // makes the output depend on the individual means as well as their total.
  rows.push(
    row(
      "mean_dim",
      x => {
        let y = @ops.mean_dim(x, 1)
        @ops.sum(@ops.mul(y, y))
      },
      @tensor.randn([2, 3, 4], seed=632, requires_grad=true),
    ),
  )
  rows.push(
    row(
      "exp",
      x => @ops.sum(@ops.exp(x)),
      @tensor.randn([4], seed=633, requires_grad=true),
    ),
  )
  rows.push(row("log", x => @ops.sum(@ops.log(x)), positive))
  rows.push(row("sqrt", x => @ops.sum(@ops.sqrt(x)), positive))
  rows.push(row("pow_scalar", x => @ops.sum(@ops.pow_scalar(x, 3.0)), x5))
  rows.push(
    row(
      "div",
      x => @ops.sum(@ops.div(x, probe([4], 634))),
      @tensor.randn([4], seed=635, requires_grad=true),
    ),
  )
  let ce_target = @tensor.Tensor::from_data(
    [0.0, 2.0, 1.0],
    [3],
    dtype=@core.DType::I32,
  )
  rows.push(
    row(
      "cross_entropy",
      x => @ops.cross_entropy(x, ce_target),
      @tensor.randn([3, 3], seed=636, requires_grad=true),
    ),
  )
  let bce_target = @tensor.Tensor::from_data([1.0, 0.0, 1.0], [3])
  rows.push(
    row(
      "bce_with_logits",
      x => @ops.bce_with_logits_loss(x, bce_target),
      @tensor.randn([3], seed=637, requires_grad=true),
    ),
  )
  let attn_k = probe([1, 2, 2], 638)
  let attn_v = probe([1, 2, 2], 639)
  rows.push(
    row(
      "scaled_dot_product_attention",
      x => @ops.sum(@ops.scaled_dot_product_attention(x, attn_k, attn_v)),
      @tensor.randn([1, 2, 2], seed=640, requires_grad=true),
      atol=5.0e-2,
      rtol=5.0e-2,
    ),
  )
  let gather_index = @tensor.Tensor::from_data(
    [0.0, 2.0, 0.0],
    [3],
    dtype=@core.DType::I32,
  )
  rows.push(
    row(
      "embedding_gather",
      x => @ops.sum(@ops.embedding_gather(x, gather_index)),
      @tensor.randn([4, 2], seed=641, requires_grad=true),
    ),
  )
  rows
}

///|
/// `ops_check` that raises on the first failing row, returning how many rows it
/// compared.
///
/// Callers that want the per-op detail should use `ops_check`; this exists for
/// the common case of "make my build fail if a derivative is wrong".
pub fn assert_ops_check() -> Int32 raise @core.TorchError {
  let rows = ops_check()
  for row in rows {
    if !row.ok() {
      let detail = if row.note() == "" {
        "max_abs=\{row.report().max_abs_error}, max_rel=\{row.report().max_rel_error}"
      } else {
        row.note()
      }
      raise @core.InvalidArgument(
        "gradcheck failed for \{row.name()}: \{detail}",
      )
    }
  }
  rows.length()
}

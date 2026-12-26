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
  // The rows below reach the operators that place their gradient somewhere other
  // than "one term per input element": windows that overlap, indices that repeat,
  // crops that drop incoming gradient, and moves that reorder it. All of those are
  // cases where a hand-written backward can be plausible and still wrong, which is
  // exactly what a central difference settles.
  rows.push(
    row(
      "max_pool2d",
      x => @ops.sum(@ops.max_pool2d(x, 2)),
      @tensor.randn([1, 2, 4, 4], seed=700, requires_grad=true),
      atol=5.0e-2,
      rtol=5.0e-2,
    ),
  )
  // Stride below the window size: neighbouring outputs share input elements, so the
  // backward has to accumulate instead of overwrite.
  rows.push(
    row(
      "max_pool2d_stride1",
      x => @ops.sum(@ops.max_pool2d(x, 2, stride=1)),
      @tensor.randn([1, 1, 3, 3], seed=701, requires_grad=true),
      atol=5.0e-2,
      rtol=5.0e-2,
    ),
  )
  rows.push(
    row(
      "avg_pool2d_stride1",
      x => @ops.sum(@ops.avg_pool2d(x, 2, stride=1)),
      @tensor.randn([1, 2, 3, 3], seed=702, requires_grad=true),
      atol=5.0e-2,
      rtol=5.0e-2,
    ),
  )
  // Padded positions have no input under them, so their gradient must be dropped
  // rather than folded back into the border.
  rows.push(
    row(
      "pad",
      x => @ops.sum(@ops.pad(x, [1, 1, 2, 0])),
      @tensor.randn([2, 3], seed=703, requires_grad=true),
    ),
  )
  // A table lookup can address one row three times; the gradient of the row is the
  // sum of the three uses.
  let duplicate_column = @tensor.Tensor::from_data(
    [0.0, 2.0, 0.0, 1.0],
    [2, 2],
    dtype=@core.DType::I32,
  )
  rows.push(
    row(
      "gather_duplicate",
      x => @ops.sum(@ops.gather(x, 1, duplicate_column)),
      @tensor.randn([2, 3], seed=704, requires_grad=true),
    ),
  )
  rows.push(
    row(
      "take_rows_duplicate",
      x => @ops.sum(@ops.take_rows(x, [0, 2, 0])),
      @tensor.randn([3, 2], seed=705, requires_grad=true),
    ),
  )
  rows.push(
    row(
      "narrow",
      x => @ops.sum(@ops.narrow(x, 1, 1, 2)),
      @tensor.randn([2, 4], seed=706, requires_grad=true),
    ),
  )
  // `sum(permute(x))` is `sum(x)` for any permutation, so the square of the result
  // is what makes the check see a wrong axis mapping.
  rows.push(
    row(
      "permute",
      x => {
        let y = @ops.permute(x, [2, 0, 1])
        @ops.sum(@ops.mul(y, y))
      },
      @tensor.randn([2, 3, 4], seed=707, requires_grad=true),
    ),
  )
  rows.push(
    row(
      "stack",
      x => @ops.sum(@ops.stack([x, x, x], dim=1)),
      @tensor.randn([2, 3], seed=708, requires_grad=true),
    ),
  )
  rows.push(
    row(
      "concat",
      x => @ops.sum(@ops.concat(x, x, dim=0)),
      @tensor.randn([2, 3], seed=709, requires_grad=true),
    ),
  )
  let batch_w = @tensor.randn([2, 3, 2], seed=710)
  rows.push(
    row(
      "bmm",
      x => @ops.sum(@ops.bmm(x, batch_w)),
      @tensor.randn([2, 2, 3], seed=711, requires_grad=true),
    ),
  )
  // Checking the source rather than the destination: `d/dt` of `scatter_add` is the
  // upstream gradient unchanged, which any implementation returns, while each source
  // element has to receive the gradient at the position it was written to -- and two
  // of these entries write to the same column.
  rows.push(
    row(
      "scatter_add_src",
      x => {
        @ops.sum(@ops.scatter_add(@tensor.zeros([3, 2]), [0, 1, 1, 1, 0, 0], x))
      },
      @tensor.randn([3, 2], seed=712, requires_grad=true),
    ),
  )
  // `select` and `masked_fill` compare their mask against the data, so all
  // operands have to share a dtype: the mask is the F32 0/1 pair `equal_mask`
  // produces, not a BOOL tensor (that pairing is refused, and
  // `docs/limits.md` records it).
  let select_mask = @tensor.Tensor::from_data([0.0, 1.0, 0.0], [3])
  rows.push(
    row(
      "select",
      x => @ops.sum(@ops.select(select_mask, x, @ops.mul_scalar(x, -1.0))),
      @tensor.randn([3], seed=713, requires_grad=true),
    ),
  )
  rows.push(
    row(
      "masked_fill",
      x => @ops.sum(@ops.masked_fill(x, select_mask, value=2.0)),
      @tensor.randn([3], seed=714, requires_grad=true),
    ),
  )
  rows.push(
    row(
      "mse_loss",
      x => @ops.mse_loss(x, @tensor.zeros([3])),
      @tensor.randn([3], seed=715, requires_grad=true),
    ),
  )
  let nll_target = @tensor.Tensor::from_data(
    [0.0, 2.0],
    [2],
    dtype=@core.DType::I32,
  )
  rows.push(
    row(
      "nll_loss",
      x => @ops.nll_loss(x, nll_target),
      @tensor.randn([2, 3], seed=716, requires_grad=true),
    ),
  )
  rows.push(
    row(
      "sum_dim_keepdim",
      x => {
        let y = @ops.sum_dim(x, 1, keepdim=true)
        @ops.sum(@ops.mul(y, y))
      },
      @tensor.randn([2, 3, 4], seed=717, requires_grad=true),
    ),
  )
  let div_probe = @tensor.randn([3], seed=718)
  rows.push(
    row(
      "div_broadcast",
      x => @ops.sum(@ops.div(x, div_probe)),
      @tensor.randn([2, 3], seed=719, requires_grad=true),
    ),
  )
  let mul_probe = @tensor.randn([3], seed=720)
  rows.push(
    row(
      "mul_broadcast_reduce",
      x => @ops.sum(@ops.sum_dim(@ops.mul(x, mul_probe), 0)),
      @tensor.randn([2, 3], seed=721, requires_grad=true),
    ),
  )
  // `matmul` is rank-2 only, so the transpose has to be inside a rank-2 product:
  // the gradient arrives transposed and has to be put back where it came from.
  let transposed_w = @tensor.randn([3, 2], seed=722)
  rows.push(
    row(
      "transpose_matmul",
      x => {
        let z = @ops.matmul(@ops.permute(x, [1, 0]), transposed_w)
        @ops.sum(@ops.mul(z, z))
      },
      @tensor.randn([3, 4], seed=723, requires_grad=true),
      atol=5.0e-2,
      rtol=5.0e-2,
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

///|
/// Turn a table of checks into a pass/fail, naming the first row that failed.
///
/// Takes the table rather than calling `ops_check()` itself so the failure path can
/// be tested — S191 found both arms of the `detail` branch uncovered, which meant
/// the code that explains a failure had never once run. It also lets a caller
/// assert a subset (`rows.filter(...)`) without waiting for every op in the table.
pub fn assert_op_checks(rows : Array[OpCheck]) -> Int32 raise @core.TorchError {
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

///|
pub fn assert_ops_check() -> Int32 raise @core.TorchError {
  assert_op_checks(ops_check())
}

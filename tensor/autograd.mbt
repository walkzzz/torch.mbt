///|
/// Build an output tensor that is linked into the autograd graph iff at least
/// one parent requires gradients and grad mode is enabled.
pub fn tracked_output(
  data : Array[Double],
  shape : Array[Int32],
  dtype : @core.DType,
  device : @core.Device,
  parents : Array[Tensor],
  grad_fn : (Array[Double]) -> Unit,
) -> Tensor raise @core.TorchError {
  let mut needs_grad = false
  for p in parents {
    if p.requires_grad {
      needs_grad = true
    }
  }
  needs_grad = needs_grad && @core.is_grad_enabled()
  // Kernels hand over a freshly built buffer, so round it in place instead of
  // paying for a second full-size copy only to restore dtype precision.
  //
  // 0.1.478: `F64.cast_value` is the identity (`core/dtype.mbt`), so an F64 buffer is
  // already at its dtype's precision and the pass below was a pure in-place re-read of
  // the whole output. `cmd/ltbench` on `[2048, 768]` (12 MiB, arms alternating in one
  // process) prices that pass at 2.5 ms against a 6.4 ms blocked transpose kernel (39%),
  // and the kernel-only arm reproduces `Tensor::transpose(0, 1)` to within 1–5% once the
  // pass is gone (it ran 1.43–1.52x the kernel while the pass was still there). F64
  // therefore skips the pass; every other dtype still runs it — pinned by
  // `tensor/tracked_output_cast_sprint325_wbtest.mbt`.
  match dtype {
    @core.F64 => ()
    _ => {
      let n = data.length()
      for i in 0..<n {
        data[i] = dtype.cast_value(data[i])
      }
    }
  }
  let out = Tensor::from_buffer(
    data,
    shape,
    dtype~,
    device~,
    requires_grad=needs_grad,
  )
  if needs_grad {
    out.parents = parents
    // Snapshot each parent's write counter at graph-build time. A later write
    // that goes through `set_at` / an optimizer step / `mark_modified` moves the
    // parent's counter, and `backward` refuses to differentiate a graph whose
    // inputs no longer hold the values the forward pass read.
    out.parent_versions = parents.map(fn(p) { p.version })
    out.grad_fn = Some(grad_fn)
  }
  out
}

///|
/// Accumulate `g` into `t.grad`.
///
/// A tensor that does not require a gradient is skipped even when it sits under
/// a tracked op as a parent: an untracked operand is a constant as far as the
/// tape is concerned, and writing into it would let an optimizer move a frozen
/// parameter. That is the whole point of freezing a layer, so the guard belongs
/// here rather than in every backward closure.
pub fn acc_grad(t : Tensor, g : Array[Double]) -> Unit {
  if !t.requires_grad {
    return
  }
  match t.grad {
    Some(existing) =>
      if existing.length() == g.length() {
        let mut i = 0
        while i < g.length() {
          existing[i] = existing[i] + g[i]
          i = i + 1
        }
      }
    None => t.grad = Some(g.copy())
  }
}

///|
/// Replaces the accumulated gradient buffer.
///
/// The field is mutable inside the package only, so code outside it goes through
/// this setter: a test that wants a specific gradient, or a caller replaying a
/// recorded gradient, should not have to fabricate a graph to get one.
pub fn Tensor::set_grad(self : Tensor, g : Array[Double]) -> Unit {
  self.grad = Some(g.copy())
}

///|
pub fn Tensor::zero_grad(self : Tensor) -> Unit {
  self.grad = None
}

///|
/// Fill the accumulated gradient with zeros, and keep it present.
///
/// `zero_grad` drops the buffer (`grad = None`), which every optimiser reads as
/// "this parameter did not take part in the batch" and skips whole. Zeroing the
/// elements instead keeps the parameter in the step while contributing nothing to
/// it, which is the difference between "no gradient" and "a gradient of zero" --
/// momentum still decays, weight decay still pulls, and the Adam moments still
/// update. A parameter that never got a gradient stays `None`.
pub fn Tensor::zero_grad_values(self : Tensor) -> Unit {
  match self.grad {
    Some(g) =>
      for i in 0..<g.length() {
        g[i] = 0.0
      }
    None => ()
  }
}

///|
/// Drop all accumulated gradients of the given parameters.
pub fn zero_grads(params : Array[Tensor]) -> Unit {
  for p in params {
    p.grad = None
  }
}

///|
pub fn Tensor::is_leaf(self : Tensor) -> Bool {
  self.grad_fn is None
}

///|
/// Materialise the accumulated gradient as a tensor.
pub fn Tensor::grad_tensor(self : Tensor) -> Tensor? {
  match self.grad {
    Some(g) =>
      Some(
        Tensor::from_data(
          g.copy(),
          self.shape,
          dtype=self.dtype,
          device=self.device,
        ) catch {
          _ => return None
        },
      )
    None => None
  }
}

///|
fn collect_order(
  node : Tensor,
  visited : Array[Int32],
  order : Array[Tensor],
) -> Unit {
  let mut seen = false
  for id in visited {
    if id == node.id {
      seen = true
    }
  }
  if seen {
    return
  }
  visited.push(node.id)
  for p in node.parents {
    collect_order(p, visited, order)
  }
  order.push(node)
}

///|
/// Number of in-place writes this tensor has seen through the library's own
/// write paths (`set_at`, optimizer steps, `mark_modified`).
///
/// Every graph node snapshots the counters of its parents when the node is
/// created; `backward` compares them again before differentiating. A raw
/// `t.data[i] = v` cannot be seen by this counter -- `data` is a mutable array
/// and MoonBit has no write barrier on it -- so code that writes the buffer
/// directly must call `mark_modified` afterwards.
pub fn Tensor::version_count(self : Tensor) -> Int32 {
  self.version
}

///|
/// Announce that the buffer was written through `data[i] = v` rather than
/// `set_at`, so graphs built before the write are refused instead of
/// differentiated against stale values.
pub fn Tensor::mark_modified(self : Tensor) -> Unit {
  self.version = self.version + 1
}

///|
/// Refuse to differentiate a graph whose inputs moved under it: compare every
/// node's recorded parent versions against the counters as they stand now.
///
/// Without this check a caller that rewrote a weight mid-graph got a gradient
/// for the value the forward pass read out of a buffer that no longer holds it,
/// with no error and no hint -- the optimizer then applies that gradient to the
/// new numbers. PyTorch raises "one of the variables needed for gradient
/// computation has been modified by an inplace operation"; this raises the same
/// class of error, scoped to writes the library can actually observe.
fn check_versions(order : Array[Tensor]) -> Unit raise @core.TorchError {
  for node in order {
    match node.grad_fn {
      Some(_) => {
        let mut i = 0
        while i < node.parents.length() && i < node.parent_versions.length() {
          let p = node.parents[i]
          if p.version != node.parent_versions[i] {
            raise @core.InvalidArgument(
              "one of the tensors needed for gradient computation was modified in place after the graph was built (tensor #\{p.id}, shape \{@core.shape_to_str(p.shape)}, version \{node.parent_versions[i]} -> \{p.version}); rebuild the graph after the write, or detach the destination",
            )
          }
          i = i + 1
        }
      }
      None => ()
    }
  }
}

///|
/// Reverse-mode automatic differentiation. The receiver is treated as the
/// scalar loss; its gradient is seeded with ones.
/// Seeds for the reverse pass: either the implicit `ones` of a scalar loss, or an
/// explicit `seed` whose shape must equal this tensor's.
///
/// A non-scalar output with no seed is refused instead of silently seeded with
/// ones. Before this guard `mul(x, x).backward()` answered `2x` -- the VJP of
/// `sum(output)` -- without saying so, which is the worst failure shape available:
/// training runs, the loss falls, and every gradient is the gradient of a
/// different function. `torch.autograd` raises here for the same reason.
fn backward_seed(
  self : Tensor,
  seed : Tensor?,
) -> Array[Double] raise @core.TorchError {
  match seed {
    None => {
      if self.numel() != 1 {
        raise @core.InvalidArgument(
          "backward() needs a scalar output or an explicit seed: got shape \{@core.shape_to_str(self.shape)}, which would be seeded with ones",
        )
      }
      [1.0]
    }
    Some(s) => {
      if s.numel() != self.numel() || s.rank() != self.rank() {
        raise @core.ShapeMismatch(
          "backward seed of shape \{@core.shape_to_str(s.shape)} does not fit output of shape \{@core.shape_to_str(self.shape)}",
        )
      }
      let out = Array::make(s.numel(), 0.0)
      for i in 0..<s.numel() {
        out[i] = self.dtype.cast_value(s.data[i])
      }
      out
    }
  }
}

///|
/// Reverse-mode gradient of a **scalar** output (implicit seed `ones`).
///
/// A non-scalar output is refused rather than seeded with ones; call
/// `backward_with(seed)` when `ones` is what you actually want, so the intent is
/// on the page instead of implicit.
pub fn Tensor::backward(self : Tensor) -> Unit raise @core.TorchError {
  self.backward_impl(None)
}

///|
/// Reverse-mode gradient of `seed . this`, i.e. the VJP of this tensor under an
/// arbitrary upstream gradient. `seed` must have the same shape as this tensor.
///
/// This is the entry that makes non-scalar outputs differentiable at all: before
/// it existed, `mul(x, x).backward()` silently answered the VJP of
/// `sum(mul(x, x))`.
pub fn Tensor::backward_with(
  self : Tensor,
  seed : Tensor,
) -> Unit raise @core.TorchError {
  self.backward_impl(Some(seed))
}

///|
fn Tensor::backward_impl(
  self : Tensor,
  seed : Tensor?,
) -> Unit raise @core.TorchError {
  if !self.requires_grad {
    raise @core.InvalidArgument(
      "backward() called on a tensor that does not require grad",
    )
  }
  let initial = backward_seed(self, seed)
  let order : Array[Tensor] = []
  let visited : Array[Int32] = []
  collect_order(self, visited, order)
  // Refuse stale graphs before touching any buffer, so a refused call leaves the
  // accumulated gradients exactly as it found them.
  check_versions(order)
  // Reset every non-leaf buffer in the walk before seeding, then seed the output.
  //
  // A second `backward` on the same graph used to push each intermediate node's
  // leftover gradient to its parents *again*, because `acc_grad` adds into
  // whatever the node already holds: `y = sum(x*x)` at `x = 2` answered
  // 4 -> 12 -> 24 -> 40 while rebuilding the graph answered 4 -> 8 -> 12 -> 16.
  // `zero_grad` clears leaves only, so clearing between passes did not help.
  //
  // Leaves keep their accumulation -- one `backward` per micro-batch across
  // several graphs is the documented contract, and `optim` reads it. Only the
  // non-leaf tape nodes are cleared here, which also drops the buffers of the
  // previous pass so a reused graph does not hold them forever.
  for node in order {
    match node.grad_fn {
      Some(_) => node.grad = None
      None => ()
    }
  }
  self.grad = Some(initial)
  let mut i = order.length() - 1
  while i >= 0 {
    let node = order[i]
    match node.grad_fn {
      Some(f) =>
        match node.grad {
          Some(g) => f(g)
          None => ()
        }
      None => ()
    }
    i = i - 1
  }
}

///|
/// Number of tensors recorded in the graph reachable from this tensor.
pub fn Tensor::graph_size(self : Tensor) -> Int32 {
  let order : Array[Tensor] = []
  let visited : Array[Int32] = []
  collect_order(self, visited, order)
  order.length()
}

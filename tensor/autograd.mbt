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
  let n = data.length()
  for i in 0..<n {
    data[i] = dtype.cast_value(data[i])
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
/// Reverse-mode automatic differentiation. The receiver is treated as the
/// scalar loss; its gradient is seeded with ones.
pub fn Tensor::backward(self : Tensor) -> Unit raise @core.TorchError {
  if !self.requires_grad {
    raise @core.InvalidArgument(
      "backward() called on a tensor that does not require grad",
    )
  }
  let order : Array[Tensor] = []
  let visited : Array[Int32] = []
  collect_order(self, visited, order)
  self.grad = Some(Array::make(self.numel(), 1.0))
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

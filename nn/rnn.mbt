///|
/// A single GRU step over `[B, in]` input with an optional `[B, hidden]` state
/// (`torch.nn.GRUCell`).
///
/// The input and the state are each projected once into the three gates
/// (`z`, `r`, `n`), then combined with the usual update rule
///
/// ```text
/// z = sigmoid(xz + hz)
/// r = sigmoid(xr + hr)
/// n = tanh(xn + r * hn)
/// h' = (1 - z) * n + z * h
/// ```
///
/// Two `Linear` layers hold the six gate projections, so the parameters are
/// four tensors (`x.weight`, `x.bias`, `h.weight`, `h.bias`). Passing `None`
/// as the previous state starts from zeros.
pub struct GRUCell {
  input_size : Int32
  hidden_size : Int32
  x_proj : Linear
  h_proj : Linear
}

///|
pub fn GRUCell::new(
  input_size : Int32,
  hidden_size : Int32,
  seed~ : Int32 = -1,
) -> GRUCell raise @core.TorchError {
  if input_size < 1 || hidden_size < 1 {
    raise @core.InvalidArgument("GRUCell sizes must be positive")
  }
  // S200: 同 `LSTMCell` —— 固定常数 401 是 S199 那族（211/307）漏掉的第三、第四处。
  let anchor = sub_layer_anchor(seed)
  {
    input_size,
    hidden_size,
    x_proj: Linear::new(
      input_size,
      3 * hidden_size,
      seed=sub_layer_seed(anchor, 0L),
    ),
    h_proj: Linear::new(
      hidden_size,
      3 * hidden_size,
      seed=sub_layer_seed(anchor, 2L),
    ),
  }
}

///|
pub fn GRUCell::apply(
  self : GRUCell,
  x : @tensor.Tensor,
  state~ : @tensor.Tensor? = None,
) -> @tensor.Tensor raise @core.TorchError {
  if x.rank() != 2 || x.shape[1] != self.input_size {
    raise @core.InvalidArgument(
      "GRUCell expects [B, \{self.input_size}], got \{@core.shape_to_str(x.shape)}",
    )
  }
  let batch = x.shape[0]
  let hidden = self.hidden_size
  let prev = match state {
    Some(h) => {
      if h.rank() != 2 || h.shape[0] != batch || h.shape[1] != hidden {
        raise @core.InvalidArgument(
          "GRUCell state must be [\{batch}, \{hidden}], got \{@core.shape_to_str(h.shape)}",
        )
      }
      h
    }
    None => @tensor.zeros([batch, hidden])
  }
  let gx = self.x_proj.apply(x)
  let gh = self.h_proj.apply(prev)
  let z = @ops.sigmoid(
    @ops.add(@ops.narrow(gx, 1, 0, hidden), @ops.narrow(gh, 1, 0, hidden)),
  )
  let r = @ops.sigmoid(
    @ops.add(
      @ops.narrow(gx, 1, hidden, hidden),
      @ops.narrow(gh, 1, hidden, hidden),
    ),
  )
  let n = @ops.tanh(
    @ops.add(
      @ops.narrow(gx, 1, 2 * hidden, hidden),
      @ops.mul(r, @ops.narrow(gh, 1, 2 * hidden, hidden)),
    ),
  )
  // (1 - z) * n + z * h
  let one_minus_z = @ops.add_scalar(@ops.mul_scalar(z, -1.0), 1.0)
  @ops.add(@ops.mul(one_minus_z, n), @ops.mul(z, prev))
}

///|
pub impl Module for GRUCell with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for GRUCell with fn parameters(self) {
  let out : Array[@tensor.Tensor] = []
  for p in (self.x_proj : &Module).parameters() {
    out.push(p)
  }
  for p in (self.h_proj : &Module).parameters() {
    out.push(p)
  }
  out
}

///|
pub impl Module for GRUCell with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for GRUCell with fn name(self) {
  "GRUCell(in=\{self.input_size}, hidden=\{self.hidden_size})"
}

///|
pub impl Module for GRUCell with fn parameter_names(self) {
  let out : Array[String] = []
  for n in prefix_names("x_proj", (self.x_proj : &Module).parameter_names()) {
    out.push(n)
  }
  for n in prefix_names("h_proj", (self.h_proj : &Module).parameter_names()) {
    out.push(n)
  }
  out
}

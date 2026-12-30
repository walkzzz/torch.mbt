///|
/// One LSTM step over `[B, in]` with an optional `(h, c)` state
/// (`torch.nn.LSTMCell`).
///
/// The input and the previous hidden state are each projected once into the
/// four gates, then combined with the standard update rule
///
/// ```text
/// i = sigmoid(xi + hi)     f = sigmoid(xf + hf)
/// g = tanh(xg + hg)        o = sigmoid(xo + ho)
/// c' = f * c + i * g
/// h' = o * tanh(c')
/// ```
///
/// The cell state is a separate tracked tensor, so gradients flow back through
/// both the hidden and the cell path; that is what lets the module learn to
/// keep or drop information over several steps.
pub struct LSTMCell {
  input_size : Int32
  hidden_size : Int32
  x_proj : Linear
  h_proj : Linear
}

///|
pub fn LSTMCell::new(
  input_size : Int32,
  hidden_size : Int32,
  seed~ : Int32 = -1,
) -> LSTMCell raise @core.TorchError {
  if input_size < 1 || hidden_size < 1 {
    raise @core.InvalidArgument("LSTMCell sizes must be positive")
  }
  // S200: 原来是 `if seed < 0 { 407 } else { seed }` —— 与 S199 修的
  // `MultiheadAttention`(211) / `TransformerBlock`(307) 是同一个错误：
  // 固定常数把「默认不复现」改成了「默认固定」，且 `seed = 407` 成了隐藏别名。
  let anchor = sub_layer_anchor(seed)
  {
    input_size,
    hidden_size,
    x_proj: Linear::new(
      input_size,
      4 * hidden_size,
      seed=sub_layer_seed(anchor, 0L),
    ),
    h_proj: Linear::new(
      hidden_size,
      4 * hidden_size,
      seed=sub_layer_seed(anchor, 2L),
    ),
  }
}

///|
fn lstm_gate(
  x_part : @tensor.Tensor,
  h_part : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  @ops.add(x_part, h_part)
}

///|
/// Returns `(h', c')`, both `[B, hidden]`. Omitting the state starts from zeros.
pub fn LSTMCell::apply(
  self : LSTMCell,
  x : @tensor.Tensor,
  state~ : (@tensor.Tensor, @tensor.Tensor)? = None,
) -> (@tensor.Tensor, @tensor.Tensor) raise @core.TorchError {
  if x.rank() != 2 || x.shape[1] != self.input_size {
    raise @core.InvalidArgument(
      "LSTMCell expects [B, \{self.input_size}], got \{@core.shape_to_str(x.shape)}",
    )
  }
  let batch = x.shape[0]
  let hidden = self.hidden_size
  let (prev_h, prev_c) = match state {
    Some(pair) => {
      let (h, c) = pair
      for t in [h, c] {
        if t.rank() != 2 || t.shape[0] != batch || t.shape[1] != hidden {
          raise @core.InvalidArgument(
            "LSTMCell state must be [\{batch}, \{hidden}], got \{@core.shape_to_str(t.shape)}",
          )
        }
      }
      pair
    }
    None => (@tensor.zeros([batch, hidden]), @tensor.zeros([batch, hidden]))
  }
  let gx = self.x_proj.apply(x)
  let gh = self.h_proj.apply(prev_h)
  let i = @ops.sigmoid(
    lstm_gate(@ops.narrow(gx, 1, 0, hidden), @ops.narrow(gh, 1, 0, hidden)),
  )
  let f = @ops.sigmoid(
    lstm_gate(
      @ops.narrow(gx, 1, hidden, hidden),
      @ops.narrow(gh, 1, hidden, hidden),
    ),
  )
  let g = @ops.tanh(
    lstm_gate(
      @ops.narrow(gx, 1, 2 * hidden, hidden),
      @ops.narrow(gh, 1, 2 * hidden, hidden),
    ),
  )
  let o = @ops.sigmoid(
    lstm_gate(
      @ops.narrow(gx, 1, 3 * hidden, hidden),
      @ops.narrow(gh, 1, 3 * hidden, hidden),
    ),
  )
  let next_c = @ops.add(@ops.mul(f, prev_c), @ops.mul(i, g))
  let next_h = @ops.mul(o, @ops.tanh(next_c))
  (next_h, next_c)
}

///|
pub impl Module for LSTMCell with fn forward(self, x) {
  let (h, _) = self.apply(x)
  h
}

///|
pub impl Module for LSTMCell with fn parameters(self) {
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
pub impl Module for LSTMCell with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for LSTMCell with fn name(self) {
  "LSTMCell(in=\{self.input_size}, hidden=\{self.hidden_size})"
}

///|
pub impl Module for LSTMCell with fn parameter_names(self) {
  let out : Array[String] = []
  for n in prefix_names("x_proj", (self.x_proj : &Module).parameter_names()) {
    out.push(n)
  }
  for n in prefix_names("h_proj", (self.h_proj : &Module).parameter_names()) {
    out.push(n)
  }
  out
}

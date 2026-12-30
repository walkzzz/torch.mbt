///|
/// `state_dict` / `load_state_dict` and the binary state codec make three
/// promises that are each worth a separate test: keys are paths (so two layers
/// cannot collide), the lookup is by name (so order does not matter), and a
/// payload that is not a state is refused before any live tensor moves.
///
/// The double below is the negative half: a module that reports duplicate names
/// or a wrong count is a bug the layer has to catch, and only a module that lies
/// on purpose can prove it does.
struct S268Double {
  a : @tensor.Tensor
  b : @tensor.Tensor
  names : Array[String]
}

///|
impl Module for S268Double with fn forward(self, x) {
  ignore(self)
  x
}

///|
impl Module for S268Double with fn parameters(self) {
  [self.a, self.b]
}

///|
impl Module for S268Double with fn parameter_names(self) {
  self.names
}

///|
impl Module for S268Double with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
impl Module for S268Double with fn name(self) {
  ignore(self)
  "S268Double"
}

///|
fn s268_invalid_message(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => m
    _ => "wrong error type"
  }
}

///|
fn s268_shape_message(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.ShapeMismatch(m) => m
    _ => "wrong error type"
  }
}

///|
fn s268_io_message(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.IoError(m) => m
    _ => "wrong error type"
  }
}

///|
fn s268_patch(bytes : Bytes, at : Int32, value : Byte) -> Bytes {
  Bytes::makei(bytes.length(), i => if i == at { value } else { bytes.at(i) })
}

///|
fn s268_stack() -> Sequential raise @core.TorchError {
  Sequential::new([
    Linear::new(3, 2, seed=268),
    ReLU::new(),
    Linear::new(2, 1, seed=269),
  ])
}

///|
test "keys are paths, so two Linear layers cannot collide" {
  let model = s268_stack()
  assert_eq(named_parameters((model : &Module)).map(e => e.0), [
    "0.weight", "0.bias", "2.weight", "2.bias",
  ])
  // A layer with no bias writes one entry, not an empty one under `bias`.
  let single = Linear::new(3, 2, bias=false, seed=268)
  assert_eq(named_parameters((single : &Module)).map(e => e.0), ["weight"])
  // ModuleList keys are the same paths: a container only owns its index.
  let list = ModuleList::new([
    Linear::new(2, 2, seed=1),
    Linear::new(2, 2, seed=2),
  ])
  assert_eq(named_parameters((list : &Module)).map(e => e.0), [
    "0.weight", "0.bias", "1.weight", "1.bias",
  ])
  // Every module that declares names must declare exactly as many as it has
  // tensors: the leaf and container cases above are the two shapes of that rule.
  let attn = MultiheadAttention::new(4, 2, seed=7)
  assert_eq(named_parameters((attn : &Module)).map(e => e.0), [
    "q_proj.weight", "q_proj.bias", "k_proj.weight", "k_proj.bias", "v_proj.weight",
    "v_proj.bias", "out_proj.weight", "out_proj.bias",
  ])
}

///|
test "state_dict is the enumeration under its checkpoint name" {
  let model = s268_stack()
  assert_eq(
    state_dict((model : &Module)).map(e => e.0),
    named_parameters((model : &Module)).map(e => e.0),
  )
}

///|
test "a module that lies about its names is refused, not guessed at" {
  let a = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.F64)
  let b = @tensor.Tensor::from_data([3.0], [1], dtype=@core.F64)
  let dup = S268Double::{ a, b, names: ["w", "w"], }
  assert_eq(
    s268_invalid_message(() => ignore(named_parameters((dup : &Module)))),
    "module 'S268Double' names two parameters 'w' (slots 0 and 1)",
  )
  let short = S268Double::{ a, b, names: ["w"], }
  assert_eq(
    s268_invalid_message(() => ignore(named_parameters((short : &Module)))),
    "module 'S268Double' reports 1 parameter names for 2 parameters",
  )
  let blank = S268Double::{ a, b, names: ["", "b"], }
  assert_eq(
    s268_invalid_message(() => ignore(named_parameters((blank : &Module)))),
    "module 'S268Double' leaves parameter 0 unnamed",
  )
}

///|
test "load_state_dict finds slots by name, not by position" {
  let a = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.F64)
  let b = @tensor.Tensor::from_data([3.0, 4.0, 5.0], [3], dtype=@core.F64)
  let model = S268Double::{ a, b, names: ["w", "b"], }
  let incoming = [
    ("b", @tensor.Tensor::from_data([30.0, 40.0, 50.0], [3], dtype=@core.F64)),
    ("w", @tensor.Tensor::from_data([10.0, 20.0], [2], dtype=@core.F64)),
  ]
  assert_eq(load_state_dict((model : &Module), incoming), 2)
  assert_eq(model.a.data, [10.0, 20.0])
  assert_eq(model.b.data, [30.0, 40.0, 50.0])
}

///|
test "a state dict that does not line up is refused before anything is written" {
  let a = @tensor.Tensor::from_data([1.0, 2.0], [2], dtype=@core.F64)
  let b = @tensor.Tensor::from_data([3.0], [1], dtype=@core.F64)
  let model = S268Double::{ a, b, names: ["w", "b"], }
  let one_short = [
    ("w", @tensor.Tensor::from_data([9.0, 9.0], [2], dtype=@core.F64)),
  ]
  assert_eq(
    s268_shape_message(() => {
      ignore(load_state_dict((model : &Module), one_short))
    }),
    "state dict holds 1 entries, module 'S268Double' has 2 parameters",
  )
  let duplicate = [
    ("w", @tensor.Tensor::from_data([9.0, 9.0], [2], dtype=@core.F64)),
    ("w", @tensor.Tensor::from_data([9.0, 9.0], [2], dtype=@core.F64)),
  ]
  assert_eq(
    s268_invalid_message(() => {
      ignore(load_state_dict((model : &Module), duplicate))
    }),
    "state dict holds two entries named 'w'",
  )
  let misnamed = [
    ("w", @tensor.Tensor::from_data([9.0, 9.0], [2], dtype=@core.F64)),
    ("x", @tensor.Tensor::from_data([9.0], [1], dtype=@core.F64)),
  ]
  assert_eq(
    s268_invalid_message(() => {
      ignore(load_state_dict((model : &Module), misnamed))
    }),
    "state dict has no entry for 'b'",
  )
  let misshaped = [
    ("w", @tensor.Tensor::from_data([9.0, 9.0, 9.0], [3], dtype=@core.F64)),
    ("b", @tensor.Tensor::from_data([9.0], [1], dtype=@core.F64)),
  ]
  assert_eq(
    s268_shape_message(() => {
      ignore(load_state_dict((model : &Module), misshaped))
    }),
    "state dict entry 'w' is [3], parameter is [2]",
  )
  // Nothing landed: every refusal above ran before the write loop.
  assert_eq(model.a.data, [1.0, 2.0])
  assert_eq(model.b.data, [3.0])
}

///|
test "load_state_dict casts into the parameter's dtype" {
  let model = Linear::new(1, 2, bias=false, seed=11)
  // 1e-46 is a normal f64 and below the smallest f32 subnormal, so it flushes to
  // zero: if the load wrote the payload's Double straight in, the value would
  // survive and the dtype would not.
  let tiny = @tensor.Tensor::from_data([1.0e-46, 0.5], [2, 1], dtype=@core.F64)
  assert_eq(load_state_dict((model : &Module), [("weight", tiny)]), 1)
  assert_eq(model.weight.data[1], 0.5)
  assert_eq(model.weight.data[0], 0.0)
}

///|
test "a module state round trips through bytes with its keys intact" {
  let model = s268_stack()
  let saved = state_dict((model : &Module))
  let payload = save_state((model : &Module))
  // The payload is the deliverable: it is self-describing, so the count of
  // entries is visible in the envelope rather than implied by the reader.
  assert_true(payload.length() > 12)
  let restored = load_state((model : &Module), payload)
  assert_eq(restored, 4)
  for i, entry in saved {
    assert_eq(named_parameters((model : &Module))[i].1.data, entry.1.data)
  }
}

///|
test "a module state survives parameters being zeroed and reloaded" {
  let model = s268_stack()
  let saved = state_dict((model : &Module))
  let snapshot : Array[Array[Double]] = []
  for _, entry in saved {
    snapshot.push(entry.1.data.copy())
  }
  let payload = save_state((model : &Module))
  for _, entry in saved {
    for j in 0..<entry.1.numel() {
      entry.1.data[j] = 0.0
    }
    entry.1.mark_modified()
  }
  assert_eq(load_state((model : &Module), payload), 4)
  let after = named_parameters((model : &Module))
  for i, entry in after {
    assert_eq(entry.1.data, snapshot[i])
  }
}

///|
test "a payload that is not a module state names the field that disagreed" {
  let model = s268_stack()
  let full = save_state((model : &Module))
  let bad_magic = s268_patch(full, 0, 88)
  assert_eq(
    s268_io_message(() => ignore(load_state((model : &Module), bad_magic))),
    "not a module state: expected magic 'MTORCHST'",
  )
  let newer = s268_patch(full, 8, 2)
  assert_eq(
    s268_io_message(() => ignore(load_state((model : &Module), newer))),
    "module state version 2 is not 1",
  )
  // Magic, version and count, then end of payload: the loop has a count but no
  // entry to read, which is a different refusal from a short header.
  let short_header = full.clamped_view(start=0, end=12).to_owned()
  assert_eq(
    s268_io_message(() => ignore(load_state((model : &Module), short_header))),
    "module state is truncated before the version and entry count",
  )
  let header = full.clamped_view(start=0, end=16).to_owned()
  assert_eq(
    s268_io_message(() => ignore(load_state((model : &Module), header))),
    "module state is truncated before an entry name",
  )
  let padded = Bytes::add(full, Bytes::make(1, 0))
  assert_eq(
    s268_io_message(() => ignore(load_state((model : &Module), padded))),
    "module state has 1 unused bytes after 4 entries",
  )
  // A state from a stack with an extra layer is a count mismatch, not a message
  // about one tensor: the envelope is checked before the payload is parsed.
  let wider = Sequential::new([
    Linear::new(3, 2, seed=268),
    ReLU::new(),
    Linear::new(2, 1, seed=269),
    Linear::new(1, 1, seed=270),
  ])
  assert_eq(
    s268_shape_message(() => ignore(load_state((wider : &Module), full))),
    "state dict holds 4 entries, module 'Sequential' has 6 parameters",
  )
}

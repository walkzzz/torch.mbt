///|
/// `one_hot(indices, num_classes)`: `[..., ]` of integer class ids becomes
/// `[..., num_classes]` of `0.0 / 1.0`.
///
/// The index tensor must be an **integer** dtype (`I32` / `I64`). A float index
/// tensor is refused instead of being truncated, for the reason `gather` and
/// `embedding` already spell out: `to_int` truncates `1.5` to `1` and maps `NaN`
/// to `0`, which lands on a real class on an id that names no class at all.
///
/// The output is `F32` and carries no gradient: the input is an index, so there
/// is nothing to differentiate. A downstream that wants a differentiable
/// selection should use `embedding` with an identity table.
pub fn one_hot(
  t : @tensor.Tensor,
  num_classes~ : Int32,
) -> @tensor.Tensor raise @core.TorchError {
  if t.dtype != @core.I32 && t.dtype != @core.I64 {
    raise @core.DTypeMismatch(
      "one_hot needs an integer index tensor, got \{t.dtype.to_str()}",
    )
  }
  if num_classes < 1 {
    raise @core.InvalidArgument(
      "one_hot needs a positive num_classes, got \{num_classes}",
    )
  }
  let out_shape : Array[Int32] = []
  for d in t.shape {
    out_shape.push(d)
  }
  out_shape.push(num_classes)
  let n = t.numel()
  let data = Array::make(n * num_classes, 0.0)
  for i in 0..<n {
    let raw = t.data[i]
    // No integrality check here, and that is a *removal*, not an omission: with
    // `I32` / `I64` refused for everything else, `raw` is already integral —
    // `DType::cast_value` truncates at construction, so `0.5` written as `I32`
    // arrives as `0.0` and the check could not fire (measured 2026-12-29: it was
    // written first and the probe came back `no error`). A guard that cannot
    // fire is worse than none — it reads as protection. The fractional id is
    // caught one level up, at the float-dtype refusal above.
    //
    // Range is still judged in the `Double` domain, before the cast, for the
    // reason `gather` / `embedding` spell out: `to_int` saturates instead of
    // trapping, so a check written after it would quote a number nobody wrote.
    if raw < 0.0 || raw >= num_classes.to_double() {
      raise @core.IndexOutOfBounds(
        "one_hot index \{raw} outside [0, \{num_classes})",
      )
    }
    data[i * num_classes + raw.to_int()] = 1.0
  }
  @tensor.Tensor::from_owned(data, out_shape, dtype=@core.F32, device=t.device)
}

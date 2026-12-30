///|
/// S71: the checkpoint loader validates the shape of every tensor and then writes
/// raw `Double`s into the live parameters.
///
/// Shape is not the only thing a number has to fit. A parameter whose dtype is
/// `f16` can only hold values an `f16` can represent -- every constructor in this
/// library rounds through `DType::cast_value` for exactly that reason -- but the
/// loader writes the payload's `Double` straight into `data`, so an `f32`
/// checkpoint loaded into an `f16` module leaves the parameter claiming `f16`
/// while holding `0.1`, a value no `f16` can hold.
///
/// Nothing raises, and the damage is only visible later: the checkpoint written
/// back out carries `0.1` under an `f16` tag, and loading *that* rounds it, so
/// save -> load -> save is not a fixed point. This file pins the round trip.
struct F16Holder {
  p : @tensor.Tensor
}

///|
fn F16Holder::new(p : @tensor.Tensor) -> F16Holder {
  { p, }
}

///|
impl Module for F16Holder with fn forward(self, x) {
  ignore(self)
  x
}

///|
impl Module for F16Holder with fn parameters(self) {
  [self.p]
}

///|
impl Module for F16Holder with fn parameter_names(self) {
  ignore(self)
  ["weight"]
}

///|
impl Module for F16Holder with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
impl Module for F16Holder with fn name(self) {
  ignore(self)
  "F16Holder"
}

///|
/// `0.1` in f16: 11 significant bits, so the stored value is `0.0999755859375`.
/// Hard-coded rather than computed, because the point of the test is that this is
/// the number the library produces on every other path.
let f16_tenth : Double = 0.0999755859375

///|
test "a loaded parameter holds values its own dtype can represent" {
  let source = F16Holder::new(@tensor.Tensor::from_data([0.1, 0.2], [2]))
  let payload = save_parameters((source : &Module))
  let target = F16Holder::new(
    @tensor.Tensor::from_data([0.0, 0.0], [2], dtype=@core.F16),
  )
  assert_eq(load_parameters((target : &Module), payload), 1)
  assert_true(target.p.dtype == @core.F16)
  // The parameter is f16, so it must hold what an f16 holds -- not the f32 input.
  assert_eq(target.p.data[0], f16_tenth)
  assert_eq(target.p.data[1], 0.199951171875)
}

///|
test "save, load and save again is a fixed point" {
  let source = F16Holder::new(@tensor.Tensor::from_data([0.1, 0.2], [2]))
  let target = F16Holder::new(
    @tensor.Tensor::from_data([0.0, 0.0], [2], dtype=@core.F16),
  )
  ignore(
    load_parameters((target : &Module), save_parameters((source : &Module))),
  )
  let first = save_parameters((target : &Module))
  // Loading the module's own output must reproduce it byte for byte. If the first
  // load left unrounded values behind, this second load rounds them and the two
  // documents disagree.
  let again = F16Holder::new(
    @tensor.Tensor::from_data([0.0, 0.0], [2], dtype=@core.F16),
  )
  ignore(load_parameters((again : &Module), first))
  assert_eq(save_parameters((again : &Module)), first)
}

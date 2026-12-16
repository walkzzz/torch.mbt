///|
/// Global switch for autograd recording, mirroring `torch.no_grad()`.
let grad_enabled : Ref[Bool] = Ref(true)

///|
pub fn is_grad_enabled() -> Bool {
  grad_enabled.val
}

///|
pub fn set_grad_enabled(flag : Bool) -> Unit {
  grad_enabled.val = flag
}

///|
/// Run `f` with autograd recording disabled, restoring the previous mode even
/// if `f` raises.
pub fn[T, E : Error] no_grad(f : () -> T raise E) -> T raise E {
  let previous = grad_enabled.val
  grad_enabled.val = false
  errdefer set_grad_enabled(previous)
  let result = f()
  grad_enabled.val = previous
  result
}

///|
let id_counter : Ref[Int32] = Ref(0)

///|
pub fn fresh_id() -> Int32 {
  let id = id_counter.val
  id_counter.val = id + 1
  id
}

///|
/// MTorch: a PyTorch-style tensor, automatic differentiation and multi-backend
/// framework written in MoonBit.
///
/// The public API is split across packages:
///
/// - `walkzzz/torch/core`: dtypes, devices, layouts, shapes, errors, grad mode
/// - `walkzzz/torch/tensor`: dense tensor storage, creation, views, autograd
/// - `walkzzz/torch/ops`: the canonical operator set (forward + backward)
/// - `walkzzz/torch/nn`: modules (`Linear`, `Conv2d`, `Sequential`, ...)
/// - `walkzzz/torch/optim`: `SGD`, `Adam`, `AdamW`, gradient clipping
/// - `walkzzz/torch/ir`: vendor-neutral graph IR, `Backend` trait, planner
/// - `walkzzz/torch/examples`: end-to-end demos
pub const VERSION : String = "0.1.269"

///|
pub fn version() -> String {
  VERSION
}

///|
/// Numerical tolerance matrix used by cross-backend consistency tests.
/// Returns `[rtol, atol]` for a dtype name.
pub fn tolerance_for(dtype : String) -> Array[Double] {
  match dtype {
    "f32" => [1.0e-4, 1.0e-5]
    "f16" => [1.0e-2, 1.0e-3]
    "bf16" => [5.0e-2, 5.0e-3]
    "i32" | "i64" | "bool" => [0.0, 0.0]
    _ => [1.0e-4, 1.0e-5]
  }
}

///|
/// Names of the operator families exposed by `walkzzz/torch/ops`.
pub fn operator_groups() -> Array[String] {
  [
    "creation", "elementwise", "matmul", "activation", "reduction", "conv", "norm",
    "loss",
  ]
}

///|
/// How a layer's parameters are filled in at construction.
///
/// The previous constructors hard-coded one rule: `U(-1/√fan_in, 1/√fan_in)`,
/// which is PyTorch's default for `Linear`/`Conv2d` (kaiming uniform with
/// `a = √5`). That default is a good default, but it is also the only choice
/// available, and a deeper stack has to pick something else on purpose: the
/// default keeps the variance of a fan-in-normalized layer roughly constant,
/// which stops being what you want once residual connections or non-ReLU
/// activations enter the picture.
///
/// The variants here are the textbook ones, spelled out so that the bound is not
/// buried in a constructor:
///
/// | variant | std | uniform bound |
/// | --- | --- | --- |
/// | `Default` | `1/√(3·fan_in)` | `1/√fan_in` |
/// | `XavierUniform` | `√(2/(fan_in+fan_out))` | `√(6/(fan_in+fan_out))` |
/// | `XavierNormal` | `√(2/(fan_in+fan_out))` | — |
/// | `KaimingUniform(gain)` | `gain·√(2/fan_in)` | `gain·√(6/fan_in)` |
/// | `KaimingNormal(gain)` | `gain·√(2/fan_in)` | — |
/// | `Normal(mean, std)` | `std` | — |
/// | `Zeros` | 0 | — |
///
/// Uniform bounds are `√3` times the standard deviation because that is what
/// makes a uniform draw carry the intended variance; writing the bound directly
/// and the std separately is how the two drift apart.
pub enum Init {
  Default
  XavierUniform
  XavierNormal
  KaimingUniform(Double)
  KaimingNormal(Double)
  Normal(Double, Double)
  Zeros
}

///|
/// `√2`, the gain that keeps variance stable through a ReLU.
pub let relu_gain : Double = 1.4142135623730951

///|
/// Named constructors, so a caller reads `Init::xavier_uniform()` rather than
/// remembering which variants take a payload.
pub fn Init::xavier_uniform() -> Init {
  XavierUniform
}

///|
pub fn Init::xavier_normal() -> Init {
  XavierNormal
}

///|
pub fn Init::normal(mean~ : Double = 0.0, std~ : Double = 0.02) -> Init {
  Normal(mean, std)
}

///|
pub fn Init::zeros() -> Init {
  Zeros
}

///|
pub fn Init::kaiming_uniform() -> Init {
  KaimingUniform(relu_gain)
}

///|
pub fn Init::kaiming_normal() -> Init {
  KaimingNormal(relu_gain)
}

///|
/// Number of inputs each element of the weight sees, and number of outputs it
/// feeds. For a `[out, in]` matrix that is `(in, out)`; for a
/// `[out, in_channels, kh, kw]` kernel the spatial extent is folded into both.
pub fn Init::fans(shape : Array[Int32]) -> (Int32, Int32) {
  if shape.length() < 2 {
    let n = if shape.length() == 1 { shape[0] } else { 1 }
    return (n, n)
  }
  let receptive = {
    let mut r = 1
    for i in 2..<shape.length() {
      r = r * shape[i]
    }
    r
  }
  (shape[1] * receptive, shape[0] * receptive)
}

///|
fn inv_sqrt(x : Int32) -> Double {
  if x <= 0 {
    1.0
  } else {
    1.0 / x.to_double().sqrt()
  }
}

///|
/// The half-width of a uniform draw under this policy, if the policy is uniform.
pub fn Init::uniform_bound(
  self : Init,
  fan_in~ : Int32,
  fan_out~ : Int32,
) -> Double? {
  match self {
    Default => Some(inv_sqrt(fan_in))
    XavierUniform => Some((6.0 / (fan_in + fan_out).to_double()).sqrt())
    KaimingUniform(gain) => Some(gain * 6.0.sqrt() * inv_sqrt(fan_in))
    _ => None
  }
}

///|
/// The standard deviation of a normal draw under this policy, if it is normal.
pub fn Init::normal_std(
  self : Init,
  fan_in~ : Int32,
  fan_out~ : Int32,
) -> Double? {
  match self {
    XavierNormal => Some((2.0 / (fan_in + fan_out).to_double()).sqrt())
    KaimingNormal(gain) => Some(gain * 1.4142135623730951 * inv_sqrt(fan_in))
    Normal(_, std) => Some(std)
    _ => None
  }
}

///|
pub fn Init::describe(self : Init) -> String {
  match self {
    Default => "default"
    XavierUniform => "xavier_uniform"
    XavierNormal => "xavier_normal"
    KaimingUniform(gain) => "kaiming_uniform(gain=\{gain})"
    KaimingNormal(gain) => "kaiming_normal(gain=\{gain})"
    Normal(mean, std) => "normal(mean=\{mean}, std=\{std})"
    Zeros => "zeros"
  }
}

///|
/// Fills a parameter tensor of `shape` according to the policy. `fan_in` and
/// `fan_out` are passed in rather than derived so a caller that knows the true
/// receptive field (a convolution with `groups`, say) does not have to bend the
/// shape to express it.
pub fn Init::tensor(
  self : Init,
  shape : Array[Int32],
  fan_in~ : Int32,
  fan_out~ : Int32,
  requires_grad~ : Bool = true,
  seed~ : Int32 = -1,
) -> @tensor.Tensor raise @core.TorchError {
  match self {
    Zeros => @tensor.zeros(shape, requires_grad~)
    Normal(mean, std) => {
      let noise = @tensor.randn(shape, requires_grad=true, seed~)
      let t = @ops.add_scalar(@ops.mul_scalar(noise, std), mean)
      t.set_requires_grad(requires_grad)
      t
    }
    _ =>
      match self.uniform_bound(fan_in~, fan_out~) {
        Some(bound) =>
          @tensor.uniform(shape, -bound, bound, requires_grad~, seed~)
        None =>
          match self.normal_std(fan_in~, fan_out~) {
            Some(std) => {
              let noise = @tensor.randn(shape, requires_grad=true, seed~)
              let t = @ops.mul_scalar(noise, std)
              t.set_requires_grad(requires_grad)
              t
            }
            // Unreachable by construction: every variant is uniform,
            // normal or zero.
            None => @tensor.zeros(shape, requires_grad~)
          }
      }
  }
}

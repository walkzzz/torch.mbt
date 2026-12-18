///|
// Bundle-inference benchmark: the same conv model, the same input, measured on
// whichever target the module is built for.
//
// The question this answers is not "how fast is wasm" in the abstract -- that
// number moves with the host -- but "what does serving from a reloaded bundle
// cost relative to the eager model in the same process". The ratio is the part
// that survives a machine change; the absolute milliseconds are reported because
// a deployment still has to fit a budget.

///|
const REPS : Int32 = 20

///|
const ROUNDS : Int32 = 5

///|
fn main {
  println(
    "MTorch bundle inference benchmark (conv net served from its document)",
  )
  println(
    "reps=\{REPS} per round, best of \{ROUNDS} rounds; tensors and the document are built before any timing",
  )
  println("")
  let report = Some(measure_bundle()) catch { _ => None }
  let report = match report {
    Some(r) => r
    None => {
      println("benchmark failed")
      return
    }
  }
  println("eager conv forward: \{format_ms(report.eager_ms)} ms/iter")
  println("plain ops, served weights: \{format_ms(report.plain_ms)} ms/iter")
  println("bundle conv forward: \{format_ms(report.bundle_ms)} ms/iter")
  println("bundle/eager ratio: \{format_ratio(report.bundle_ratio())}")
  println("bundle/plain ratio: \{format_ratio(report.plain_ratio())}")
  println("elements per forward: \{report.elements}")
  println(
    "throughput: eager \{format_rate(report.elements, report.eager_ms)} Melem/s, bundle \{format_rate(report.elements, report.bundle_ms)} Melem/s",
  )
}

///|
pub struct BundleBenchReport {
  eager_ms : Double
  /// The same ops on the served weights, without a module or an autograd tape.
  plain_ms : Double
  bundle_ms : Double
  elements : Int32
}

///|
fn quotient(num : Double, den : Double) -> Double {
  if den <= 0.0 {
    0.0
  } else {
    num / den
  }
}

///|
/// Bundle cost relative to the eager module. Below 1 means serving is cheaper
/// than calling the trained layer in place, which is what happens when the
/// served weights carry no `requires_grad`.
pub fn BundleBenchReport::bundle_ratio(self : BundleBenchReport) -> Double {
  quotient(self.bundle_ms, self.eager_ms)
}

///|
/// Bundle cost relative to the plain op chain on the same weights: this one
/// isolates the interpreter, since both sides skip the tape.
pub fn BundleBenchReport::plain_ratio(self : BundleBenchReport) -> Double {
  quotient(self.bundle_ms, self.plain_ms)
}

///|
/// Milliseconds per iteration.
pub fn format_ms(ms : Double) -> String {
  if ms >= 1.0 {
    ((ms * 100.0).round() / 100.0).to_string()
  } else {
    ((ms * 10000.0).round() / 10000.0).to_string()
  }
}

///|
/// Ratios get two decimals and an `x`: `1.02x` reads as "same cost", `0.50x` as
/// "half".
pub fn format_ratio(ratio : Double) -> String {
  "\{((ratio * 100.0).round() / 100.0)}x"
}

///|
/// Million elements per second, from a per-iteration cost in milliseconds.
/// Zero-cost rounds report `0` rather than infinity.
pub fn format_rate(elements : Int32, ms : Double) -> String {
  if ms <= 0.0 {
    "0"
  } else {
    let rate = elements.to_double() / ms / 1000.0
    ((rate * 100.0).round() / 100.0).to_string()
  }
}

///|
fn time_rounds(body : () -> Unit raise) -> Double raise {
  // Warm-up first: the first call pays for allocation growth and, on wasm, for
  // memory pages that later rounds find already committed.
  body()
  let mut best = 1.0e18
  for _ in 0..<ROUNDS {
    let start = @mbench.monotonic_clock_start()
    for _ in 0..<REPS {
      body()
    }
    let ms = @mbench.monotonic_clock_end(start) / REPS.to_double() / 1000.0
    if ms < best {
      best = ms
    }
  }
  best
}

///|
fn measure_bundle() -> BundleBenchReport raise {
  let conv = @nn.Conv2d::new(1, 2, 3, padding=1, seed=91)
  let fc = @nn.Linear::new(18, 3, seed=92)
  let x = @tensor.randn([1, 1, 6, 6], seed=93)
  let conv_b = match conv.bias_tensor() {
    Some(b) => b
    None => @tensor.zeros([2])
  }
  let fc_b = match fc.bias_tensor() {
    Some(b) => b
    None => @tensor.zeros([3])
  }
  let bundle = @ir.Model::new(
    conv_bundle_graph(),
    input_shapes=[[1, 1, 6, 6], [2, 1, 3, 3], [2], [18, 3], [3]],
    weight_slots=[1, 2, 3, 4],
    weights=[conv.weight(), conv_b, fc.weight().transpose(0, 1), fc_b],
  )
  let served = @ir.model_from_json_string(bundle.to_json_string())
  let eager_ms = time_rounds(() => ignore(eager(conv, fc, x)))
  let served_weights = served.weights()
  let plain_ms = time_rounds(() => {
    ignore(
      plain(
        served_weights[0],
        served_weights[1],
        served_weights[2],
        served_weights[3],
        x,
      ),
    )
  })
  let bundle_ms = time_rounds(() => ignore(served.forward([x])[0]))
  { eager_ms, plain_ms, bundle_ms, elements: 1 * 2 * 6 * 6 + 1 * 3, }
}

///|
/// The op chain a bundle runs, written out by hand with reloaded weights. The only
/// difference from `eager` is that these weights have no gradient history, so no
/// tape is built.
fn plain(
  w : @tensor.Tensor,
  b : @tensor.Tensor,
  fc_w : @tensor.Tensor,
  fc_b : @tensor.Tensor,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise {
  let conv = @ops.conv2d(x, w, Some(b), stride=1, padding=1)
  let pooled = @ops.max_pool2d(@ops.relu(conv), 2)
  @ops.linear(pooled.flatten_from(1), fc_w, Some(fc_b))
}

///|
fn eager(
  conv : @nn.Conv2d,
  fc : @nn.Linear,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  let pooled = @ops.max_pool2d(@ops.relu(conv.apply(x)), 2)
  fc.apply(pooled.flatten_from(1))
}

///|
/// The same three-node shape as `examples.conv_max_graph`, kept here so the
/// benchmark measures the deployment path rather than importing a demo.
fn conv_bundle_graph() -> @ir.Graph raise @core.TorchError {
  let g = @ir.Graph::new(5)
  let conv = g.add_node(@ir.Conv2d, [0, 1, 2], [1, 2, 6, 6], attrs=[1.0, 1.0])
  let act = g.add_node(@ir.Relu, [conv], [1, 2, 6, 6])
  let pool = g.add_node(@ir.MaxPool2d, [act], [1, 2, 3, 3], attrs=[2.0, 0.0])
  let flat = g.add_node(@ir.Reshape, [pool], [1, 18], attrs=[1.0, 18.0])
  let fc = g.add_node(@ir.Linear, [flat, 3, 4], [1, 3])
  ignore(g.set_outputs([fc]))
  g
}

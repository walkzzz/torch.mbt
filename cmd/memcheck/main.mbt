// Memory probe: peak resident set size for the phase-1 training workload
// (requirement 13.3). Native only, because the numbers come from the OS.

///|
const STEPS : Int32 = 30

///|
fn main {
  println(
    "MTorch memory probe: MLP 784-128-10 train step, bs=32, \{STEPS} steps",
  )
  run() catch {
    _ => println("memory probe failed")
  }
}

///|
fn run() -> Unit raise {
  let baseline = @sysinfo.current_rss_bytes()
  let model = @nn.Sequential::new([
    @nn.Linear::new(784, 128, seed=5),
    @nn.ReLU::new(),
    @nn.Linear::new(128, 10, seed=6),
  ])
  let opt = @optim.SGD::new(model.params(), 0.01, momentum=0.9)
  let x = @tensor.randn([32, 784], seed=41)
  let y = @tensor.randn([32, 10], seed=42)
  train_step(model, opt, x, y)
  let after_setup = @sysinfo.current_rss_bytes()
  let mut sampled_max = after_setup
  for _ in 0..<STEPS {
    train_step(model, opt, x, y)
    let now = @sysinfo.current_rss_bytes()
    if now > sampled_max {
      sampled_max = now
    }
  }
  let peak = @sysinfo.peak_rss_bytes()
  println("  baseline (before model)  : \{@sysinfo.format_bytes(baseline)}")
  println("  after one train step     : \{@sysinfo.format_bytes(after_setup)}")
  println(
    "  sampled max over \{STEPS} steps : \{@sysinfo.format_bytes(sampled_max)}",
  )
  println("  OS peak working set      : \{@sysinfo.format_bytes(peak)}")
  println(
    "  peak - baseline          : \{@sysinfo.format_bytes(peak - baseline)}",
  )
}

///|
fn train_step(
  model : @nn.Sequential,
  opt : @optim.SGD,
  x : @tensor.Tensor,
  y : @tensor.Tensor,
) -> Unit raise {
  let pred = model.apply(x)
  let loss = @ops.mse_loss(pred, y)
  opt.zero_grad()
  loss.backward()
  opt.step()
}

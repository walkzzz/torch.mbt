// Memory probe: peak resident set size for the phase-1 workloads
// (requirement 13.3). Native only, because the numbers come from the OS.

///|
const STEPS : Int32 = 30

///|
/// Node count and per-node tensor edge of the IR probe graph.
const IR_NODES : Int32 = 200

///|
const IR_DIM : Int32 = 16

///|
fn main {
  println("MTorch memory probe")
  println(
    "  phase 1: IR compile + planned execution (\{IR_NODES} nodes, tensors \{IR_DIM}x\{IR_DIM})",
  )
  println("  phase 2: MLP 784-128-10 train step, bs=32, \{STEPS} steps")
  println("  phase 3: mlp_graph build + retarget + execute")
  println("")
  run_ir() catch {
    _ => println("  ir memory probe failed")
  }
  println("")
  run() catch {
    _ => println("  training memory probe failed")
  }
  println("")
  run_model_graph() catch {
    _ => println("  model graph memory probe failed")
  }
}

///|
/// Compile-time cost of the IR: building the graph, verifying shapes and
/// planning, then running it. Both phases report deltas from a phase-local
/// baseline; the OS peak is process-wide, so it only grows monotonically and
/// the later phase owns the higher number.
fn run_ir() -> Unit raise {
  let baseline = @sysinfo.current_rss_bytes()
  let g = ir_chain()
  let shapes : Array[Array[Int32]] = [[IR_DIM, IR_DIM], [IR_DIM, IR_DIM]]
  ignore(g.verify(shapes))
  let backends : Array[&@ir.Backend] = [
    @ir.CpuRefBackend::new(),
    @ir.WasmBackend::new(),
  ]
  let plan = @ir.plan(g, backends)
  let after_compile = @sysinfo.current_rss_bytes()
  let x = @tensor.randn([16, 16], seed=51)
  let w = @tensor.randn([16, 16], seed=52)
  let after_inputs = @sysinfo.current_rss_bytes()
  let planned = @ir.execute_with_plan(g, [x, w], plan)
  let after_run = @sysinfo.current_rss_bytes()
  let peak = @sysinfo.peak_rss_bytes()
  println("  [ir] baseline (before graph): \{@sysinfo.format_bytes(baseline)}")
  println(
    "  [ir] after verify + plan    : \{@sysinfo.format_bytes(after_compile)} (+\{@sysinfo.format_bytes(after_compile - baseline)})",
  )
  println(
    "  [ir] after inputs + one run : \{@sysinfo.format_bytes(after_run)} (+\{@sysinfo.format_bytes(after_run - after_inputs)} for the run)",
  )
  println(
    "  [ir] plan: \{plan.segments().length()} segments, \{plan.boundary_copies()} copies; run moved \{planned.copied_elements()} elements",
  )
  println("  [ir] OS peak working set    : \{@sysinfo.format_bytes(peak)}")
}

///|
/// `MatMul` followed by alternating `Relu`/`MatMul` nodes on an
/// `[IR_DIM, IR_DIM]` tensor. Alternating is deliberate: it makes the two
/// shipped backends swap every node, so the plan really carries segments.
fn ir_chain() -> @ir.Graph raise {
  let g = @ir.Graph::new(2)
  let mut cur = g.add_node(@ir.MatMul, [0, 1], [IR_DIM, IR_DIM])
  for i in 0..<(IR_NODES - 1) {
    cur = if i % 2 == 0 {
      g.add_node(@ir.Relu, [cur], [IR_DIM, IR_DIM])
    } else {
      g.add_node(@ir.MatMul, [cur, 1], [IR_DIM, IR_DIM])
    }
  }
  g.set_outputs([cur])
  g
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

///|
/// Cost of the model-shaped graph path: build + verify, retarget to a 4x batch,
/// then one execution. Larger than the 200-node chain's compile step because this
/// graph is a real model (5 inputs, 3 nodes) and the tensors are `[32, 16]`.
fn run_model_graph() -> Unit raise {
  let baseline = @sysinfo.current_rss_bytes()
  let g = @examples.mlp_graph(32, 16, 32, 4)
  let shapes = @examples.mlp_graph_input_shapes(32, 16, 32, 4)
  ignore(g.verify(shapes))
  let after_build = @sysinfo.current_rss_bytes()
  let wide = g.retarget([[128, 16], [16, 32], [32], [32, 4], [4]])
  let after_retarget = @sysinfo.current_rss_bytes()
  let inputs : Array[@tensor.Tensor] = [
    @tensor.randn([32, 16], seed=61),
    @tensor.randn([16, 32], seed=62),
    @tensor.zeros([32]),
    @tensor.randn([32, 4], seed=63),
    @tensor.zeros([4]),
  ]
  let after_inputs = @sysinfo.current_rss_bytes()
  let out = @ir.execute(g, inputs)[0]
  let after_run = @sysinfo.current_rss_bytes()
  let peak = @sysinfo.peak_rss_bytes()
  println("  [model] baseline             : \{@sysinfo.format_bytes(baseline)}")
  println(
    "  [model] build + verify       : \{@sysinfo.format_bytes(after_build)} (+\{@sysinfo.format_bytes(after_build - baseline)})",
  )
  println(
    "  [model] retarget batch 128   : +\{{@sysinfo.format_bytes(after_retarget - after_build)}}",
  )
  println(
    "  [model] inputs + one run     : +\{{@sysinfo.format_bytes(after_run - after_inputs)}} (out \{@core.shape_to_str(out.shape)})",
  )
  println("  [model] OS peak working set  : \{@sysinfo.format_bytes(peak)}")
  ignore(wide)
}

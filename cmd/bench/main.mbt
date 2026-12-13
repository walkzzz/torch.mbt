// Benchmark executable: phase-1 baseline models from the requirements spec.

///|
const REPS : Int32 = 5

///|
fn main {
  println(
    "MTorch benchmark (phase-1 baseline: MLP 784-128-10, CIFAR-sized CNN)",
  )
  println("reps=\{REPS}, timings are wall-clock seconds per iteration\n")
  // Cold start has to be the very first inference this process ever runs, so
  // this section is deliberately placed before every other workload.
  println("startup (first workload in the process)")
  report_cold_warm()
  println("\nthroughput (mean of \{REPS} iterations)")
  run("elementwise add [256, 1024]", () => bench_add())
  run("matmul 128x784 @ 784x128", () => bench_matmul())
  run("Linear 32x784 -> 128 (fwd)", () => bench_linear())
  run("MLP 784-128-10 train step (bs=32)", () => bench_mlp_train())
  run("conv2d 3x32x32 -> 8x32x32 k3", () => bench_conv())
  run("max_pool2d 8x32x32 k2", () => bench_pool())
  run("IR plan+execute 6 nodes (bs=32)", () => bench_ir())
  println(
    "\nlatency distribution (\{SAMPLE_COUNT} samples, no warm-up inside the loop)",
  )
  latency_section() catch {
    _ => println("latency section failed")
  }
  println("\ngraph compilation")
  report_plan_time()
}

///|
/// Latency distributions for the end-to-end paths in requirement 13.3.
fn latency_section() -> Unit raise {
  let model = mlp_inference_model()
  let x = @tensor.randn([32, 784], seed=21)
  run_latency("MLP inference bs=32", () => ignore(model.apply(x)))
  let train_model = mlp_inference_model()
  let opt = @optim.SGD::new(train_model.params(), 0.01, momentum=0.9)
  let tx = @tensor.randn([32, 784], seed=24)
  let ty = @tensor.randn([32, 10], seed=25)
  run_latency("MLP train step bs=32", () => {
    let pred = train_model.apply(tx)
    let loss = @ops.mse_loss(pred, ty)
    opt.zero_grad()
    loss.backward()
    opt.step()
  })
  let g = inference_graph()
  let a = @tensor.randn([32, 784], seed=22)
  let b = @tensor.randn([784, 10], seed=23)
  run_latency("IR execute 6 nodes (bs=32)", () => ignore(@ir.execute(g, [a, b])))
}

///|
fn mlp_inference_model() -> @nn.Sequential raise {
  @nn.Sequential::new([
    @nn.Linear::new(784, 128, seed=5),
    @nn.ReLU::new(),
    @nn.Linear::new(128, 10, seed=6),
  ])
}

///|
fn inference_graph() -> @ir.Graph raise {
  let g = @ir.Graph::new(2)
  let mm = g.add_node(@ir.MatMul, [0, 1], [32, 10])
  let relu = g.add_node(@ir.Relu, [mm], [32, 10])
  g.set_outputs([relu])
  g
}

///|
fn run_latency(name : String, body : () -> Unit raise) -> Unit {
  let result = try {
    body()
    Some(collect_samples(body))
  } catch {
    _ => None
  }
  match result {
    Some(samples) => {
      let s = summarize(samples)
      println(
        "\{name}: p50=\{format_latency(s.p50)}, p95=\{format_latency(s.p95)}, p99=\{format_latency(s.p99)}, mean=\{format_latency(s.mean)}, min=\{format_latency(s.min)}, max=\{format_latency(s.max)} ms",
      )
    }
    None => println("\{name}: failed")
  }
}

///|
fn report_cold_warm() -> Unit {
  let result = try {
    let model = mlp_inference_model()
    let x = @tensor.randn([32, 784], seed=31)
    let cold_start = @mbench.monotonic_clock_start()
    ignore(model.apply(x))
    let cold = @mbench.monotonic_clock_end(cold_start) / 1000.0
    let warm_start = @mbench.monotonic_clock_start()
    for _ in 0..<20 {
      ignore(model.apply(x))
    }
    let warm = @mbench.monotonic_clock_end(warm_start) / 1000.0 / 20.0
    Some((cold, warm))
  } catch {
    _ => None
  }
  match result {
    Some((cold, warm)) => {
      let ratio = if warm > 0.0 { cold / warm } else { 0.0 }
      println(
        "MLP first inference (cold): \{format_latency(cold)} ms, steady state: \{format_latency(warm)} ms, ratio: \{((ratio * 100.0).round() / 100.0)}x",
      )
    }
    None => println("cold/warm measurement failed")
  }
}

///|
fn report_plan_time() -> Unit {
  let result = try {
    let g = inference_graph()
    let backends : Array[&@ir.Backend] = [
      @ir.CpuRefBackend::new(),
      @ir.WasmBackend::new(),
    ]
    ignore(@ir.plan(g, backends))
    let start = @mbench.monotonic_clock_start()
    for _ in 0..<100 {
      ignore(@ir.plan(g, backends))
    }
    Some(@mbench.monotonic_clock_end(start) / 1000.0 / 100.0)
  } catch {
    _ => None
  }
  match result {
    Some(ms) =>
      println("graph compile (plan, 6 nodes): \{format_latency(ms)} ms")
    None => println("graph compile measurement failed")
  }
}

///|
fn run(name : String, body : () -> Unit raise) -> Unit {
  let result = try {
    body()
    measure(body)
  } catch {
    _ => None
  }
  match result {
    Some(seconds) => println("\{name}: \{format_ms(seconds)} ms/iter")
    None => println("\{name}: failed")
  }
}

///|
fn measure(body : () -> Unit raise) -> Double? raise {
  body()
  let start = @mbench.monotonic_clock_start()
  for _ in 0..<REPS {
    body()
  }
  // `monotonic_clock_end` reports microseconds, normalize to seconds.
  Some(@mbench.monotonic_clock_end(start) / REPS.to_double() / 1000000.0)
}

///|
fn format_ms(seconds : Double) -> String {
  let ms = seconds * 1000.0
  if ms >= 1.0 {
    ((ms * 100.0).round() / 100.0).to_string()
  } else {
    ((ms * 10000.0).round() / 10000.0).to_string()
  }
}

///|
fn bench_add() -> Unit raise {
  let a = @tensor.ones([256, 1024])
  let b = @tensor.ones([256, 1024])
  ignore(@ops.add(a, b))
}

///|
fn bench_matmul() -> Unit raise {
  let a = @tensor.randn([128, 784], seed=1)
  let b = @tensor.randn([784, 128], seed=2)
  ignore(@ops.matmul(a, b))
}

///|
fn bench_linear() -> Unit raise {
  let layer = @nn.Linear::new(784, 128, seed=3)
  let x = @tensor.randn([32, 784], seed=4)
  ignore(layer.apply(x))
}

///|
fn bench_mlp_train() -> Unit raise {
  let model = @nn.Sequential::new([
    @nn.Linear::new(784, 128, seed=5),
    @nn.ReLU::new(),
    @nn.Linear::new(128, 10, seed=6),
  ])
  let opt = @optim.SGD::new(model.params(), 0.01, momentum=0.9)
  let x = @tensor.randn([32, 784], seed=7)
  let y = @tensor.randn([32, 10], seed=8)
  let pred = model.apply(x)
  let loss = @ops.mse_loss(pred, y)
  opt.zero_grad()
  loss.backward()
  opt.step()
}

///|
fn bench_conv() -> Unit raise {
  let conv = @nn.Conv2d::new(3, 8, 3, padding=1, seed=9)
  let image = @tensor.randn([1, 3, 32, 32], seed=10)
  ignore(conv.apply(image))
}

///|
fn bench_pool() -> Unit raise {
  let x = @tensor.randn([1, 8, 32, 32], seed=11)
  ignore(@ops.max_pool2d(x, 2))
}

///|
fn bench_ir() -> Unit raise {
  let g = @ir.Graph::new(2)
  let mm = g.add_node(@ir.MatMul, [0, 1], [32, 10])
  let relu = g.add_node(@ir.Relu, [mm], [32, 10])
  g.set_outputs([relu])
  let a = @tensor.randn([32, 784], seed=12)
  let b = @tensor.randn([784, 10], seed=13)
  ignore(@ir.execute(g, [a, b]))
}

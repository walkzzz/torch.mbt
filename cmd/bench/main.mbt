// Benchmark executable: phase-1 baseline models from the requirements spec.

///|
/// Timed rounds per row. Each row reports the *fastest* round, so this is how
/// many chances the machine gets to show its undisturbed cost.
const MEASURE_ROUNDS : Int32 = 5

///|
/// Shortest round that still measures the kernel instead of the scheduler: a
/// `graph compilation` row costs 1-25 us, and 20 ms of work puts both the timer's
/// resolution and the machine's other work two decades below the reported number.
const MEASURE_TARGET_US : Double = 20000.0

///|
/// Floor on iterations per round, so a row that already costs milliseconds is
/// still timed a few times rather than once.
const MEASURE_MIN_ITERS : Int32 = 5

///|
/// Ceiling on iterations per round, so a row that is far cheaper than expected
/// cannot turn into a multi-second stall.
const MEASURE_MAX_ITERS : Int32 = 50000

///|
fn main {
  println(
    "MTorch benchmark (phase-1 baseline: MLP 784-128-10, CIFAR-sized CNN)",
  )
  println(
    "reps=\{MEASURE_ROUNDS} rounds per row, each sized to at least \{MEASURE_TARGET_US.to_int()} us and reported as the fastest round; tensor creation and RNG happen in setup, outside the timed region",
  )
  println(
    "note: numbers are only comparable within one build target; `moon run --release` uses the module default (wasm), pass `--target native` for the native CPU figure",
  )
  println("")
  // Cold start has to be the very first inference this process ever runs, so
  // this section is deliberately placed before every other workload.
  println("startup (first workload in the process)")
  report_cold_warm()
  println("\nthroughput (fastest of \{MEASURE_ROUNDS} rounds per row)")
  bench_all() catch {
    _ => println("throughput section failed")
  }
  println("\nscaling (big/small ratio is the commitment; absolute ms is not)")
  scaling_section() catch {
    _ => println("scaling section failed")
  }
  println(
    "\nlatency distribution (\{SAMPLE_COUNT} samples, no warm-up inside the loop)",
  )
  latency_section() catch {
    _ => println("latency section failed")
  }
  println("\ngraph compilation")
  report_compile_time()
  println("\nmodel graph vs eager")
  report_model_graph()
}

///|
/// All throughput workloads share one property: every tensor a workload needs
/// is built once here, so the timed body contains only the operation under
/// test. `randn` is benchmarked separately because it is setup cost.
fn bench_all() -> Unit raise {
  let a = @tensor.ones([256, 1024])
  let b = @tensor.ones([256, 1024])
  run("elementwise add [256, 1024]", () => ignore(@ops.add(a, b)))
  let ma = @tensor.randn([128, 784], seed=1)
  let mb = @tensor.randn([784, 128], seed=2)
  run("matmul 128x784 @ 784x128", () => ignore(@ops.matmul(ma, mb)))
  let layer = @nn.Linear::new(784, 128, seed=3)
  let lx = @tensor.randn([32, 784], seed=4)
  run("Linear 32x784 -> 128 (fwd)", () => ignore(layer.apply(lx)))
  let model = mlp_inference_model()
  let opt = @optim.SGD::new(model.params(), 0.01, momentum=0.9)
  let tx = @tensor.randn([32, 784], seed=7)
  let ty = @tensor.randn([32, 10], seed=8)
  run("MLP 784-128-10 train step (bs=32)", () => {
    let pred = model.apply(tx)
    let loss = @ops.mse_loss(pred, ty)
    opt.zero_grad()
    loss.backward()
    opt.step()
  })
  // Accumulation is not free: the same logical batch costs one forward per slice.
  // Measuring both sides says how much that overhead is on this target, which is the
  // number a caller weighing "bigger effective batch" against "step time" needs.
  let acc_model = mlp_inference_model()
  let acc_opt = @optim.SGD::new(acc_model.params(), 0.01, momentum=0.9)
  let acc_x = @tensor.randn([64, 784], seed=17)
  // Class labels, not a second float tensor: the epoch driver scores cross-entropy
  // against argmax targets.
  let labels : Array[Double] = []
  for i in 0..<64 {
    labels.push((i % 10).to_double())
  }
  let acc_y = @tensor.Tensor::from_data(labels, [64], dtype=@core.I32)
  run("MLP 784-128-10 epoch, batch 64", () => {
    ignore(
      @train.train_epoch(
        acc_model,
        acc_opt,
        acc_x,
        acc_y,
        batch_size=64,
        seed=1,
      ),
    )
  })
  run("MLP 784-128-10 epoch, batch 64 in 4 slices", () => {
    ignore(
      @train.train_epoch_accum(
        acc_model,
        acc_opt,
        acc_x,
        acc_y,
        batch_size=64,
        micro_batch=16,
        seed=1,
      ),
    )
  })
  let conv = @nn.Conv2d::new(3, 8, 3, padding=1, seed=9)
  let image = @tensor.randn([1, 3, 32, 32], seed=10)
  run("conv2d 3x32x32 -> 8x32x32 k3", () => ignore(conv.apply(image)))
  let pooled = @tensor.randn([1, 8, 32, 32], seed=11)
  run("max_pool2d 8x32x32 k2", () => ignore(@ops.max_pool2d(pooled, 2)))
  // `batch_norm` alone vs the module in training mode isolates the running-stat
  // sweep: the difference is two storage-order passes over the batch.
  let bn = @nn.BatchNorm2d::new(8)
  let bn_x = @tensor.randn([4, 8, 16, 16], seed=16)
  run("BatchNorm2d running stats 4x8x16x16", () => bn.update_running(bn_x))
  run("BatchNorm2d train (norm + running stats)", () => ignore(bn.apply(bn_x)))
  let logits = @tensor.randn([256, 1024], seed=14)
  run("softmax [256, 1024] dim=1", () => ignore(@ops.softmax(logits, dim=1)))
  run("log_softmax [256, 1024] dim=1", () => {
    ignore(@ops.log_softmax(logits, dim=1))
  })
  run("randn [256, 1024] (setup cost)", () => {
    ignore(@tensor.randn([256, 1024], seed=14))
  })
  // Transcendental kernels on their own: `exp` and `ln` are what softmax and
  // cross-entropy are made of, so their per-element cost is reported apart
  // from the reductions that host them.
  let positive = @ops.abs(@tensor.randn([256, 1024], seed=15))
  run("exp [256, 1024]", () => ignore(@ops.exp(logits)))
  run("log [256, 1024]", () => ignore(@ops.log(positive)))
  // `tanh` and `pow` sit on the same dispatch: native keeps `libm`, wasm/js use
  // the `numerics` kernels; `pow` also folds constant exponents (2, 3, 0.5).
  run("tanh [256, 1024]", () => ignore(@ops.tanh(logits)))
  run("pow^2 [256, 1024]", () => ignore(@ops.pow_scalar(logits, 2.0)))
  run("pow^1.5 [256, 1024]", () => ignore(@ops.pow_scalar(positive, 1.5)))
  let g = inference_graph()
  let ia = @tensor.randn([32, 784], seed=12)
  let ib = @tensor.randn([784, 10], seed=13)
  run("IR execute 6 nodes (bs=32)", () => ignore(@ir.execute(g, [ia, ib])))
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
/// Two-node inference graph used by the throughput and latency rows.
fn inference_graph() -> @ir.Graph raise {
  let g = @ir.Graph::new(2)
  let mm = g.add_node(@ir.MatMul, [0, 1], [32, 10])
  let relu = g.add_node(@ir.Relu, [mm], [32, 10])
  g.set_outputs([relu])
  g
}

///|
/// One `MatMul` followed by 19 alternating `Relu`/`MatMul` nodes on a
/// `[4, 4]` working tensor: long enough that per-node planning cost and
/// per-boundary copy cost both show up.
fn chain_graph() -> @ir.Graph raise {
  let g = @ir.Graph::new(2)
  let mut cur = g.add_node(@ir.MatMul, [0, 1], [4, 4])
  for i in 0..<19 {
    cur = if i % 2 == 0 {
      g.add_node(@ir.Relu, [cur], [4, 4])
    } else {
      g.add_node(@ir.MatMul, [cur, 1], [4, 4])
    }
  }
  g.set_outputs([cur])
  g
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
/// Per-iteration cost of `body`, reported as the fastest of `MEASURE_ROUNDS`
/// rounds.
///
/// The row lengths this has to survive are 1 us (`mlp graph: verify`) to 20 ms
/// (`randn`, setup cost). A fixed iteration count cannot serve both: five calls
/// of a 1 us row time 5 us in total, where one preemption or one timer tick is a
/// 2x error, while five calls of a 20 ms row already cost 100 ms. So the round is
/// sized by a calibration call to last at least `MEASURE_TARGET_US`, and the
/// reported number is the minimum across rounds -- the standard estimator for
/// "how fast can this run", with upward noise removed rather than averaged in.
fn measure(body : () -> Unit raise) -> Double? raise {
  // Warm-up plus calibration, both outside the reported region.
  body()
  let probe_start = @mbench.monotonic_clock_start()
  body()
  let probe_us = @mbench.monotonic_clock_end(probe_start)
  let iters = plan_iterations(
    probe_us,
    MEASURE_TARGET_US,
    MEASURE_MIN_ITERS,
    MEASURE_MAX_ITERS,
  )
  let mut best_us = -1.0
  for _ in 0..<MEASURE_ROUNDS {
    let start = @mbench.monotonic_clock_start()
    for _ in 0..<iters {
      body()
    }
    let per_call = @mbench.monotonic_clock_end(start) / iters.to_double()
    if best_us < 0.0 || per_call < best_us {
      best_us = per_call
    }
  }
  // `monotonic_clock_end` reports microseconds, normalize to seconds.
  Some(best_us / 1000000.0)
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
fn report_compile_time() -> Unit {
  let ok = try {
    let g = chain_graph()
    let shapes : Array[Array[Int32]] = [[4, 4], [4, 4]]
    let backends : Array[&@ir.Backend] = [
      @ir.CpuRefBackend::new(),
      @ir.WasmBackend::new(),
    ]
    // Warm both passes so the first-call allocation does not land in the mean.
    ignore(g.verify(shapes))
    ignore(@ir.plan(g, backends))
    run("infer_shapes + verify (20 nodes)", () => ignore(g.verify(shapes)))
    run("plan, DP (20 nodes, 2 backends)", () => ignore(@ir.plan(g, backends)))
    run("compile = shapes + verify + plan", () => {
      ignore(g.verify(shapes))
      ignore(@ir.plan(g, backends))
    })
    // The two shipped backends disagree on elementwise vs matmul cost, so the
    // switch_cost = 0 plan alternates; the copy rows measure what that costs.
    let plan = @ir.plan(g, backends)
    let steady = @ir.plan_with(g, backends, switch_cost=1000.0)
    let x = @tensor.randn([4, 4], seed=21)
    let w = @tensor.randn([4, 4], seed=22)
    let probe = @ir.execute_with_plan(g, [x, w], plan)
    println(
      "  alternating run: transfers=\{probe.transfers()}, tensors_copied=\{probe.tensors_copied()}, elements_copied=\{probe.copied_elements()}",
    )
    println(
      "  alternating plan: segments=\{plan.segments().length()}, copies=\{plan.boundary_copies()}; switch_cost=1000: segments=\{steady.segments().length()}, copies=\{steady.boundary_copies()}",
    )
    // Segment-level timing: one timed run of the few-segment plan shows where the
    // wall clock actually goes instead of only reporting the total.
    let timed = @ir.execute_with_plan(g, [x, w], steady, timed=true)
    let segs = timed.segments()
    if segs.length() > 0 {
      let mut slowest = 0
      for i, seg in segs {
        if seg.elapsed_us() > segs[slowest].elapsed_us() {
          slowest = i
        }
      }
      println(
        "  timed run: total=\{timed.elapsed_us()} us, slowest segment [\{slowest}] \{segs[slowest].elapsed_us()} us on \{segs[slowest].backend()} (\{segs[slowest].nodes()} nodes)",
      )
    }
    // Dead-node elimination: keep only the first node of the chain, the other 19 die.
    let fat = chain_graph()
    fat.set_outputs([fat.input_count()])
    let slim = fat.prune()
    println(
      "  prune: \{fat.size()} nodes -> \{slim.size()} node, edges \{fat.edge_count()} -> \{slim.edge_count()}, dead=\{fat.dead_node_count()}",
    )
    run("prune, dead-node elimination (20 -> 1)", () => ignore(fat.prune()))
    run("plan on the pruned graph", () => ignore(@ir.plan(slim, backends)))
    run("ir execute (20 nodes)", () => ignore(@ir.execute(g, [x, w])))
    run("ir execute_with_plan (segments=\{plan.segments().length()})", () => {
      ignore(@ir.execute_with_plan(g, [x, w], plan))
    })
    run("ir execute_with_plan (segments=\{steady.segments().length()})", () => {
      ignore(@ir.execute_with_plan(g, [x, w], steady))
    })
    true
  } catch {
    _ => false
  }
  if !ok {
    println("graph compile measurement failed")
  }
}

///|
/// Graph vs eager for the demo MLP, at a batch size big enough that the per-node
/// interpreter overhead is visible but small enough to stay in cache.
fn report_model_graph() -> Unit {
  let ok = try {
    let batch = 16
    let in_features = 16
    let hidden = 32
    let out_features = 4
    let g = @examples.mlp_graph(batch, in_features, hidden, out_features)
    let shapes = @examples.mlp_graph_input_shapes(
      batch, in_features, hidden, out_features,
    )
    ignore(g.verify(shapes))
    run("mlp graph: verify (5 inputs, 3 nodes)", () => ignore(g.verify(shapes)))
    let wide = [
      [batch * 4, in_features],
      [in_features, hidden],
      [hidden],
      [hidden, out_features],
      [out_features],
    ]
    ignore(g.retarget(wide))
    run("mlp graph: retarget to batch \{batch * 4}", () => {
      ignore(g.retarget(wide))
    })
    let x = @tensor.randn([batch, in_features], seed=31)
    let inputs : Array[@tensor.Tensor] = [
      x,
      @tensor.randn([in_features, hidden], seed=32),
      @tensor.zeros([hidden]),
      @tensor.randn([hidden, out_features], seed=33),
      @tensor.zeros([out_features]),
    ]
    ignore(@ir.execute(g, inputs))
    run("mlp graph: execute (batch \{batch})", () => {
      ignore(@ir.execute(g, inputs))
    })
    // The same shapes through the eager module path, which is what the training
    // loop pays per step; the difference is the interpreter and shape bookkeeping.
    let model = @nn.Sequential::new([
      @nn.Linear::new(in_features, hidden, seed=34),
      @nn.ReLU::new(),
      @nn.Linear::new(hidden, out_features, seed=35),
    ])
    ignore(model.apply(x))
    run("nn forward (same shapes)", () => ignore(model.apply(x)))
    true
  } catch {
    _ => false
  }
  if !ok {
    println("model graph measurement failed")
  }
}

///|
/// Complexity commitment (docs/perf-commitment.md PC-1..PC-3). A millisecond
/// figure only means something on one machine, but the *growth ratio* between
/// two workload sizes does not: an O(n) kernel that turns O(n²) shows up as a
/// ratio far above the size multiplier. Each row prints `ratio=<big/small>x`,
/// which is what `scripts/check_perf_commit.mjs` asserts against a band.
fn scaling_section() -> Unit raise {
  let a_small = @tensor.ones([256, 1024])
  let b_small = @tensor.ones([256, 1024])
  let a_big = @tensor.ones([512, 2048])
  let b_big = @tensor.ones([512, 2048])
  // 4x elements: two reads and one write per element stay 4x.
  ratio_row(
    "scaling add, 4x elements",
    () => ignore(@ops.add(a_small, b_small)),
    () => ignore(@ops.add(a_big, b_big)),
  )
  // 8x flops (2·64³ -> 2·128³): tiled matmul stays near 8x, naive triple loop
  // would also be ~8x, but a bad blocking policy regresses to memory-bound 16x+.
  let m1 = @tensor.randn([64, 64], seed=41)
  let m2 = @tensor.randn([64, 64], seed=42)
  let n1 = @tensor.randn([128, 128], seed=43)
  let n2 = @tensor.randn([128, 128], seed=44)
  ratio_row("scaling matmul, 8x flops", () => ignore(@ops.matmul(m1, m2)), () => {
    ignore(@ops.matmul(n1, n2))
  })
  // 4x elements, three passes per row: the reduction stays O(n).
  let s_small = @tensor.randn([256, 1024], seed=45)
  let s_big = @tensor.randn([512, 2048], seed=46)
  ratio_row(
    "scaling softmax, 4x elements",
    () => ignore(@ops.softmax(s_small, dim=1)),
    () => ignore(@ops.softmax(s_big, dim=1)),
  )
}

///|
/// Time two sizes with the same harness as the throughput rows and print only
/// their ratio, so the number survives a change of machine.
fn ratio_row(
  name : String,
  small : () -> Unit raise,
  big : () -> Unit raise,
) -> Unit {
  let result = try {
    let ts = measure(small)
    let tb = measure(big)
    match (ts, tb) {
      (Some(s), Some(b)) => if s > 0.0 { Some(b / s) } else { None }
      _ => None
    }
  } catch {
    _ => None
  }
  match result {
    Some(r) => println("\{name}: ratio=\{format_ratio(r)}x")
    None => println("\{name}: failed")
  }
}

///|
fn format_ratio(r : Double) -> String {
  ((r * 100.0).round() / 100.0).to_string()
}

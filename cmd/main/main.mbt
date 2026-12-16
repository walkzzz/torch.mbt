// Executable entry point: a self-contained MTorch demo.

///|
fn main {
  println("MTorch demo (MoonBit tensor / autograd / backend-IR framework)")
  run_demo("tensor basics", () => demo_tensor())
  run_demo("reverse-mode autograd", () => demo_autograd())
  run_demo("MLP training", () => demo_training())
  run_demo("MNIST-shaped MLP (784-128-10)", () => demo_mnist())
  run_demo("cosine lr schedule", () => demo_schedule())
  run_demo("warmup then cosine", () => demo_warmup())
  run_demo("rmsprop", () => demo_rmsprop())
  run_demo("training state document", () => demo_training_state())
  run_demo("self-attention", () => demo_attention())
  run_demo("sequence classifier", () => demo_sequence())
  run_demo("backend planning", () => demo_backend_plan())
  run_demo("cnn backend parity", () => demo_parity())
  run_demo("fine-tune with a slower trunk", () => demo_finetune())
  run_demo("training curve and best weights", () => demo_curve())
  run_demo("resume a plateau run", () => demo_plateau_resume())
  run_demo("graph optimization", () => demo_graph_optimize())
  run_demo("binary classification", () => demo_binary())
  run_demo("interrupted training run", () => demo_resume())
  run_demo("shaping ops in the IR", () => demo_ir_ops())
  run_demo("graph export and reload", () => demo_export())
  run_demo("self-contained model bundle", () => demo_bundle())
  run_demo("train, ship, serve", () => demo_train_export())
  run_demo("quickstart", () => demo_quickstart())
  run_demo("epoch batching", () => demo_batching())
  run_demo("shuffled minibatch training", () => demo_minibatch())
  run_demo("cnn training", () => demo_cnn_train())
  run_demo("gradient check", () => demo_gradcheck())
  run_demo("one-call epoch loop", () => demo_train_epoch())
  run_demo("fit a curve in one call", () => demo_fit())
  run_demo("fit with a cosine schedule", () => demo_fit_schedule())
  run_demo("measure in eval mode", () => demo_evaluate())
  run_demo("held-out split", () => demo_heldout())
  run_demo("a budget that stops itself", () => demo_fit_early())
  run_demo("validation decides when to stop", () => demo_fit_validated())
  run_demo("pick the rate by trial", () => demo_sweep_rate())
  run_demo("a plateau that lowers the rate", () => demo_fit_plateau())
  run_demo("cnn training in one call", () => demo_cnn_fit())
  run_demo("clipping inside the loop", () => demo_clip())
  run_demo("what the model confuses", () => demo_confusion())
  run_demo("a line fitted by regression", () => demo_regression())
  run_demo("top-5 next to top-1", () => demo_topk())
  run_demo("a regression that stops itself", () => demo_regress_validated())
  run_demo("two outputs at once", () => demo_multi_output())
  run_demo("one batch, several forward passes", () => demo_accum())
  run_demo("an effective batch, assembled", () => demo_accum_mlp())
  run_demo("a regression step in slices", () => demo_regress_accum())
  run_demo("hold out, then slice", () => demo_accum_validated())
  run_demo("slicing past a normalising layer", () => demo_accum_norm())
}

///|
fn run_demo(title : String, body : () -> Unit raise) -> Unit {
  println("\n[\{title}]")
  body() catch {
    _ => println("  demo failed")
  }
}

///|
fn demo_tensor() -> Unit raise {
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
  println("  a = \{a.describe()}")
  println("  a^T = \{a.t().describe()}")
  println("  arange(0, 3) = \{@tensor.arange(0.0, 3.0).to_string()}")
  println("  a + 10.0 = \{@ops.add_scalar(a, 10.0).to_string()}")
}

///|
fn demo_autograd() -> Unit raise {
  let x = @tensor.Tensor::from_data([1.5, -2.0, 0.5], [3], requires_grad=true)
  let y = @ops.sum(@ops.tanh(@ops.mul(x, x)))
  y.backward()
  match x.grad {
    Some(g) => {
      let mut text = ""
      for i, v in g {
        if i > 0 {
          text = text + ", "
        }
        text = text + v.to_string()
      }
      println("  d/dx sum(tanh(x^2)) = [" + text + "]")
    }
    None => println("  gradient missing")
  }
  println("  graph size = \{y.graph_size()}")
}

///|
fn demo_training() -> Unit raise {
  let report = @examples.train_mlp()
  println("  initial loss = \{report.initial_loss()}")
  println("  final loss   = \{report.final_loss()}")
  println("  steps        = \{report.steps()}")
}

///|
fn demo_mnist() -> Unit raise {
  let report = @examples.train_mlp_mnist(steps=30, batch_size=64, lr=0.05)
  println("  initial loss = \{report.initial_loss()}")
  println("  final loss   = \{report.final_loss()}")
  println("  steps        = \{report.steps()}")
}

///|
fn demo_schedule() -> Unit raise {
  let report = @examples.train_mlp_cosine(steps=40, lr=0.05, min_lr=0.002)
  println("  lr first/last = \{report.first_lr()} -> \{report.last_lr()}")
  println("  initial loss  = \{report.initial_loss()}")
  println("  final loss    = \{report.final_loss()}")
}

///|
fn demo_training_state() -> Unit raise @core.TorchError {
  let r = @examples.training_state_roundtrip(steps=12, resumed_at=6)
  println(
    "  saved at step \{r.saved_step} (epoch \{r.saved_epoch}, lr \{r.saved_lr}), \{r.payload_bytes} bytes",
  )
  println(
    "  straight loss \{r.straight_loss} vs resumed \{r.resumed_loss}, parameter gap \{r.parameter_gap}",
  )
}

///|
fn demo_rmsprop() -> Unit raise @core.TorchError {
  let r = @examples.train_mlp_rmsprop(steps=100, lr=0.02)
  println(
    "  loss \{r.initial_loss} -> \{r.final_loss} over \{r.steps} RMSprop steps",
  )
  // The rate is a step size here, so the same run at a tenth of it still lands,
  // while a rate large enough to overshoot the optimum ends worse.
  let moderate = @examples.train_mlp_rmsprop(steps=40, lr=0.01)
  let large = @examples.train_mlp_rmsprop(steps=40, lr=0.05)
  println(
    "  40 steps: lr=0.01 -> \{moderate.final_loss}, lr=0.05 -> \{large.final_loss}",
  )
  let mom = @examples.train_mlp_rmsprop(steps=100, lr=0.02, momentum=0.9)
  println("  same run with momentum 0.9 -> \{mom.final_loss}")
}

///|
fn demo_warmup() -> Unit raise @core.TorchError {
  let r = @examples.train_mlp_warmup(steps=60, warmup=8, lr=0.1)
  println("  loss \{r.initial_loss} -> \{r.final_loss} over \{r.steps} steps")
  println(
    "  worst loss after step 0 = \{r.worst_loss}, last lr = \{r.final_lr}",
  )
}

///|
/// The cross-backend claim, printed: one CNN, a mixed plan that must split
/// because `conv2d` and `max_pool2d` sit outside the wasm claim, and the same
/// graph on cpu-ref alone. The two runs are compared value by value.
fn demo_parity() -> Unit raise {
  let report = @examples.cnn_backend_parity()
  println("  backends per node = " + report.backends())
  println(
    "  segments=\{report.segments()}, boundary_copies=\{report.boundary_copies()}",
  )
  println("  output = " + @core.shape_to_str(report.output_shape()))
  println("  wasm alone refused = " + report.wasm_only_rejected().to_string())
  println("  max |mixed - cpu-ref| = " + report.max_abs_diff().to_string())
}

///|
fn demo_backend_plan() -> Unit raise {
  let g = @ir.Graph::new(3)
  let relu = g.add_node(@ir.Relu, [0], [1, 4])
  let mm = g.add_node(@ir.MatMul, [relu, 1], [1, 2])
  let out = g.add_node(@ir.Add, [mm, 2], [1, 2])
  g.set_outputs([out])
  // Static shape check before planning: the declared shapes above are claims.
  let inferred = g.verify([[1, 4], [4, 2], [2]])
  println("  verified output shape = " + @core.shape_to_str(inferred[out]))
  let backends : Array[&@ir.Backend] = [
    @ir.CpuRefBackend::new(),
    @ir.WasmBackend::new(),
  ]
  let scheduled = @ir.plan(g, backends)
  println(scheduled.describe())
  // The planner is a DP over (node, backend): a large transfer cost collapses the
  // same graph onto a single backend.
  let steady = @ir.plan_with(g, backends, switch_cost=1000.0)
  println(
    "  with switch_cost=1000: segments=\{steady.segments().length()} cost=\{steady.total_cost()}",
  )
  // Run the graph through the plan: the interpreter follows the segments and
  // materializes the values that cross each backend boundary.
  let x = @tensor.Tensor::from_data([0.5, -1.0, 2.0, -3.0], [1, 4])
  let w = @tensor.Tensor::from_data(
    [1.0, 0.0, 0.5, 1.0, -0.5, 0.25, 2.0, -1.0],
    [4, 2],
  )
  let bias = @tensor.Tensor::from_data([0.5, -0.5], [2])
  let run = @ir.execute_with_plan(g, [x, w, bias], scheduled)
  println("  \{run.describe()} -> \{run.outputs()[0].to_string()}")
  println(run.describe_segments())
  // Per-segment precision: the matmul segment runs in F16, the rest in F32.
  let mixed = @ir.execute_with_plan(g, [x, w, bias], scheduled, segment_dtypes=[
    @core.F32,
    @core.F16,
    @core.F32,
  ])
  println(
    "  mixed f32/f16/f32 -> \{mixed.outputs()[0].dtype.to_str()} \{mixed.outputs()[0].to_string()}",
  )
  // The same MLP as an IR graph: the parameters enter as graph inputs, so a
  // trained model can be replayed without rebuilding the graph.
  let mlp = @examples.mlp_graph(2, 4, 8, 2)
  let mlp_plan = @ir.plan(mlp, backends)
  println("  mlp graph: \{mlp.describe()}")
  println(mlp_plan.describe())
  let mlp_out = @ir.execute(mlp, [
      @tensor.randn([2, 4], seed=20),
      @tensor.randn([4, 8], seed=21),
      @tensor.zeros([8]),
      @tensor.randn([8, 2], seed=22),
      @tensor.zeros([2]),
    ])[0]
  println("  mlp graph out -> \{mlp_out.to_string()}")
  let model = @nn.Sequential::new([
    @nn.Linear::new(4, 8, seed=7),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=8),
  ])
  println("  model: \{model.describe()}")
}

///|
fn demo_graph_optimize() -> Unit raise {
  let g = @ir.Graph::new(3)
  let relu = g.add_node(@ir.Relu, [0], [1, 4])
  let spare = g.add_node(@ir.Sigmoid, [relu], [1, 4])
  let mm = g.add_node(@ir.MatMul, [relu, 1], [1, 2])
  let out = g.add_node(@ir.Add, [mm, 2], [1, 2])
  ignore(spare)
  g.set_outputs([out])
  println("  built \{g.size()} nodes; dead = \{g.dead_node_count()}")
  let slim = g.prune()
  println(
    "  pruned to \{slim.size()} nodes, edges \{g.edge_count()} -> \{slim.edge_count()}",
  )
  println("  pruned ids: \{slim.describe()}")
  let backends : Array[&@ir.Backend] = [
    @ir.CpuRefBackend::new(),
    @ir.WasmBackend::new(),
  ]
  let slim_plan = @ir.plan(slim, backends)
  println(
    "  audit against both backends: \{slim_plan.audit(slim, backends).length()} problem(s)",
  )
  let x = @tensor.Tensor::from_data([0.5, -1.0, 2.0, 1.0], [1, 4])
  let w = @tensor.Tensor::from_data(
    [1.0, 0.0, 0.5, 1.0, -0.5, 0.25, 2.0, -1.0],
    [4, 2],
  )
  let bias = @tensor.Tensor::from_data([0.5, -0.5], [2])
  let run = @ir.execute_with_plan(
    slim,
    [x, w, bias],
    slim_plan,
    strict=true,
    backends~,
  )
  println("  strict run -> \{run.outputs()[0].to_string()}")
  // The same plan audited against a backend set it was not built for.
  let only_cpu : Array[&@ir.Backend] = [@ir.CpuRefBackend::new()]
  let problems = slim_plan.audit(slim, only_cpu)
  if problems.length() > 0 {
    println("  against cpu-ref only: " + problems[0])
  }
}

///|
fn demo_attention() -> Unit raise {
  let attn = @examples.SelfAttention::new(8, seed=31)
  let x = @tensor.randn([1, 5, 8], seed=32, requires_grad=true)
  let y = attn.apply(x)
  println(
    "  x \{@core.shape_to_str(x.shape)} -> y \{@core.shape_to_str(y.shape)}",
  )
  let loss = @ops.sum(y)
  loss.backward()
  // Every one of the six projection tensors has to receive a gradient; a
  // missing one means the residual path bypassed a projection.
  let mut with_grad = 0
  for p in attn.parameters() {
    if p.grad is Some(_) {
      with_grad = with_grad + 1
    }
  }
  println("  params with grad = \{with_grad} / \{attn.parameters().length()}")
  println("  graph size = \{loss.graph_size()}")
}

///|
fn demo_sequence() -> Unit raise {
  let (before, after) = @examples.train_sequence_classifier(steps=40)
  println("  accuracy first/last = \{before} -> \{after}")
  let model = @examples.SequenceClassifier::new(3, 8, 2, 4, seed=611)
  let batch = @tensor.randn([4, 4, 3], seed=612)
  println(
    "  logits \{@core.shape_to_str(model.apply(batch).shape)} from \{model.name()}",
  )
}

///|
fn demo_ir_ops() -> Unit raise {
  // pad -> topk -> einsum, all as graph nodes: the point is that shape
  // inference and execution agree on the same plan.
  let g = @ir.Graph::new(2)
  let padded = g.add_node(@ir.Pad, [0], [2, 4], attrs=[1.0, 1.0, 0.0, 0.0, 0.0])
  let top = g.add_node(@ir.TopK, [padded], [2, 2], attrs=[2.0, 1.0])
  let out = g.add_node(@ir.DimSum, [top], [2], attrs=[1.0])
  g.set_outputs([out])
  ignore(g.add_node(@ir.Relu, [padded], [2, 4]))
  let slim = g.prune()
  println("  \{g.size()} nodes, pruned to \{slim.size()}")
  // Shape inference walks pad -> topk -> reduce and has to land on [2, 1].
  let shapes = slim.verify([[2, 2], [2, 2]])
  println("  verified tail = " + @core.shape_to_str(shapes[slim.outputs()[0]]))
}

///|
fn demo_resume() -> Unit raise {
  // The second half of this run happens in freshly built objects that only
  // received two JSON documents, so a zero gap means the restart was invisible.
  let report = @examples.resume_training(steps=24, resumed_at=12)
  println("  restarted at step \{report.resumed_at()} of \{report.steps()}")
  println("  straight loss = \{report.straight_loss()}")
  println("  resumed loss  = \{report.resumed_loss()}")
  println("  parameter gap = \{report.parameter_gap()}")
}

///|
fn demo_binary() -> Unit raise {
  // The logits form of binary cross entropy, trained to convergence: the loss
  // asserts in the test package pin the numbers, this shows the descent.
  let report = @examples.train_binary(steps=60)
  println("  loss     \{report.initial_loss()} -> \{report.final_loss()}")
  println(
    "  accuracy \{report.initial_accuracy()} -> \{report.final_accuracy()}",
  )
}

///|
fn demo_export() -> Unit raise {
  // A graph is the deployable half of a model: small, readable, and the only
  // thing a runtime has to agree on. Export it, reload it in a fresh object, and
  // check the two copies compute the same tensor.
  let shapes = @examples.mlp_graph_input_shapes(2, 4, 8, 2)
  let g = @examples.mlp_graph(2, 4, 8, 2)
  let text = g.to_json_string(input_shapes=shapes)
  let back = @ir.graph_from_json_string(text)
  println("  document \{text.length()} bytes over \{back.size()} nodes")
  let x = @tensor.randn([2, 4], seed=20)
  let w1 = @tensor.randn([4, 8], seed=21)
  let b1 = @tensor.zeros([8])
  let w2 = @tensor.randn([8, 2], seed=22)
  let b2 = @tensor.zeros([2])
  let left = @ir.execute(g, [x, w1, b1, w2, b2])[0]
  let right = @ir.execute(back, [x, w1, b1, w2, b2])[0]
  let mut same = true
  for i, v in left.data {
    if v != right.data[i] {
      same = false
    }
  }
  println("  original -> \{left.to_string()}")
  println("  reloaded -> \{right.to_string()} (identical=\{same})")
}

///|
fn demo_bundle() -> Unit raise {
  // One document carrying structure and weights: the runtime that reads it needs
  // no knowledge of how the model was built.
  let shapes = @examples.mlp_graph_input_shapes(2, 4, 8, 2)
  let g = @examples.mlp_graph(2, 4, 8, 2)
  let w1 = @tensor.randn([4, 8], seed=21)
  let b1 = @tensor.zeros([8])
  let w2 = @tensor.randn([8, 2], seed=22)
  let b2 = @tensor.zeros([2])
  let model = @ir.Model::new(
    g,
    input_shapes=shapes,
    weight_slots=[1, 2, 3, 4],
    weights=[w1, b1, w2, b2],
  )
  let text = model.to_json_string()
  let loaded = @ir.model_from_json_string(text)
  let x = @tensor.randn([2, 4], seed=20)
  let a = model.forward([x])[0]
  let b = loaded.forward([x])[0]
  let mut same = true
  for i, v in a.data {
    if v != b.data[i] {
      same = false
    }
  }
  println(
    "  bundle \{text.length()} bytes, \{loaded.weight_count()} weights, \{loaded.data_input_count()} data input(s)",
  )
  println("  before -> \{a.to_string()}")
  println("  after  -> \{b.to_string()} (identical=\{same})")
}

///|
fn demo_train_export() -> Unit raise @core.TorchError {
  let report = @examples.train_and_export(steps=60)
  println(
    "  loss \{report.initial_loss} -> \{report.final_loss} over 60 Adam steps",
  )
  let same = report.max_abs_diff == 0.0
  println(
    "  bundle \{report.bundle_length} bytes, \{report.weights} weights, predictions identical=\{same}",
  )
}

///|
fn demo_quickstart() -> Unit raise @core.TorchError {
  let r = @examples.quickstart()
  println("  sum of [1,2,3,4] = \{r.tensor_sum}")
  println("  d(x*x)/dx at x=3 = \{r.dz_dx}")
  println("  one SGD step: loss \{r.loss_before} -> \{r.loss_after}")
  println(
    "  graph path matches eager=\{r.graph_matches_eager}, bundle \{r.bundle_length} bytes, reload identical=\{r.bundle_identical}",
  )
}

///|
fn demo_gradcheck() -> Unit raise @core.TorchError {
  let reports = @gradcheck.self_check()
  let mut all_ok = true
  for r in reports {
    if !r.ok {
      all_ok = false
    }
  }
  println(
    "  \{reports.length()} activation/loss op(s) checked, all agree: \{all_ok}",
  )
  let rows = @gradcheck.ops_check()
  let mut worst = 0.0
  let mut worst_name = ""
  for row in rows {
    let rel = row.report().max_rel_error
    if rel > worst {
      worst = rel
      worst_name = row.name()
    }
  }
  println(
    "  \{@gradcheck.assert_ops_check()} op(s) in the wider catalogue agree; worst rel \{worst} on \{worst_name}",
  )
  let model = @nn.Sequential::new([
    @nn.Linear::new(3, 4, seed=720),
    @nn.ReLU::new(),
    @nn.Linear::new(4, 2, seed=721),
  ])
  let net : &@nn.Module = model
  let xb = @tensor.randn([6, 3], seed=722)
  let yb = @tensor.Tensor::from_data(
    [0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
    [6],
    dtype=@core.DType::I32,
  )
  let tensors = @gradcheck.assert_module_check(net, () => {
    @ops.cross_entropy(net.forward(xb), yb)
  })
  println(
    "  \{tensors} parameter tensor(s) of a 3-4-2 MLP match their finite differences",
  )
}

///|
fn demo_batching() -> Unit raise {
  println("  12 samples, batch 5, seed 4")
  let batches = @train.epoch_batches(12, batch_size=5, seed=4)
  println("  batches = \{batches.length()}")
  for i, batch in batches {
    println("    #\{i}: \{batch.map(fn(v) { v.to_string() }).join(",")}")
  }
  println(
    "  drop_last -> \{@train.batches_per_epoch(12, batch_size=5, drop_last=true)} batches of 5",
  )
}

///|
fn demo_minibatch() -> Unit raise {
  let r = @examples.minibatch_training()
  println(
    "  samples=\{r.samples()} epochs=\{r.epochs()} batches/epoch=\{r.batches_per_epoch()}",
  )
  println(
    "  loss \{r.loss_start()} -> \{r.loss_end()}, accuracy \{r.accuracy_start()} -> \{r.accuracy_end()}",
  )
  println("  epochs with a different first batch: \{r.order_advances()}")
}

///|
fn demo_cnn_train() -> Unit raise {
  let r = @examples.cnn_training()
  println(
    "  64 images, \{r.epochs()} epochs: loss \{r.loss_start()} -> \{r.loss_end()}, accuracy \{r.accuracy_start()} -> \{r.accuracy_end()}",
  )
}

///|
fn demo_plateau_resume() -> Unit raise {
  let r = @examples.plateau_resume()
  println(
    "  \{r.epochs()} epochs, cut at \{r.cut()}: loss \{r.uninterrupted_loss()} vs \{r.resumed_loss()}",
  )
  println(
    "  gap \{r.loss_gap()}, reductions \{r.uninterrupted_reductions()} vs \{r.resumed_reductions()}, rate matched: \{r.rate_matched()}",
  )
  println("  curve rows carried through the document: \{r.resumed_rows()}")
}

///|
fn demo_curve() -> Unit raise {
  let r = @examples.training_curve()
  println(
    "  \{r.epochs_run()}/\{r.planned_epochs()} epochs, stopped early: \{r.stopped_early()}",
  )
  println(
    "  loss \{r.initial_loss()} -> \{r.final_loss()}, best \{r.best_loss()} at epoch \{r.best_epoch()}",
  )
  println(
    "  restored loss \{r.restored_loss()}, accuracy \{r.accuracy_restored()}, csv rows \{r.csv_rows()}",
  )
}

///|
fn demo_finetune() -> Unit raise {
  let r = @examples.finetune_lr_scale()
  println(
    "  \{r.steps()} steps on a relabelled task: accuracy \{r.accuracy_before()} -> \{r.accuracy_scaled()}",
  )
  println(
    "  trunk move: frozen=\{r.frozen_trunk_delta()} scaled=\{r.scaled_trunk_delta()} uniform=\{r.uniform_trunk_delta()}",
  )
  println("  head move at full rate: \{r.scaled_head_delta()}")
}

///|
fn demo_train_epoch() -> Unit raise {
  let samples : Int32 = 24
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 5).to_double() / 6.0 - 0.4
    let b = (i % 3).to_double() / 7.0 - 0.2
    xs.push(a)
    xs.push(b)
    ys.push(if a + b > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed=730),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=731),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.5)
  let mut first = 0.0
  let mut last = @train.train_epoch(
    model,
    optimizer,
    inputs,
    targets,
    batch_size=6,
  )
  for epoch in 0..<60 {
    let report = @train.train_epoch(
      model,
      optimizer,
      inputs,
      targets,
      batch_size=6,
      seed=epoch,
      epoch~,
    )
    if epoch == 0 {
      first = report.loss()
    }
    last = report
  }
  println(
    "  \{samples} samples, batch 6: \{last.batches()} batches, \{last.samples()} samples",
  )
  println("  loss \{first} -> \{last.loss()}, accuracy \{last.accuracy()}")
}

///|
fn demo_fit() -> Unit raise {
  let samples : Int32 = 24
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 5).to_double() / 6.0 - 0.4
    let b = (i % 3).to_double() / 7.0 - 0.2
    xs.push(a)
    xs.push(b)
    ys.push(if a + b > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed=740),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=741),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.5)
  let curve = @train.fit(
    model,
    optimizer,
    inputs,
    targets,
    epochs=60,
    batch_size=6,
    seed=3,
  )
  println(
    "  rows \{curve.length()}, loss \{curve.loss_at(0)} -> \{curve.loss_at(59)}",
  )
  match curve.best_epoch() {
    Some(epoch) =>
      match curve.best_loss() {
        Some(loss) => println("  best epoch \{epoch}, best loss \{loss}")
        None => println("  best epoch \{epoch}, loss not recorded")
      }
    None => println("  no best epoch recorded")
  }
  match curve.metric_at(59) {
    Some(value) => println("  last row accuracy \{value}")
    None => println("  last row has no metric")
  }
}

///|
fn demo_evaluate() -> Unit raise {
  let samples : Int32 = 24
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 5).to_double() / 6.0 - 0.4
    let b = (i % 3).to_double() / 7.0 - 0.2
    xs.push(a)
    xs.push(b)
    ys.push(if a + b > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed=750),
    @nn.ReLU::new(),
    @nn.Dropout::new(0.2),
    @nn.Linear::new(8, 2, seed=751),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.5)
  let curve = @train.fit(
    model,
    optimizer,
    inputs,
    targets,
    epochs=80,
    batch_size=6,
    seed=4,
  )
  model.set_training(false)
  let report = @train.evaluate(model, inputs, targets, batch_size=6)
  let last = curve.length() - 1
  let last_accuracy = match curve.metric_at(last) {
    Some(value) => "\{value}"
    None => "n/a"
  }
  println(
    "  last training row: loss \{curve.loss_at(last)}, accuracy \{last_accuracy}",
  )
  println(
    "  eval mode: loss \{report.loss()}, accuracy \{report.accuracy()} over \{report.samples()} samples in \{report.batches()} batches",
  )
}

///|
fn demo_heldout() -> Unit raise {
  let r = @examples.heldout_split()
  println(
    "  \{r.train_samples()} train / \{r.heldout_samples()} held out, 12% labels flipped",
  )
  println(
    "  accuracy: train \{r.train_accuracy()} vs held out \{r.heldout_accuracy()}",
  )
  println("  loss: train \{r.train_loss()} vs held out \{r.heldout_loss()}")
}

///|
fn demo_fit_early() -> Unit raise {
  let samples : Int32 = 64
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 7).to_double() / 8.0 - 0.375
    let b = (i % 5).to_double() / 9.0 - 0.222
    xs.push(a)
    xs.push(b)
    let mut label = if a + b > 0.0 { 1.0 } else { 0.0 }
    if i % 11 == 0 {
      label = 1.0 - label
    }
    ys.push(label)
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed=760),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=761),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.05)
  let report = @train.fit_early(
    model,
    optimizer,
    inputs,
    targets,
    epochs=200,
    patience=6,
    min_delta=1.0e-4,
    batch_size=8,
    seed=5,
  )
  println(
    "  ran \{report.epochs_run()}/200 epochs, stopped early: \{report.stopped()}",
  )
  println(
    "  best epoch \{report.best_epoch()} at loss \{report.best_loss()}, weights restored: \{report.restored()}",
  )
  let first = report.history().loss_at(0)
  println("  loss \{first} -> best \{report.best_loss()}")
}

///|
fn demo_fit_validated() -> Unit raise {
  let samples : Int32 = 96
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 7).to_double() / 8.0 - 0.375
    let b = (i % 5).to_double() / 9.0 - 0.222
    xs.push(a)
    xs.push(b)
    let mut label = if a + b > 0.0 { 1.0 } else { 0.0 }
    if i % 11 == 0 {
      label = 1.0 - label
    }
    ys.push(label)
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 16, seed=770),
    @nn.ReLU::new(),
    @nn.Linear::new(16, 2, seed=771),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.5)
  let report = @train.fit_validated(
    model,
    optimizer,
    inputs,
    targets,
    epochs=120,
    every=4,
    patience=5,
    min_delta=1.0e-4,
    batch_size=8,
    seed=1,
  )
  println(
    "  ran \{report.epochs_run()}/120 epochs, stopped early: \{report.stopped()}",
  )
  println(
    "  kept epoch \{report.best_epoch()} at validation loss \{report.best_val_loss()}, restored: \{report.restored()}",
  )
  println(
    "  accuracy: train \{report.train_accuracy()} vs validation \{report.val_accuracy()}",
  )
  let table = report
    .to_csv()
    .split("\n")
    .map(fn(line) { line.to_owned() })
    .collect()
  println("  table rows \{table.length() - 1}: \{table[0]}")
  println("  last row: \{table[table.length() - 1]}")
  let rows = report.history().length() - 1
  println(
    "  train loss \{report.history().loss_at(0)} -> \{report.history().loss_at(rows)}, validation loss \{report.val_loss_at(0)} -> \{report.val_loss_at(rows)}",
  )
}

///|
fn demo_fit_schedule() -> Unit raise {
  let samples : Int32 = 24
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 5).to_double() / 6.0 - 0.4
    let b = (i % 3).to_double() / 7.0 - 0.2
    xs.push(a)
    xs.push(b)
    ys.push(if a + b > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed=780),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=781),
  ])
  let optimizer = @optim.SGD::new(model.parameters(), 0.6)
  let o : &@optim.Optimizer = optimizer
  let plan = @optim.CosineAnnealingLR::new(0.6, t_max=40, min_lr=0.01)
  let curve = @train.fit(
    model,
    o,
    inputs,
    targets,
    epochs=40,
    batch_size=6,
    seed=6,
    schedule=(plan : &@optim.LrSchedule),
  )
  println(
    "  rate \{plan.lr(0)} -> \{plan.lr(39)} (min \{plan.lr(39) < plan.lr(0)}), last applied \{o.learning_rate()}",
  )
  println(
    "  rows \{curve.length()}, loss \{curve.loss_at(0)} -> \{curve.loss_at(39)}",
  )
}

///|
fn demo_sweep_rate() -> Unit raise {
  let samples : Int32 = 96
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 7).to_double() / 8.0 - 0.375
    let b = (i % 5).to_double() / 9.0 - 0.222
    xs.push(a)
    xs.push(b)
    let mut label = if a + b > 0.0 { 1.0 } else { 0.0 }
    if i % 11 == 0 {
      label = 1.0 - label
    }
    ys.push(label)
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 16, seed=790),
    @nn.ReLU::new(),
    @nn.Linear::new(16, 2, seed=791),
  ])
  let rates : Array[Double] = [0.02, 0.2, 0.8, 2.0]
  let sweep = @train.sweep_rate(
    model,
    inputs,
    targets,
    rates,
    epochs=40,
    every=4,
    patience=6,
    batch_size=8,
    seed=1,
  )
  let rows = sweep
    .to_csv()
    .split("\n")
    .map(fn(line) { line.to_owned() })
    .collect()
  println("  trial rows \{rows.length() - 1}: \{rows[0]}")
  for i in 1..<rows.length() {
    println("  \{rows[i]}")
  }
  match sweep.best_rate() {
    Some(rate) => println("  lowest validation loss at rate \{rate}")
    None => println("  no trial completed")
  }
}

///|
fn demo_fit_plateau() -> Unit raise {
  let samples : Int32 = 96
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 7).to_double() / 8.0 - 0.375
    let b = (i % 5).to_double() / 9.0 - 0.222
    xs.push(a)
    xs.push(b)
    let mut label = if a + b > 0.0 { 1.0 } else { 0.0 }
    if i % 11 == 0 {
      label = 1.0 - label
    }
    ys.push(label)
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 16, seed=795),
    @nn.ReLU::new(),
    @nn.Linear::new(16, 2, seed=796),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.8)
  let report = @train.fit_plateau(
    model,
    optimizer,
    inputs,
    targets,
    epochs=40,
    base_rate=0.8,
    factor=0.5,
    patience=1,
    batch_size=8,
    seed=1,
  )
  let rows = report
    .to_csv()
    .split("\n")
    .map(fn(line) { line.to_owned() })
    .collect()
  println("  \{rows[0]}")
  for i in 1..<rows.length() {
    println("  \{rows[i]}")
  }
  println(
    "  rate reductions \{report.reductions()}, next rate \{report.final_rate()}, best loss \{report.best_loss()}",
  )
}

///|
fn demo_cnn_fit() -> Unit raise {
  let samples : Int32 = 8
  let values : Array[Double] = []
  let labels : Array[Double] = []
  for i in 0..<samples {
    let base = if i % 2 == 0 { 0.6 } else { -0.6 }
    for j in 0..<16 {
      values.push(base + (j % 3).to_double() * 0.02)
    }
    labels.push(if base > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(values, [samples, 1, 4, 4])
  let targets = @tensor.Tensor::from_data(
    labels,
    [samples],
    dtype=@core.DType::I32,
  )
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Conv2d::new(1, 2, 3, seed=840),
    @nn.ReLU::new(),
    @nn.Flatten::new(),
    @nn.Linear::new(8, 2, seed=841),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  let history = @train.fit(
    model,
    optimizer,
    inputs,
    targets,
    epochs=30,
    batch_size=4,
    seed=1,
  )
  println("  input shape [8, 1, 4, 4]")
  println("  loss \{history.loss_at(0)} -> \{history.loss_at(29)}")
  let report = @train.evaluate(model, inputs, targets, batch_size=4)
  println("  evaluation: loss \{report.loss()}, accuracy \{report.accuracy()}")
}

///|
fn demo_clip() -> Unit raise {
  let samples : Int32 = 96
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 7).to_double() / 8.0 - 0.375
    let b = (i % 5).to_double() / 9.0 - 0.222
    xs.push(a)
    xs.push(b)
    let mut label = if a + b > 0.0 { 1.0 } else { 0.0 }
    if i % 11 == 0 {
      label = 1.0 - label
    }
    ys.push(label)
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let loose : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 16, seed=850),
    @nn.ReLU::new(),
    @nn.Linear::new(16, 2, seed=851),
  ])
  let tight : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 16, seed=850),
    @nn.ReLU::new(),
    @nn.Linear::new(16, 2, seed=851),
  ])
  let loose_opt : &@optim.Optimizer = @optim.SGD::new(loose.parameters(), 0.8)
  let tight_opt : &@optim.Optimizer = @optim.SGD::new(tight.parameters(), 0.8)
  println("  epoch  no-clip: loss / grad / step   clipped: loss / grad / step")
  for epoch in 0..<6 {
    let loose_before = flatten_params(loose.parameters())
    let a = @train.train_epoch(
      loose,
      loose_opt,
      inputs,
      targets,
      batch_size=8,
      seed=epoch,
      epoch~,
    )
    let loose_step = param_distance(loose_before, loose.parameters())
    let tight_before = flatten_params(tight.parameters())
    let b = @train.train_epoch(
      tight,
      tight_opt,
      inputs,
      targets,
      batch_size=8,
      seed=epoch,
      epoch~,
      clip_norm=0.05,
    )
    let tight_step = param_distance(tight_before, tight.parameters())
    println(
      "  \{epoch}   \{a.loss()} / \{a.grad_norm()} / \{loose_step}   \{b.loss()} / \{b.grad_norm()} / \{tight_step}",
    )
  }
}

///|
fn flatten_params(params : Array[@tensor.Tensor]) -> Array[Double] {
  let out : Array[Double] = []
  for p in params {
    for v in p.data {
      out.push(v)
    }
  }
  out
}

///|
fn param_distance(
  before : Array[Double],
  params : Array[@tensor.Tensor],
) -> Double {
  let now = flatten_params(params)
  let mut total = 0.0
  for i, v in now {
    let d = v - before[i]
    total = total + d * d
  }
  total.sqrt()
}

///|
fn demo_confusion() -> Unit raise {
  let samples : Int32 = 96
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let a = (i % 7).to_double() / 8.0 - 0.375
    let b = (i % 5).to_double() / 9.0 - 0.222
    xs.push(a)
    xs.push(b)
    let mut label = if a + b > 0.0 { 1.0 } else { 0.0 }
    if i % 11 == 0 {
      label = 1.0 - label
    }
    ys.push(label)
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 2])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 16, seed=870),
    @nn.ReLU::new(),
    @nn.Linear::new(16, 2, seed=871),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.5)
  ignore(
    @train.fit(
      model,
      optimizer,
      inputs,
      targets,
      epochs=40,
      batch_size=8,
      seed=1,
    ),
  )
  model.set_training(false)
  let table = @train.confusion_matrix(model, inputs, targets, batch_size=8)
  let rows = table
    .to_csv()
    .split("\n")
    .map(fn(line) { line.to_owned() })
    .collect()
  for row in rows {
    println("  \{row}")
  }
  println(
    "  accuracy \{table.accuracy()}, macro F1 \{table.macro_f1()}, recall \{table.recall(0)} / \{table.recall(1)}",
  )
}

///|
/// A regression target is a number, not a class, so the summary has to be an error
/// in the target's own units and a variance-explained ratio instead of an accuracy.
/// The same model is measured before and after training so the two numbers can be
/// read as a change rather than as an absolute.
fn demo_regression() -> Unit raise {
  let samples : Int32 = 64
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let x = i.to_double() / 16.0 - 2.0
    xs.push(x)
    ys.push(2.0 * x - 1.0)
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 1])
  let targets = @tensor.Tensor::from_data(ys, [samples, 1])
  let model : &@nn.Module = @nn.Linear::new(1, 1, seed=950)
  let before = @train.evaluate_regression(model, inputs, targets, batch_size=16)
  println(
    "  before: mse \{before.mse()}, mae \{before.mae()}, r2 \{before.r2()}",
  )
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.1)
  let history = @train.fit_regression(
    model,
    optimizer,
    inputs,
    targets,
    epochs=60,
    batch_size=16,
    seed=3,
  )
  model.set_training(false)
  let after = @train.evaluate_regression(model, inputs, targets, batch_size=16)
  println(
    "  after \{history.length()} epochs: mse \{after.mse()}, mae \{after.mae()}, r2 \{after.r2()}",
  )
  println(
    "  loss \{history.loss_at(0)} -> \{history.loss_at(history.length() - 1)}",
  )
  // r2 is 1 minus the residual variance over the total variance, so a model that
  // cannot beat "always predict the mean" lands at or below 0 rather than at 0.5.
  println(
    "  r2 of 1 would mean the residuals are gone; 0 means the mean was as good",
  )
}

///|
/// A ten-class model is never judged by top-1 alone: putting the right class second
/// out of ten is a different failure from putting it last, and top-5 is the number
/// that separates the two.
fn demo_topk() -> Unit raise {
  let samples : Int32 = 200
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let label = i % 10
    // The features encode only the label's parity, so five classes share every
    // input pattern: top-1 cannot beat one in five, while top-5 can be perfect.
    for f in 0..<4 {
      let hot = if f == label % 2 { 1.0 } else { 0.0 }
      xs.push(hot)
    }
    ys.push(label.to_double())
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 4])
  let targets = @tensor.Tensor::from_data(ys, [samples], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(4, 32, seed=980),
    @nn.ReLU::new(),
    @nn.Linear::new(32, 10, seed=981),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.3)
  ignore(
    @train.fit(
      model,
      optimizer,
      inputs,
      targets,
      epochs=30,
      batch_size=32,
      seed=5,
    ),
  )
  model.set_training(false)
  let logits = model.forward(inputs)
  let top1 = @train.top_k_accuracy_of_logits(logits, targets, k=1)
  let top5 = @train.top_k_accuracy_of_logits(logits, targets, k=5)
  println("  top-1 \{top1}, top-5 \{top5}")
  let ranked = @train.row_topk(logits, k=3)
  println(
    "  first row ranks \{ranked[0][0]}, \{ranked[0][1]}, \{ranked[0][2]}; target \{targets.data[0].to_int()}",
  )
}

///|
/// A regression fit that watches a held-out split can stop itself. The training
/// curve keeps falling on noisy data while the held-out error bottoms out, and the
/// only honest stopping signal is the second of the two.
fn demo_regress_validated() -> Unit raise {
  let samples : Int32 = 96
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<samples {
    let x = i.to_double() / 12.0 - 4.0
    xs.push(x)
    // A rippled target: a linear model can follow the trend but not the ripple, so
    // the held-out error bottoms out instead of reaching zero.
    ys.push(2.0 * x - 1.0 + 0.6 * ((i % 5).to_double() / 5.0 - 0.4))
  }
  let inputs = @tensor.Tensor::from_data(xs, [samples, 1])
  let targets = @tensor.Tensor::from_data(ys, [samples, 1])
  let model : &@nn.Module = @nn.Linear::new(1, 1, seed=995)
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.05)
  let report = @train.fit_regression_validated(
    model,
    optimizer,
    inputs,
    targets,
    epochs=200,
    every=4,
    patience=8,
    batch_size=8,
    seed=4,
  )
  println(
    "  ran \{report.epochs_run()} epochs (stopped \{report.stopped()}), best at \{report.best_epoch()}",
  )
  println(
    "  train mse \{report.train_mse()}, val mse \{report.val_mse()}, val r2 \{report.val_r2()}",
  )
  let rows = report.to_csv().split("\n").collect()
  println("  table has \{rows.length()} lines, header \{rows[0]}")
}

///|
/// Two outputs at once: the loss averages over both columns, so a model that fits
/// one and misses the other is scored half wrong. There is no argmax to fall back
/// on here, which is exactly why the regression path exists.
fn demo_multi_output() -> Unit raise {
  let run = @examples.train_linear_regression(samples=128, epochs=200)
  println("  \{run.samples()} rows, \{run.features()} in, \{run.outputs()} out")
  println("  before: mse \{run.mse_before()}, r2 \{run.r2_before()}")
  println(
    "  after \{run.epochs()} epochs (stopped \{run.stopped()}, best \{run.best_epoch()}): train mse \{run.train_mse()}, val mse \{run.val_mse()}, val r2 \{run.val_r2()}",
  )
}

///|
/// The same logical batch, forwarded in slices. Both runs take one optimizer step
/// on ten samples; one forwards all ten at once, the other forwards 4 + 4 + 2 and
/// scales each slice's loss so the short tail does not outvote the others.
fn demo_accum() -> Unit raise {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<10 {
    xs.push((i % 5).to_double() / 5.0 - 0.4)
    xs.push(if i < 5 { -0.3 } else { 0.3 })
    ys.push(if i < 5 { 0.0 } else { 1.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [10, 2])
  let targets = @tensor.Tensor::from_data(ys, [10], dtype=@core.DType::I32)
  let build = () => {
    @nn.Sequential::new([
      @nn.Linear::new(2, 6, seed=1200),
      @nn.ReLU::new(),
      @nn.Linear::new(6, 2, seed=1201),
    ])
  }
  let whole_model = build()
  let sliced_model = build()
  let whole : &@nn.Module = whole_model
  let sliced : &@nn.Module = sliced_model
  let opt_whole : &@optim.Optimizer = @optim.SGD::new(whole.parameters(), 0.5)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(sliced.parameters(), 0.5)
  let once = @train.train_epoch(
    whole,
    opt_whole,
    inputs,
    targets,
    batch_size=10,
    seed=7,
  )
  let split = @train.train_epoch_accum(
    sliced,
    opt_sliced,
    inputs,
    targets,
    batch_size=10,
    micro_batch=4,
    seed=7,
  )
  println(
    "  one pass:  loss \{once.loss()}, norm \{once.grad_norm()}, steps \{once.batches()}",
  )
  println(
    "  slices:    loss \{split.loss()}, norm \{split.grad_norm()}, steps \{split.batches()}, forwards \{split.slices()}",
  )
  let a = whole.parameters()
  let b = sliced.parameters()
  let mut gap = 0.0
  for i, p in a {
    for j, v in p.data {
      let d = (v - b[i].data[j]).abs()
      if d > gap {
        gap = d
      }
    }
  }
  println("  largest parameter gap \{gap}")
}

///|
/// The case accumulation exists for: a hidden layer wide enough that batch 32 is
/// what fits, while the run wants the gradient of batch 32 taken in slices of 8.
/// Three numbers decide whether it worked -- the gap against a whole-batch step,
/// the loss curve, and an eval-mode accuracy.
fn demo_accum_mlp() -> Unit raise {
  let run = @examples.train_accumulated_mlp(samples=96, epochs=12)
  println(
    "  \{run.samples()} rows, \{run.features()} in, \{run.classes()} classes",
  )
  println(
    "  steps of \{run.batch_size()} taken \{run.batch_size() / run.micro_batch()} at a time: whole \{run.whole_loss()} vs sliced \{run.split_loss()}",
  )
  println("  largest parameter gap \{run.gap()}")
  println(
    "  \{run.epochs()} epochs: loss \{run.first_loss()} -> \{run.last_loss()}, accuracy \{run.accuracy()}",
  )
}

///|
/// The same slicing on the regression driver, where the loss is already a mean of
/// squared errors over both output columns: one step on ten rows against the same
/// step taken 4 + 4 + 2.
fn demo_regress_accum() -> Unit raise {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<10 {
    let a = (i % 5).to_double() / 5.0 - 0.4
    let b = (i % 3).to_double() / 3.0 - 0.3
    xs.push(a)
    xs.push(b)
    ys.push(2.0 * a - 1.5 * b + 0.25)
    ys.push(-a + 0.5 * b - 0.1)
  }
  let inputs = @tensor.Tensor::from_data(xs, [10, 2])
  let targets = @tensor.Tensor::from_data(ys, [10, 2])
  let whole_model = @nn.Linear::new(2, 2, seed=1600)
  let sliced_model = @nn.Linear::new(2, 2, seed=1600)
  let whole : &@nn.Module = whole_model
  let sliced : &@nn.Module = sliced_model
  let opt_whole : &@optim.Optimizer = @optim.SGD::new(whole.parameters(), 0.3)
  let opt_sliced : &@optim.Optimizer = @optim.SGD::new(sliced.parameters(), 0.3)
  let once = @train.train_epoch_mse(
    whole,
    opt_whole,
    inputs,
    targets,
    batch_size=10,
    seed=3,
  )
  let split = @train.train_epoch_mse_accum(
    sliced,
    opt_sliced,
    inputs,
    targets,
    batch_size=10,
    micro_batch=4,
    seed=3,
  )
  println("  one pass: mse \{once.loss()} in \{once.batches()} step")
  println(
    "  slices:   mse \{split.loss()} in \{split.batches()} step, \{split.slices()} forwards",
  )
  let a = whole.parameters()
  let b = sliced.parameters()
  let mut gap = 0.0
  for i, p in a {
    for j, v in p.data {
      let d = (v - b[i].data[j]).abs()
      if d > gap {
        gap = d
      }
    }
  }
  println("  largest parameter gap \{gap}")
  let curve = @train.fit_regression_accum(
    sliced,
    opt_sliced,
    inputs,
    targets,
    epochs=40,
    batch_size=4,
    micro_batch=3,
    seed=3,
  )
  let eval = @train.evaluate_regression(sliced, inputs, targets, batch_size=4)
  println(
    "  40 more epochs: mse \{curve.loss_at(0)} -> \{curve.loss_at(39)}, r2 \{eval.r2()}",
  )
}

///|
/// The realistic pairing: a held-out split decides when to stop, and the training
/// epoch is sliced because the logical batch does not fit. The run reports the same
/// things `fit_validated` reports, so the two are interchangeable at the call site.
fn demo_accum_validated() -> Unit raise {
  let xs : Array[Double] = []
  let ys : Array[Double] = []
  for i in 0..<40 {
    let a = (i % 5).to_double() / 5.0 - 0.4
    let b = (i % 4).to_double() / 4.0 - 0.375
    xs.push(a)
    xs.push(b)
    ys.push(if a + b > 0.0 { 1.0 } else { 0.0 })
  }
  let inputs = @tensor.Tensor::from_data(xs, [40, 2])
  let targets = @tensor.Tensor::from_data(ys, [40], dtype=@core.DType::I32)
  let model : &@nn.Module = @nn.Sequential::new([
    @nn.Linear::new(2, 8, seed=1700),
    @nn.ReLU::new(),
    @nn.Linear::new(8, 2, seed=1701),
  ])
  let optimizer : &@optim.Optimizer = @optim.SGD::new(model.parameters(), 0.5)
  let report = @train.fit_validated_accum(
    model,
    optimizer,
    inputs,
    targets,
    epochs=40,
    every=4,
    patience=4,
    batch_size=15,
    micro_batch=4,
    seed=5,
  )
  println(
    "  ran \{report.epochs_run()} epochs (stopped \{report.stopped()}), best at \{report.best_epoch()}",
  )
  println(
    "  best val loss \{report.best_val_loss()}, restored \{report.restored()}",
  )
  println(
    "  train accuracy \{report.train_accuracy()}, val accuracy \{report.val_accuracy()}",
  )
  let rows = report.to_csv().split("\n").collect()
  println("  table has \{rows.length()} lines, header \{rows[0]}")
}

///|
/// The caveat, with numbers: the same step taken whole and in halves on a
/// `BatchNorm2d` stack, once with the statistics live and once with them frozen.
fn demo_accum_norm() -> Unit raise {
  let run = @examples.probe_norm_accumulation(images=8, channels=3, size=4)
  println(
    "  \{run.images()} images, batches of \{run.images()} taken \{run.images() / run.micro_batch()} at a time",
  )
  println(
    "  statistics live: parameter gap \{run.training_gap()}, loss gap \{run.training_loss_gap()}",
  )
  println(
    "  statistics frozen: parameter gap \{run.frozen_gap()}, loss gap \{run.frozen_loss_gap()}",
  )
  println("  frozen is the exact step; live is not")
}

///|
/// A two-layer MLP whose parameters are all checked against finite differences
/// of its own loss.
test "every parameter tensor of a Sequential matches its finite difference" {
  let model = @nn.Sequential::new([
    @nn.Linear::new(3, 4, seed=700),
    @nn.ReLU::new(),
    @nn.Linear::new(4, 2, seed=701),
  ])
  let m : &@nn.Module = model
  let x = @tensor.randn([5, 3], seed=702)
  let y = @tensor.Tensor::from_data(
    [0.0, 1.0, 0.0, 1.0, 1.0],
    [5],
    dtype=@core.DType::I32,
  )
  let rows = check_module(m, () => @ops.cross_entropy(m.forward(x), y))
  inspect(rows.length(), content="4")
  for row in rows {
    inspect(row.ok(), content="true")
  }
  // The names carry the tensor index and shape, which is what a caller needs to
  // find the branch that drifted.
  inspect(rows[0].name(), content="param 0 [4, 3]")
  inspect(rows[1].name(), content="param 1 [4]")
  inspect(rows[2].name(), content="param 2 [2, 4]")
  inspect(rows[3].name(), content="param 3 [2]")
}

///|
/// The check has to leave the module as it found it: `backward` writes `grad`,
/// and a caller that runs the check mid-training would otherwise resume with
/// stale gradients pointing at perturbed values.
test "gradients are cleared after the check" {
  let model = @nn.Sequential::new([@nn.Linear::new(2, 2, seed=703)])
  let m : &@nn.Module = model
  let x = @tensor.randn([3, 2], seed=704)
  let y = @tensor.Tensor::from_data(
    [0.0, 1.0, 0.0],
    [3],
    dtype=@core.DType::I32,
  )
  ignore(check_module(m, () => @ops.cross_entropy(m.forward(x), y)))
  for p in m.parameters() {
    inspect(p.grad is None, content="true")
  }
}

///|
/// The comparison has to be able to fail. Zero tolerance is the smallest input
/// that makes a correct module fail: f32 rounding alone exceeds it, so a table
/// that still reports success would mean the numeric side never ran.
test "a tolerance nothing can meet is reported as a failure" {
  let model = @nn.Sequential::new([@nn.Linear::new(2, 2, seed=705)])
  let m : &@nn.Module = model
  let x = @tensor.Tensor::from_data([1.0, 2.0, 0.5, -1.0], [2, 2])
  let y = @tensor.Tensor::from_data([0.0, 1.0], [2], dtype=@core.DType::I32)
  let rows = check_module(
    m,
    () => @ops.cross_entropy(m.forward(x), y),
    atol=0.0,
    rtol=0.0,
  )
  let mut any_failed = false
  for row in rows {
    if !row.ok() {
      any_failed = true
    }
  }
  inspect(any_failed, content="true")
}

///|
/// Degenerate inputs are refused rather than producing an empty, passing table.
test "a module without parameters or a non-scalar loss is refused" {
  let empty = @nn.Sequential::new([])
  let e : &@nn.Module = empty
  let mut raised = false
  ignore(check_module(e, () => @tensor.zeros([1]))) catch {
    _ => raised = true
  }
  inspect(raised, content="true")

  let model = @nn.Sequential::new([@nn.Linear::new(2, 2, seed=708)])
  let m : &@nn.Module = model
  let x = @tensor.randn([3, 2], seed=709)
  let mut raised2 = false
  ignore(check_module(m, () => m.forward(x))) catch {
    _ => raised2 = true
  }
  inspect(raised2, content="true")
}

///|
/// The convolutional path end to end: `Conv2d` keeps its weights as `[out, in,
/// kh, kw]` and `Linear` keeps `[out, in]`, so a module that mixes them is where a
/// transpose goes missing. The finite difference is what confirms the layout the
/// forward actually used.
test "a small CNN's parameters match finite differences" {
  let model = @nn.Sequential::new([
    @nn.Conv2d::new(1, 2, 3, padding=1, seed=730),
    @nn.ReLU::new(),
    @nn.MaxPool2d::new(2),
    @nn.Flatten::new(),
    @nn.Linear::new(8, 3, seed=731),
  ])
  let m : &@nn.Module = model
  let x = @tensor.randn([2, 1, 4, 4], seed=732)
  let y = @tensor.Tensor::from_data([0.0, 2.0], [2], dtype=@core.DType::I32)
  let rows = check_module(
    m,
    () => @ops.cross_entropy(m.forward(x), y),
    atol=5.0e-2,
    rtol=5.0e-2,
  )
  // Conv weight, conv bias, linear weight, linear bias.
  inspect(rows.length(), content="4")
  for row in rows {
    inspect(row.ok(), content="true")
  }
}

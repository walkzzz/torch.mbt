///|
/// The smallest program that touches every layer of the stack, in the order
/// `docs/usage.md` presents them.
///
/// This exists so the guide cannot rot: each stage below is what the doc shows,
/// and the test asserts the number the doc prints. Stages are deliberately tiny
/// and independent -- a reader can stop after stage 2 and still have a working
/// autograd example.
pub struct QuickstartReport {
  tensor_sum : Double
  dz_dx : Double
  loss_before : Double
  loss_after : Double
  graph_matches_eager : Bool
  bundle_identical : Bool
  bundle_length : Int32
}

///|
pub fn quickstart() -> QuickstartReport raise @core.TorchError {
  // Stage 1: a tensor is data plus shape plus dtype plus device.
  let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let tensor_sum = @ops.sum(a).data[0]
  // Stage 2: reverse-mode autodiff. y = x*x, dy/dx = 2x = 6 at x = 3.
  let x = @tensor.scalar(3.0, requires_grad=true)
  let y = @ops.mul(x, x)
  y.backward()
  let dz_dx = match x.grad {
    Some(g) => g[0]
    None => 0.0
  }
  // Stage 3: two layers, a loss and one optimizer step.
  let first = @nn.Linear::new(2, 2, seed=1)
  let second = @nn.Linear::new(2, 1, seed=2)
  let stack = @nn.Sequential::new([
    (first : &@nn.Module),
    (@nn.ReLU::new() : &@nn.Module),
    (second : &@nn.Module),
  ])
  let input = @tensor.Tensor::from_data([0.5, -1.0, 1.5, 0.25], [2, 2])
  let target = @tensor.Tensor::from_data([1.0, 0.0], [2, 1])
  let opt = @optim.SGD::new(stack.params(), 0.1)
  let loss_before = @ops.mse_loss(stack.apply(input), target).data[0]
  let loss = @ops.mse_loss(stack.apply(input), target)
  opt.zero_grad()
  loss.backward()
  opt.step()
  let loss_after = @ops.mse_loss(stack.apply(input), target).data[0]
  // Stage 4: the same stack as a graph, checked against the eager path.
  let graph = mlp_graph(2, 2, 2, 1)
  let shapes = mlp_graph_input_shapes(2, 2, 2, 1)
  let w1 = first.weight().transpose(0, 1)
  let b1 = match first.bias_tensor() {
    Some(t) => t
    None => @tensor.zeros([2])
  }
  let w2 = second.weight().transpose(0, 1)
  let b2 = match second.bias_tensor() {
    Some(t) => t
    None => @tensor.zeros([1])
  }
  // Slot 0 is the data input; slots 1..4 are the two linear layers' parameters.
  let model = @ir.Model::new(
    graph,
    input_shapes=shapes,
    weight_slots=[1, 2, 3, 4],
    weights=[w1, b1, w2, b2],
  )
  let from_graph = model.forward([input])[0]
  let from_eager = stack.apply(input)
  let mut graph_matches_eager = true
  for i, v in from_eager.data {
    if (v - from_graph.data[i]).abs() > 1.0e-6 {
      graph_matches_eager = false
    }
  }
  // Stage 5: the graph and its weights leave as one document and come back.
  let text = model.to_json_string()
  let served = @ir.model_from_json_string(text)
  let again = served.forward([input])[0]
  let mut bundle_identical = true
  for i, v in from_graph.data {
    if v != again.data[i] {
      bundle_identical = false
    }
  }
  {
    tensor_sum,
    dz_dx,
    loss_before,
    loss_after,
    graph_matches_eager,
    bundle_identical,
    bundle_length: text.length(),
  }
}

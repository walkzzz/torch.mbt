///|
test "probe s188 control with SGD" {
  let model = @nn.Linear::new(2, 1, seed=188)
  let m : &@nn.Module = model
  let xs = @tensor.Tensor::from_data([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [
    4, 2,
  ])
  let ys = @tensor.Tensor::from_data([0.0, 0.0, 0.0, 0.0], [4, 1])
  let sgd = @optim.SGD::new(m.parameters(), 0.5)
  let opt : &@optim.Optimizer = sgd
  let before = m.parameters()[0].data[0]
  ignore(fit(m, opt, xs, ys, epochs=2, batch_size=4))
  let after = m.parameters()[0].data[0]
  let g = match m.parameters()[0].grad {
    Some(g) => g[0]
    None => -999.0
  }
  println("s188 control before=\{before} after=\{after} grad0=\{g}")
}

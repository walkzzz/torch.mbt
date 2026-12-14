///|
/// The demo MLP expressed as an IR graph: `linear -> relu -> linear`.
///
/// The graph takes five inputs, in this order: `x [batch, in]`, `w1 [in, hidden]`,
/// `b1 [hidden]`, `w2 [hidden, out]`, `b2 [out]`. Parameters enter as graph inputs
/// rather than baked-in constants, so one graph can be re-run after every training
/// step without rebuilding it — which is also how a real deployment would feed
/// freshly loaded weights.
///
/// `nn.Linear` stores `[out, in]`; `ir`'s `Linear` follows `ops.linear`
/// (`matmul(x, w) + b`), so the caller passes `weight().transpose(0, 1)`.
pub fn mlp_graph(
  batch : Int32,
  in_features : Int32,
  hidden : Int32,
  out_features : Int32,
) -> @ir.Graph raise @core.TorchError {
  ignore(in_features) // shapes below carry it
  let g = @ir.Graph::new(5)
  let first = g.add_node(@ir.Linear, [0, 1, 2], [batch, hidden])
  let act = g.add_node(@ir.Relu, [first], [batch, hidden])
  let second = g.add_node(@ir.Linear, [act, 3, 4], [batch, out_features])
  ignore(g.set_outputs([second]))
  g
}

///|
/// Shapes to hand to `Graph::verify` for `mlp_graph`'s five inputs.
pub fn mlp_graph_input_shapes(
  batch : Int32,
  in_features : Int32,
  hidden : Int32,
  out_features : Int32,
) -> Array[Array[Int32]] {
  [
    [batch, in_features],
    [in_features, hidden],
    [hidden],
    [hidden, out_features],
    [out_features],
  ]
}

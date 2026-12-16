///|
/// Returns a copy of the graph whose declared shapes are recomputed for a new set
/// of input shapes, typically a different batch size.
///
/// Only the declared `shape` fields change: operator, operands and `attrs` are
/// copied verbatim, so a `reshape` whose target is baked into `attrs` keeps that
/// target — and if the new inputs no longer hold the same number of elements,
/// inference rejects the retarget rather than producing a graph that copies the
/// wrong amount of data.
///
/// The receiver is left untouched, so one compiled graph can serve many batch
/// sizes as long as their shapes are known.
pub fn Graph::retarget(
  self : Graph,
  input_shapes : Array[Array[Int32]],
) -> Graph raise @core.TorchError {
  let inferred = self.infer_shapes(input_shapes)
  let out = Graph::new(self.input_count)
  for n in self.nodes {
    ignore(
      out.add_node(n.op, n.inputs, inferred[n.id], attrs=n.attrs, text=n.text),
    )
  }
  ignore(out.set_outputs(self.outputs))
  out
}

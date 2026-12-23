///|
/// One node of the vendor-neutral graph IR.
pub struct Node {
  id : Int32
  op : OpKind
  inputs : Array[Int32]
  shape : Array[Int32]
  attrs : Array[Double]
  text : String
}

///|
/// A directed acyclic graph of `Node`s. Values produced by node `i` are addressed
/// by the integer `i`; external inputs occupy the first `input_count` value slots
/// and are addressed by their parameter index.
pub struct Graph {
  nodes : Array[Node]
  input_count : Int32
  outputs : Array[Int32]
}

///|
pub fn Graph::new(input_count : Int32) -> Graph raise @core.TorchError {
  if input_count <= 0 {
    raise @core.InvalidArgument("graph requires at least one input")
  }
  { nodes: [], input_count, outputs: [], }
}

///|
pub fn Graph::input_count(self : Graph) -> Int32 {
  self.input_count
}

///|
pub fn Graph::size(self : Graph) -> Int32 {
  self.nodes.length()
}

///|
pub fn Graph::nodes(self : Graph) -> Array[Node] {
  self.nodes
}

///|
/// Looks a node up by its value id. Node ids start after the graph inputs, so a
/// graph with `k` inputs has its first node at `k` — indexing `nodes` by the raw
/// id would read the wrong entry for every graph with more than one input.
pub fn Graph::node(self : Graph, id : Int32) -> Node raise @core.TorchError {
  let offset = id - self.input_count
  if offset < 0 || offset >= self.nodes.length() {
    raise @core.IndexOutOfBounds("graph node \{id} does not exist")
  }
  self.nodes[offset]
}

///|
pub fn Graph::outputs(self : Graph) -> Array[Int32] {
  self.outputs
}

///|
/// Appends a node. Value ids `0 .. input_count - 1` refer to graph inputs, ids
/// `input_count + i` refer to the output of node `i`.
pub fn Graph::add_node(
  self : Graph,
  op : OpKind,
  inputs : Array[Int32],
  shape : Array[Int32],
  attrs~ : Array[Double] = [],
  text~ : String = "",
) -> Int32 raise @core.TorchError {
  if inputs.length() != op.arity() {
    raise @core.InvalidArgument(
      "op \{op.to_str()} expects \{op.arity()} inputs, got \{inputs.length()}",
    )
  }
  let limit = self.input_count + self.nodes.length()
  for idx in inputs {
    if idx < 0 || idx >= limit {
      raise @core.IndexOutOfBounds("node input \{idx} is not yet defined")
    }
  }
  for d in shape {
    if d < 0 {
      raise @core.InvalidArgument("negative dimension in node shape")
    }
  }
  // A node whose shape cannot be indexed is not a node any backend can run, and a
  // document is something people store and ship: refuse it while the caller still
  // holds the offending shape, not later from inside a tensor constructor.
  ignore(@core.numel(shape))
  let id = self.input_count + self.nodes.length()
  self.nodes.push({ id, op, inputs, shape, attrs, text, })
  id
}

///|
/// The symbolic attribute, if any. Only `einsum` uses one today; every other
/// operator carries its parameters as numbers in `attrs`.
pub fn Node::text(self : Node) -> String {
  self.text
}

///|
pub fn Graph::set_outputs(
  self : Graph,
  outputs : Array[Int32],
) -> Unit raise @core.TorchError {
  let limit = self.input_count + self.nodes.length()
  for idx in outputs {
    if idx < 0 || idx >= limit {
      raise @core.IndexOutOfBounds("graph output \{idx} is not defined")
    }
  }
  self.outputs.clear()
  for idx in outputs {
    self.outputs.push(idx)
  }
}

///|
/// Deterministic topological order, which is also definition order.
pub fn Graph::topological_order(self : Graph) -> Array[Int32] {
  let order : Array[Int32] = []
  for n in self.nodes {
    order.push(n.id)
  }
  order
}

///|
/// Number of edges between nodes, useful as a plan complexity metric.
pub fn Graph::edge_count(self : Graph) -> Int32 {
  let mut count = 0
  for n in self.nodes {
    count = count + n.inputs.length()
  }
  count
}

///|
pub fn Graph::describe(self : Graph) -> String {
  let buf = StringBuilder()
  buf.write_string(
    "Graph(inputs=\{self.input_count}, nodes=\{self.nodes.length()})\n",
  )
  for n in self.nodes {
    let mut input_text = ""
    for i, v in n.inputs {
      if i > 0 {
        input_text = input_text + ", "
      }
      input_text = input_text + v.to_string()
    }
    buf.write_string(
      "  %\{n.id} = \{n.op.to_str()}(\{input_text}) : \{@core.shape_to_str(n.shape)}\n",
    )
  }
  buf.to_string()
}

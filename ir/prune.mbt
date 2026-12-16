///|
/// Drops every node that no graph output depends on.
///
/// A graph accumulates nodes for anything the builder evaluated, and a caller
/// that only wants an intermediate value (`set_outputs` on a hidden activation,
/// or inference done from a graph that also carries a loss branch) leaves the
/// rest dead. Those nodes still occupy a plan slot, still get dispatched, and
/// still make the planner consider backends for work nobody reads. `prune`
/// returns a graph with the same `input_count` holding only the nodes reachable
/// from the outputs, renumbered so ids stay contiguous from `input_count` on.
///
/// The original graph is left untouched, so a builder can keep the full graph
/// and prune a view for planning. An empty `outputs` list means "last node is
/// the output", matching how `execute` reads it; if every node is live the
/// result is an equivalent graph, not necessarily the same allocation.
pub fn Graph::prune(self : Graph) -> Graph raise @core.TorchError {
  let n = self.nodes.length()
  let input_count = self.input_count
  let keep : Array[Bool] = Array::make(n, false)
  // Roots are the value ids the outputs name; an empty list means the last node.
  let stack : Array[Int32] = []
  if self.outputs.length() == 0 {
    if n > 0 {
      keep[n - 1] = true
      stack.push(n - 1)
    }
  } else {
    for id in self.outputs {
      if id >= input_count {
        let pos = (id - input_count).to_int()
        if pos >= 0 && pos < n && !keep[pos] {
          keep[pos] = true
          stack.push(pos)
        }
      }
    }
  }
  while stack.length() > 0 {
    let pos = stack.pop().unwrap()
    for src in self.nodes[pos].inputs {
      if src >= input_count {
        let parent = (src - input_count).to_int()
        if parent >= 0 && parent < n && !keep[parent] {
          keep[parent] = true
          stack.push(parent)
        }
      }
    }
  }
  // Positions are in definition order, so one ascending pass keeps the result
  // topologically sorted and fills the remap table before any node reads it.
  let remap : Array[Int32] = Array::make(n, -1)
  let out = Graph::new(input_count)
  for pos, node in self.nodes {
    if !keep[pos] {
      continue
    }
    let remapped : Array[Int32] = []
    for src in node.inputs {
      if src >= input_count {
        remapped.push(remap[(src - input_count).to_int()])
      } else {
        remapped.push(src)
      }
    }
    let id = out.add_node(
      node.op,
      remapped,
      node.shape,
      attrs=node.attrs,
      text=node.text,
    )
    remap[pos] = id
  }
  if self.outputs.length() > 0 {
    let new_outputs : Array[Int32] = []
    for id in self.outputs {
      if id >= input_count {
        new_outputs.push(remap[(id - input_count).to_int()])
      } else {
        new_outputs.push(id)
      }
    }
    out.set_outputs(new_outputs)
  }
  out
}

///|
/// Number of nodes a prune would drop, i.e. `size() - prune().size()`. Counted
/// without building the new graph, so callers can decide cheaply.
pub fn Graph::dead_node_count(self : Graph) -> Int32 {
  let n = self.nodes.length()
  let input_count = self.input_count
  let keep : Array[Bool] = Array::make(n, false)
  let stack : Array[Int32] = []
  if self.outputs.length() == 0 {
    if n > 0 {
      keep[n - 1] = true
      stack.push(n - 1)
    }
  } else {
    for id in self.outputs {
      if id >= input_count {
        let pos = (id - input_count).to_int()
        if pos >= 0 && pos < n && !keep[pos] {
          keep[pos] = true
          stack.push(pos)
        }
      }
    }
  }
  let mut live = 0
  while stack.length() > 0 {
    let pos = stack.pop().unwrap()
    live = live + 1
    for src in self.nodes[pos].inputs {
      if src >= input_count {
        let parent = (src - input_count).to_int()
        if parent >= 0 && parent < n && !keep[parent] {
          keep[parent] = true
          stack.push(parent)
        }
      }
    }
  }
  n - live
}

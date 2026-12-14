///|
/// A maximal run of consecutive nodes assigned to the same backend.
pub struct Segment {
  backend : String
  nodes : Array[Int32]
}

///|
pub fn Segment::backend(self : Segment) -> String {
  self.backend
}

///|
pub fn Segment::nodes(self : Segment) -> Array[Int32] {
  self.nodes
}

///|
pub fn Segment::size(self : Segment) -> Int32 {
  self.nodes.length()
}

///|
/// Backend assignment plus the cost model of the resulting schedule.
pub struct ExecPlan {
  backend_of : Array[String]
  node_ids : Array[Int32]
  segments : Array[Segment]
  boundary_copies : Int32
  total_cost : Double
}

///|
/// Backend chosen for `node_id`.
///
/// Node ids are offset by the graph's input slots (`input_count + position`), so
/// the assignment is looked up through the id list rather than indexing the array
/// directly — otherwise a graph with inputs would return its neighbour's backend.
pub fn ExecPlan::backend_of(
  self : ExecPlan,
  node_id : Int32,
) -> String raise @core.TorchError {
  for i, id in self.node_ids {
    if id == node_id {
      return self.backend_of[i]
    }
  }
  raise @core.IndexOutOfBounds("plan has no assignment for node \{node_id}")
}

///|
pub fn ExecPlan::segments(self : ExecPlan) -> Array[Segment] {
  self.segments
}

///|
pub fn ExecPlan::boundary_copies(self : ExecPlan) -> Int32 {
  self.boundary_copies
}

///|
pub fn ExecPlan::total_cost(self : ExecPlan) -> Double {
  self.total_cost
}

///|
/// Greedy assignment: every node goes to the cheapest backend that supports it.
/// Consecutive nodes on the same backend form a segment; every backend switch
/// requires copying the boundary tensor between devices.
pub fn plan(
  graph : Graph,
  backends : Array[&Backend],
) -> ExecPlan raise @core.TorchError {
  plan_with(graph, backends, switch_cost=0.0)
}

///|
/// Plans with an explicit cross-backend transfer cost.
///
/// Assignment is a shortest path over `node x backend` states: staying on a
/// backend costs that backend's estimate for the node, switching adds
/// `switch_cost` once. With `switch_cost = 0` every node takes its cheapest
/// backend independently, which is what `plan` does; with a positive cost the
/// planner will accept a slightly slower kernel to avoid a boundary, which is
/// the trade a real device boundary actually makes.
///
/// The DP is `O(nodes * backends^2)`, and ties resolve to the earlier backend in
/// the list so the result is deterministic.
pub fn plan_with(
  graph : Graph,
  backends : Array[&Backend],
  switch_cost~ : Double = 0.0,
) -> ExecPlan raise @core.TorchError {
  if backends.length() == 0 {
    raise @core.InvalidArgument("planning requires at least one backend")
  }
  if switch_cost < 0.0 {
    raise @core.InvalidArgument("switch cost must be non-negative")
  }
  let nodes = graph.nodes()
  let nb = backends.length()
  let nn = nodes.length()
  if nn == 0 {
    // Empty graph: an empty plan is correct and the DP below has no states.
    return {
      backend_of: [],
      node_ids: [],
      segments: [],
      boundary_copies: 0,
      total_cost: 0.0,
    }
  }
  // Per-node kernel cost, or -1 for "this backend cannot run the op".
  let kernel : Array[Double] = Array::make(nn * nb, -1.0)
  for i, n in nodes {
    let mut supported = false
    for j, b in backends {
      if b.supports_op(n.op) {
        supported = true
        kernel[i * nb + j] = b.estimate_cost(n.op, n.shape)
      }
    }
    if !supported {
      raise @core.BackendUnsupported(
        "no backend supports op \{n.op.to_str()} (node \{n.id})",
      )
    }
  }
  // Best cost of ending node `i` on backend `j`, and the predecessor that got
  // there: `prev[i * nb + j]` is the backend chosen for node `i - 1`.
  let best_cost : Array[Double] = Array::make(nn * nb, 0.0)
  let prev : Array[Int32] = Array::make(nn * nb, -1)
  for j in 0..<nb {
    let c = kernel[j]
    best_cost[j] = if c < 0.0 { 1.0e30 } else { c }
  }
  for i in 1..<nn {
    for j in 0..<nb {
      let c = kernel[i * nb + j]
      if c < 0.0 {
        best_cost[i * nb + j] = 1.0e30
        continue
      }
      let mut picked = -1
      let mut picked_cost = 1.0e30
      for p in 0..<nb {
        let prior = best_cost[(i - 1) * nb + p]
        if prior >= 1.0e30 {
          continue
        }
        let moved = if p == j { prior } else { prior + switch_cost }
        if moved < picked_cost {
          picked_cost = moved
          picked = p
        }
      }
      best_cost[i * nb + j] = picked_cost + c
      prev[i * nb + j] = picked
    }
  }
  // Backtrack from the cheapest final state.
  let mut last = -1
  let mut last_cost = 1.0e30
  for j in 0..<nb {
    if best_cost[(nn - 1) * nb + j] < last_cost {
      last_cost = best_cost[(nn - 1) * nb + j]
      last = j
    }
  }
  if last < 0 {
    raise @core.BackendUnsupported("no backend assignment covers the graph")
  }
  let choice : Array[Int32] = Array::make(nn, 0)
  choice[nn - 1] = last
  let mut i = nn - 1
  while i > 0 {
    choice[i - 1] = prev[i * nb + choice[i]]
    i = i - 1
  }
  let assignment : Array[String] = []
  let ids : Array[Int32] = []
  for k in 0..<nn {
    assignment.push(backends[choice[k].to_int()].name())
    ids.push(nodes[k].id)
  }
  let total = last_cost
  let segments : Array[Segment] = []
  let mut transitions = 0
  for i, name in assignment {
    if i == 0 {
      segments.push({ backend: name, nodes: [nodes[i].id], })
    } else if assignment[i - 1] == name {
      segments[segments.length() - 1].nodes.push(nodes[i].id)
    } else {
      transitions = transitions + 1
      segments.push({ backend: name, nodes: [nodes[i].id], })
    }
  }
  {
    backend_of: assignment,
    node_ids: ids,
    segments,
    boundary_copies: transitions,
    total_cost: total,
  }
}

///|
pub fn ExecPlan::describe(self : ExecPlan) -> String {
  let buf = StringBuilder()
  buf.write_string(
    "ExecPlan(segments=\{self.segments.length()}, boundary_copies=\{self.boundary_copies}, cost=\{self.total_cost})\n",
  )
  for i, seg in self.segments {
    let mut ids = ""
    for j, id in seg.nodes {
      if j > 0 {
        ids = ids + ", "
      }
      ids = ids + id.to_string()
    }
    buf.write_string("  [\{i}] \{seg.backend}: %\{ids}\n")
  }
  buf.to_string()
}

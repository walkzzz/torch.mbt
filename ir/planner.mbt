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
  segments : Array[Segment]
  boundary_copies : Int32
  total_cost : Double
}

///|
pub fn ExecPlan::backend_of(
  self : ExecPlan,
  node_id : Int32,
) -> String raise @core.TorchError {
  if node_id < 0 || node_id >= self.backend_of.length() {
    raise @core.IndexOutOfBounds("plan has no assignment for node \{node_id}")
  }
  self.backend_of[node_id]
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
  if backends.length() == 0 {
    raise @core.InvalidArgument("planning requires at least one backend")
  }
  let nodes = graph.nodes()
  let assignment : Array[String] = []
  let mut total = 0.0
  for n in nodes {
    let mut best : String? = None
    let mut best_cost = 0.0
    for b in backends {
      if b.supports_op(n.op) {
        let cost = b.estimate_cost(n.op, n.shape)
        if best is None || cost < best_cost {
          best = Some(b.name())
          best_cost = cost
        }
      }
    }
    match best {
      Some(name) => {
        assignment.push(name)
        total = total + best_cost
      }
      None =>
        raise @core.BackendUnsupported(
          "no backend supports op \{n.op.to_str()} (node \{n.id})",
        )
    }
  }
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

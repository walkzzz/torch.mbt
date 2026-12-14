///|
/// Checks that a plan can actually be executed against `graph` by `backends`.
///
/// `execute_with_plan` runs the same interpreter regardless of the assignment it
/// is handed, which is what makes it useful for measuring schedules, but it also
/// means a stale or hand-built plan would silently "run" nodes on a backend that
/// never claimed them. The audit closes that hole: it walks the assignment and
/// reports every way the plan and the graph disagree.
///
/// Returned strings are human-readable and in discovery order; an empty array
/// means the plan is executable. Problems are collected rather than thrown so a
/// caller can print all of them at once.
pub fn ExecPlan::audit(
  self : ExecPlan,
  graph : Graph,
  backends : Array[&Backend],
) -> Array[String] {
  let problems : Array[String] = []
  let nodes = graph.nodes()
  let n_inputs = graph.input_count()
  let n_nodes = nodes.length()
  let n_assign = self.backend_of.length()
  if n_assign != n_nodes {
    problems.push("plan assigns \{n_assign} nodes, graph has \{n_nodes}")
  }
  if self.node_ids.length() != n_assign {
    problems.push(
      "plan has \{self.node_ids.length()} node ids for \{n_assign} assignments",
    )
  }
  // Every named backend must be one the caller is running with.
  for i, name in self.backend_of {
    let mut known = false
    for b in backends {
      if b.name() == name {
        known = true
      }
    }
    if !known {
      problems.push("assignment #\{i} names unknown backend \"\{name}\"")
    }
  }
  // Every assignment must point at a real node that its backend claims to support.
  for i, id in self.node_ids {
    if id < n_inputs || id >= n_inputs + n_nodes {
      problems.push(
        "assignment #\{i} points at value \{id}, which is not a node",
      )
      continue
    }
    let node = nodes[(id - n_inputs).to_int()]
    if i < n_assign {
      let name = self.backend_of[i]
      for b in backends {
        if b.name() == name && !b.supports_op(node.op) {
          problems.push(
            "node \{id} (\{node.op.to_str()}) is assigned to \"\{name}\", which does not support it",
          )
        }
      }
    }
  }
  // Segments must tile the assignment in order.
  let mut covered = 0
  for seg in self.segments {
    for id in seg.nodes() {
      if covered < self.node_ids.length() && self.node_ids[covered] != id {
        problems.push(
          "segment node \{id} does not match assignment position \{covered}",
        )
      }
      covered = covered + 1
    }
  }
  if covered != self.node_ids.length() {
    problems.push(
      "segments cover \{covered} nodes, assignment has \{self.node_ids.length()}",
    )
  }
  if self.segments.length() > 0 &&
    self.boundary_copies != self.segments.length() - 1 {
    problems.push(
      "plan claims \{self.boundary_copies} boundary copies for \{self.segments.length()} segments",
    )
  }
  problems
}

///|
/// `true` when `audit` finds nothing wrong.
pub fn ExecPlan::is_executable(
  self : ExecPlan,
  graph : Graph,
  backends : Array[&Backend],
) -> Bool {
  self.audit(graph, backends).length() == 0
}

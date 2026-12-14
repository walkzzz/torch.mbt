///|
/// Result of running a graph through an `ExecPlan`.
pub struct PlannedRun {
  outputs : Array[@tensor.Tensor]
  transfers : Int32
  tensors_copied : Int32
}

///|
pub fn PlannedRun::outputs(self : PlannedRun) -> Array[@tensor.Tensor] {
  self.outputs
}

///|
/// Number of backend switches the run actually performed.
pub fn PlannedRun::transfers(self : PlannedRun) -> Int32 {
  self.transfers
}

///|
/// Number of values materialized at segment boundaries. One transfer can move
/// several values when the next segment reads more than one earlier result.
pub fn PlannedRun::tensors_copied(self : PlannedRun) -> Int32 {
  self.tensors_copied
}

///|
pub fn PlannedRun::describe(self : PlannedRun) -> String {
  "PlannedRun(outputs=\{self.outputs.length()}, transfers=\{self.transfers}, tensors_copied=\{self.tensors_copied})"
}

///|
/// Executes `graph` segment by segment following `plan`.
///
/// The node arithmetic is the same interpreter `execute` uses, so results are
/// numerically identical; what the plan changes is the schedule: every segment
/// boundary materializes the values the next backend consumes into fresh
/// buffers, which is how a real device transfer would appear. `transfers` must
/// match `plan.boundary_copies()`; a mismatch means the plan and the graph
/// disagree about node count or order.
pub fn execute_with_plan(
  graph : Graph,
  inputs : Array[@tensor.Tensor],
  plan : ExecPlan,
  dtype~ : @core.DType = @core.F32,
) -> PlannedRun raise @core.TorchError {
  let n_inputs = graph.input_count()
  if inputs.length() != n_inputs {
    raise @core.InvalidArgument(
      "graph expects \{n_inputs} inputs, got \{inputs.length()}",
    )
  }
  let nodes = graph.nodes()
  let nn = nodes.length()
  if plan.backend_of.length() != nn {
    raise @core.InvalidArgument(
      "plan covers \{plan.backend_of.length()} nodes, graph has \{nn}",
    )
  }
  let segments = plan.segments()
  // Segments must be contiguous and cover the nodes in creation order.
  let mut covered = 0
  for seg in segments {
    for id in seg.nodes() {
      if id != n_inputs + covered {
        raise @core.InvalidArgument(
          "plan segment does not cover node \{n_inputs + covered} in order",
        )
      }
      covered = covered + 1
    }
  }
  if covered != nn {
    raise @core.InvalidArgument(
      "plan segments cover \{covered} nodes, graph has \{nn}",
    )
  }
  let values : Array[@tensor.Tensor] = []
  for t in inputs {
    values.push(cast_to(t, dtype))
  }
  let mut transfers = 0
  let mut copied = 0
  for k, seg in segments {
    let ids = seg.nodes()
    if ids.length() == 0 {
      continue
    }
    if k > 0 {
      transfers = transfers + 1
      let needed : Array[Int32] = []
      for id in ids {
        let node = nodes[(id - n_inputs).to_int()]
        for src in node.inputs {
          // Graph inputs already live on every backend; only results of earlier segments move.
          if src >= n_inputs && src < ids[0] {
            let mut seen = false
            for s in needed {
              if s == src {
                seen = true
              }
            }
            if !seen {
              needed.push(src)
            }
          }
        }
      }
      for src in needed {
        values[src.to_int()] = clone_tensor(values[src.to_int()])
        copied = copied + 1
      }
    }
    for id in ids {
      let node = nodes[(id - n_inputs).to_int()]
      let args : Array[@tensor.Tensor] = []
      for idx in node.inputs {
        args.push(values[idx.to_int()])
      }
      let raw = eval_node(node, args)
      values.push(cast_to(raw, dtype))
    }
  }
  let outs : Array[@tensor.Tensor] = []
  let outputs = graph.outputs()
  if outputs.length() == 0 {
    outs.push(values[values.length() - 1])
  } else {
    for id in outputs {
      outs.push(values[id.to_int()])
    }
  }
  { outputs: outs, transfers, tensors_copied: copied, }
}

///|
fn clone_tensor(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  let data : Array[Double] = []
  for v in t.data {
    data.push(v)
  }
  @tensor.Tensor::from_buffer(data, t.shape, dtype=t.dtype, device=t.device)
}

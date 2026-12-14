///|
/// What one segment of a planned run actually did.
pub struct RunSegment {
  backend : String
  nodes : Int32
  elements : Int32
  copied_elements : Int32
}

///|
pub fn RunSegment::backend(self : RunSegment) -> String {
  self.backend
}

///|
pub fn RunSegment::nodes(self : RunSegment) -> Int32 {
  self.nodes
}

///|
/// Output elements produced by this segment.
pub fn RunSegment::elements(self : RunSegment) -> Int32 {
  self.elements
}

///|
/// Elements materialized at this segment's entry boundary.
pub fn RunSegment::copied_elements(self : RunSegment) -> Int32 {
  self.copied_elements
}

///|
/// Result of running a graph through an `ExecPlan`.
pub struct PlannedRun {
  outputs : Array[@tensor.Tensor]
  transfers : Int32
  tensors_copied : Int32
  segments : Array[RunSegment]
  copied_elements : Int32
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
/// Per-segment records, in plan order.
pub fn PlannedRun::segments(self : PlannedRun) -> Array[RunSegment] {
  self.segments
}

///|
/// Total elements materialized at all boundaries.
pub fn PlannedRun::copied_elements(self : PlannedRun) -> Int32 {
  self.copied_elements
}

///|
pub fn PlannedRun::describe(self : PlannedRun) -> String {
  "PlannedRun(outputs=\{self.outputs.length()}, transfers=\{self.transfers}, tensors_copied=\{self.tensors_copied}, copied_elements=\{self.copied_elements})"
}

///|
pub fn PlannedRun::describe_segments(self : PlannedRun) -> String {
  let buf = StringBuilder()
  buf.write_string("PlannedRun segments (\{self.segments.length()}):\n")
  for i, seg in self.segments {
    buf.write_string(
      "  [\{i}] \{seg.backend}: \{seg.nodes} nodes, \{seg.elements} elements, \{seg.copied_elements} copied\n",
    )
  }
  buf.to_string()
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
  let mut copied_elements = 0
  let recorded : Array[RunSegment] = []
  for k, seg in segments {
    let ids = seg.nodes()
    if ids.length() == 0 {
      continue
    }
    let mut seg_copied_elements = 0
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
        let moved = values[src.to_int()]
        values[src.to_int()] = clone_tensor(moved)
        copied = copied + 1
        let moved_elements = @core.numel(moved.shape)
        copied_elements = copied_elements + moved_elements
        seg_copied_elements = seg_copied_elements + moved_elements
      }
    }
    let mut seg_elements = 0
    for id in ids {
      let node = nodes[(id - n_inputs).to_int()]
      let args : Array[@tensor.Tensor] = []
      for idx in node.inputs {
        args.push(values[idx.to_int()])
      }
      let raw = eval_node(node, args)
      values.push(cast_to(raw, dtype))
      seg_elements = seg_elements + @core.numel(node.shape)
    }
    recorded.push({
      backend: seg.backend(),
      nodes: ids.length(),
      elements: seg_elements,
      copied_elements: seg_copied_elements,
    })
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
  {
    outputs: outs,
    transfers,
    tensors_copied: copied,
    segments: recorded,
    copied_elements,
  }
}

///|
fn clone_tensor(t : @tensor.Tensor) -> @tensor.Tensor raise @core.TorchError {
  let data : Array[Double] = []
  for v in t.data {
    data.push(v)
  }
  @tensor.Tensor::from_buffer(data, t.shape, dtype=t.dtype, device=t.device)
}

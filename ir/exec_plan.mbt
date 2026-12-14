///|
/// What one segment of a planned run actually did.
pub struct RunSegment {
  backend : String
  nodes : Int32
  elements : Int32
  copied_elements : Int32
  dtype : @core.DType
  elapsed_us : Int64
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
pub fn RunSegment::dtype(self : RunSegment) -> @core.DType {
  self.dtype
}

///|
/// Wall-clock microseconds this segment took. Zero unless the run was timed.
pub fn RunSegment::elapsed_us(self : RunSegment) -> Int64 {
  self.elapsed_us
}

///|
/// Result of running a graph through an `ExecPlan`.
pub struct PlannedRun {
  outputs : Array[@tensor.Tensor]
  transfers : Int32
  tensors_copied : Int32
  segments : Array[RunSegment]
  copied_elements : Int32
  elapsed_us : Int64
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
/// Wall-clock microseconds for the whole planned run, boundary copies included.
/// Zero unless the run was timed.
pub fn PlannedRun::elapsed_us(self : PlannedRun) -> Int64 {
  self.elapsed_us
}

///|
pub fn PlannedRun::describe(self : PlannedRun) -> String {
  "PlannedRun(outputs=\{self.outputs.length()}, transfers=\{self.transfers}, tensors_copied=\{self.tensors_copied}, copied_elements=\{self.copied_elements})"
}

///|
pub fn PlannedRun::describe_segments(self : PlannedRun) -> String {
  let buf = StringBuilder()
  buf.write_string("PlannedRun segments (\{self.segments.length()}):\n")
  let timed = self.elapsed_us > 0L
  for i, seg in self.segments {
    let cost = if timed {
      " \{seg.elapsed_us.to_double() / 1000.0} ms"
    } else {
      ""
    }
    buf.write_string(
      "  [\{i}] \{seg.backend}/\{seg.dtype.to_str()}: \{seg.nodes} nodes, \{seg.elements} elements, \{seg.copied_elements} copied\{cost}\n",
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
///
/// Pass `timed=true` to fill the `elapsed_us` counters. Timing is off by default
/// so the common path does not pay for two clock reads per segment, and the
/// arithmetic is untouched either way: a timed run is bit-identical to an
/// untimed one.
///
/// Pass `strict=true` together with `backends` to audit the plan first: a node
/// assigned to a backend that never claimed its op raises `InvalidArgument`
/// instead of being silently interpreted. Lazy execution stays the default so
/// plan-only experiments do not have to carry the backend list.
pub fn execute_with_plan(
  graph : Graph,
  inputs : Array[@tensor.Tensor],
  plan : ExecPlan,
  dtype~ : @core.DType = @core.F32,
  segment_dtypes~ : Array[@core.DType] = [],
  timed~ : Bool = false,
  strict~ : Bool = false,
  backends~ : Array[&Backend] = [],
) -> PlannedRun raise @core.TorchError {
  let n_inputs = graph.input_count()
  if inputs.length() != n_inputs {
    raise @core.InvalidArgument(
      "graph expects \{n_inputs} inputs, got \{inputs.length()}",
    )
  }
  if strict {
    if backends.length() == 0 {
      raise @core.InvalidArgument(
        "strict execution needs the backend list to audit the plan against",
      )
    }
    let problems = plan.audit(graph, backends)
    if problems.length() > 0 {
      raise @core.InvalidArgument("plan audit failed: \{problems[0]}")
    }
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
  let staged = segment_dtypes.length() > 0
  if staged && segment_dtypes.length() != segments.length() {
    raise @core.InvalidArgument(
      "segment_dtypes has \{segment_dtypes.length()} entries, plan has \{segments.length()} segments",
    )
  }
  let values : Array[@tensor.Tensor] = []
  let entry_dtype = if staged { segment_dtypes[0] } else { dtype }
  for t in inputs {
    values.push(cast_to(t, entry_dtype))
  }
  let mut transfers = 0
  let mut copied = 0
  let mut copied_elements = 0
  let recorded : Array[RunSegment] = []
  let mut run_start : @mbench.Timestamp? = None
  if timed {
    run_start = Some(@mbench.monotonic_clock_start())
  }
  for k, seg in segments {
    let ids = seg.nodes()
    if ids.length() == 0 {
      continue
    }
    let mut seg_start : @mbench.Timestamp? = None
    if timed {
      seg_start = Some(@mbench.monotonic_clock_start())
    }
    let seg_dtype = if staged { segment_dtypes[k] } else { dtype }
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
        values[src.to_int()] = cast_copy(moved, seg_dtype)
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
        // A value produced by an earlier segment may still be at that segment's
        // precision (graph inputs are read as-is on the first segment); the
        // kernel needs this segment's dtype, so convert on read. The cast is a
        // no-op when the dtypes already agree.
        args.push(cast_to(values[idx.to_int()], seg_dtype))
      }
      let raw = eval_node(node, args)
      values.push(cast_to(raw, seg_dtype))
      seg_elements = seg_elements + @core.numel(node.shape)
    }
    recorded.push({
      backend: seg.backend(),
      nodes: ids.length(),
      elements: seg_elements,
      copied_elements: seg_copied_elements,
      dtype: seg_dtype,
      elapsed_us: match seg_start {
        Some(ts) => @mbench.monotonic_clock_end(ts).to_int64()
        None => 0L
      },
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
    elapsed_us: match run_start {
      Some(ts) => @mbench.monotonic_clock_end(ts).to_int64()
      None => 0L
    },
  }
}

///|
/// Materializes a fresh buffer in `dtype`: the copy a device transfer would make,
/// including the rounding when the receiving segment runs at lower precision.
fn cast_copy(
  t : @tensor.Tensor,
  dtype : @core.DType,
) -> @tensor.Tensor raise @core.TorchError {
  let data : Array[Double] = []
  for v in t.data {
    data.push(dtype.cast_value(v))
  }
  @tensor.Tensor::from_buffer(data, t.shape, dtype~, device=t.device)
}

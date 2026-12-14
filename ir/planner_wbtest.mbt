///|
/// Test backend with a flat per-node cost and an optional op filter.
struct ProbeBackend {
  label : String
  cost : Double
  only : Array[OpKind]
  all_ops : Bool
}

///|
fn ProbeBackend::new(
  label : String,
  cost : Double,
  only~ : Array[OpKind] = [],
) -> ProbeBackend {
  { label, cost, only, all_ops: only.length() == 0, }
}

///|
pub impl Backend for ProbeBackend with fn name(self) {
  self.label
}

///|
pub impl Backend for ProbeBackend with fn supports_op(self, op) {
  if self.all_ops {
    return true
  }
  let mut found = false
  for candidate in self.only {
    if candidate == op {
      found = true
    }
  }
  found
}

///|
pub impl Backend for ProbeBackend with fn estimate_cost(self, op, shape) {
  ignore(op)
  ignore(shape)
  self.cost
}

///|
pub impl Backend for ProbeBackend with fn lower(self, graph) {
  ignore(self)
  "probe(\{graph.size()} nodes)"
}

///|
/// relu -> add -> relu -> add
fn small_graph() -> Graph raise @core.TorchError {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  let b = g.add_node(Add, [a, 0], [2])
  let c = g.add_node(Relu, [b], [2])
  let d = g.add_node(Add, [c, 0], [2])
  g.set_outputs([d])
  g
}

///|
test "greedy planning ignores boundary cost" {
  let g = small_graph()
  let cheap_relu = ProbeBackend::new("relu_fast", 0.1, only=[Relu])
  let flat = ProbeBackend::new("ref", 1.0)
  let backends : Array[&Backend] = [flat, cheap_relu]
  let p = plan(g, backends)
  // Each node takes its cheapest backend, so the plan alternates.
  assert_true(p.segments().length() == 4)
  assert_true(p.boundary_copies() == 3)
  assert_true((p.total_cost() - 2.2).abs() < 1.0e-9)
}

///|
test "switch cost trades a slower kernel for fewer boundaries" {
  let g = small_graph()
  let cheap_relu = ProbeBackend::new("relu_fast", 0.1, only=[Relu])
  let flat = ProbeBackend::new("ref", 1.0)
  let backends : Array[&Backend] = [flat, cheap_relu]
  // 3 transfers at 2.0 each (6.0) outweigh the 1.8 of kernel savings.
  let steady = plan_with(g, backends, switch_cost=2.0)
  assert_true(steady.segments().length() == 1)
  assert_true(steady.boundary_copies() == 0)
  assert_true((steady.total_cost() - 4.0).abs() < 1.0e-9)
  for id in 1..<5 {
    assert_true(steady.backend_of(id) == "ref")
  }
  // A cheap transfer does not simply restore the alternation: the DP finds the
  // one-transfer shape (relu_fast then ref) at 0.1 + 0.5 + 3 * 1.0 = 3.6, which
  // beats both all-ref (4.0) and the 3-transfer alternation (3.7).
  let mixed = plan_with(g, backends, switch_cost=0.5)
  assert_true(mixed.segments().length() == 2)
  assert_true(mixed.boundary_copies() == 1)
  assert_true(mixed.backend_of(1) == "relu_fast")
  assert_true(mixed.backend_of(2) == "ref")
  assert_true((mixed.total_cost() - 3.6).abs() < 1.0e-9)
}

///|
test "planning rejects graphs no backend can run" {
  let g = Graph::new(1)
  let a = g.add_node(Relu, [0], [2])
  let b = g.add_node(Add, [a, 0], [2])
  ignore(g.set_outputs([b]))
  let only_relu = ProbeBackend::new("relu_fast", 0.1, only=[Relu])
  let backends : Array[&Backend] = [only_relu]
  let caught = try {
    let _ = plan(g, backends)
    false
  } catch {
    @core.BackendUnsupported(_) => true
    _ => false
  }
  assert_true(caught)
}

///|
test "empty graphs and invalid costs are handled" {
  let g = Graph::new(1)
  let flat = ProbeBackend::new("ref", 1.0)
  let backends : Array[&Backend] = [flat]
  let p = plan(g, backends)
  assert_true(p.segments().length() == 0)
  assert_true(p.total_cost() == 0.0)
  let negative = try {
    let _ = plan_with(g, backends, switch_cost=-1.0)
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(negative)
}

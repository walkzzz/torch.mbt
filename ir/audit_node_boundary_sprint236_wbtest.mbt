///|
/// S236: `ExecPlan::audit` 的「节点 id 上界」那一格。
///
/// `ir/audit.mbt:45`
///
/// ```text
/// if id < n_inputs || id >= n_inputs + n_nodes
/// ```
///
/// 既有用例（`ir/audit_drift_sprint12_wbtest.mbt:53`）喂的是 `0` 与 `99`：
/// 一头是输入、一头是远远越界。`id == n_inputs + n_nodes`（**恰好一个节点之后**）
/// 从来没有构造过，于是 `>=` 改成 `>` 之后照样通过 —— 与 S230 的
/// `graph.mbt:51/:80/:112`、S234 的容差预算等值线是同一族：
/// 远越界与负号都试过，边界那一格没有。
///
/// `split_graph()` 的输入数是 1、节点是 2（id 1 与 2），所以上界恰好是 **3**。

///|
test "an assignment exactly one past the last node is not a node" {
  let g = split_graph()
  assert_eq(g.input_count(), 1)
  assert_eq(g.size(), 2)
  // 3 == 1 + 2：不是输入、也不是节点。被放过之后会去读 `nodes[2]`，
  // 那是一次越界取址，而不是一条「这个计划跑不了」的诊断。
  let boundary : ExecPlan = {
    backend_of: ["ref", "ref"],
    node_ids: [1, 3],
    segments: [{ backend: "ref", nodes: [1, 3], }],
    boundary_copies: 0,
    total_cost: 0.0,
  }
  let problems = problems_of(boundary, g)
  assert_eq(problems.length(), 1)
  assert_eq(problems[0], "assignment #1 points at value 3, which is not a node")
}

///|
test "the last real node is accepted, so the boundary above is the only one" {
  let g = split_graph()
  // 同一个计划，只把 3 换成 2：必须**没有任何**问题，否则上面那条只是在压
  // 「所有 id 都被拒」，而不是「上界就是上界」。
  let exact : ExecPlan = {
    backend_of: ["ref", "ref"],
    node_ids: [1, 2],
    segments: [{ backend: "ref", nodes: [1, 2], }],
    boundary_copies: 0,
    total_cost: 0.0,
  }
  let problems = problems_of(exact, g)
  assert_eq(problems.length(), 0)
  assert_true(exact.is_executable(g, [audit_ref()]))
}

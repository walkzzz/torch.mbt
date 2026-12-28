///|
/// S232: 四道守卫，喂过的都是「远远越界」的值 —— 边界那一格又漏了。
///
/// `train/confusion.mbt`
///
/// ```text
/// :27   if truth < 0 || truth >= self.classes || predicted < 0 { return 0 }
/// :30   if predicted >= self.classes { return 0 }
/// :202  if truth < 0 || truth >= classes { "target class {truth} outside [0, {classes})" }
/// ```
///
/// 既有用例压的是 `count(-1, 0)`、`count(0, 5)`（classes 只有 2）与目标类 `5` / `-1`
/// （`train/confusion_wbtest.mbt:93`、`train/confusion_guard_sprint44_wbtest.mbt:130/:143`）——
/// 全都是「远远越界」或负号那一侧。把三处 `>=` 改成 `>` 后三条同时存活。
///
/// `:30` 单独看更贵：`predicted == classes` 时 `truth * classes + predicted`
/// 在 `truth == 0` 上恰好等于 `classes`，也就是**第 1 行第 0 列那一格** ——
/// 守卫被绕过后不是崩溃，而是安静地返回另一个格子的数字。
///
/// `train/validate.mbt:139`
///
/// ```text
/// if every <= 1 { "fit_validated needs every > 1 to leave a training split, got {every}" }
/// ```
///
/// 改成 `every < 1` 后仍然存活：`every = 1` 的报告用例从来没有，而 `fit_validated_accum`
/// 的同句（`train/accum_validated.mbt:38`）**有**一条（`accum_validated_guard_sprint45:74`）——
/// 两个入口，一处有判据、一处没有。`every = 0` 更险：守卫被绕过之后
/// `i % every` 直接除零。

///|
fn s232_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    e => e.to_str()
  }
}

///|
test "Confusion::count refuses exactly one past the last class on either axis" {
  let (inputs, targets) = four_rows()
  let model = class0_model()
  let m : &@nn.Module = model
  let table = confusion_matrix(m, inputs, targets, batch_size=4)
  assert_eq(table.classes(), 2)
  // 两侧的「最后一格」仍要读得出来，否则下面两条只是在压「什么都返回 0」。
  assert_eq(table.count(1, 0), 2)
  assert_eq(table.count(1, 1), 0)
  // `truth == classes`：越界的行。
  assert_eq(table.count(2, 0), 0)
  // `predicted == classes`：越界的列。这一条在守卫被绕过后**不会崩**，
  // 它读到的是第 1 行第 0 列（值 2），所以期望的 0 与它不同。
  assert_eq(table.count(0, 2), 0)
  // 两轴同时越界。
  assert_eq(table.count(2, 2), 0)
}

///|
test "confusion_matrix refuses a target of exactly classes, not just far past it" {
  let (inputs, _) = four_rows()
  let model = class0_model()
  let m : &@nn.Module = model
  // 2 == classes：既有的两条用例喂的是 5 与 -1，中间这一格从来没站过。
  let at_class = @tensor.Tensor::from_data(
    [2.0, 0.0, 1.0, 0.0],
    [4],
    dtype=@core.DType::I32,
  )
  assert_eq(
    s232_err(() => ignore(confusion_matrix(m, inputs, at_class))),
    "IndexOutOfBounds: target class 2 outside [0, 2)",
  )
  // 2 之后的 3 仍然报同一个形状的文案（越界值的来源不影响措辞）。
  let just_past = @tensor.Tensor::from_data(
    [3.0, 0.0, 1.0, 0.0],
    [4],
    dtype=@core.DType::I32,
  )
  assert_eq(
    s232_err(() => ignore(confusion_matrix(m, inputs, just_past))),
    "IndexOutOfBounds: target class 3 outside [0, 2)",
  )
}

///|
test "fit_validated refuses every of exactly one and of zero with its own message" {
  let (inputs, targets) = val_dataset(16)
  let model = val_model(17)
  let m : &@nn.Module = model
  let optimizer : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.1)
  // `every = 1` 会让所有行都进验证集、训练集为空，后面的分裂守卫也能拒绝它 ——
  // 但那条文案说的是「分裂留下了 0 行训练」，指向的是数据而不是参数。
  // 这里钉住的是**参数诊断**那一条：`every > 1`。
  let one = s232_err(() => {
    ignore(
      fit_validated(
        m,
        optimizer,
        inputs,
        targets,
        epochs=1,
        every=1,
        batch_size=4,
        seed=1,
      ),
    )
  })
  assert_eq(
    one, "InvalidArgument: fit_validated needs every > 1 to leave a training split, got 1",
  )
  // `every = 0`：守卫被绕过后 `i % every` 会除零，所以这一条同时压「拒绝」与「不崩」。
  let zero = s232_err(() => {
    ignore(
      fit_validated(
        m,
        optimizer,
        inputs,
        targets,
        epochs=1,
        every=0,
        batch_size=4,
        seed=1,
      ),
    )
  })
  assert_eq(
    zero, "InvalidArgument: fit_validated needs every > 1 to leave a training split, got 0",
  )
}

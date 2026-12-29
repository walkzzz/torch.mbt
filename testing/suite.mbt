///|
/// MTorch 的 mtest 外部测试套件（独立模块 `walkzzz/torch.testing`）。
///
/// 为什么单独成模块：`walkzzz/mtest` 目前只能 native 编译（模块级依赖
/// `hongweifei/lua`，自测包又用到 `fs`/`process`），一旦进主模块，
/// `walkzzz/torch` 的 wasm / wasm-gc / js 三个目标会立刻失效。
/// 放在独立模块后，主模块的构建与四目标 CI 门禁完全不受影响；
/// 套件通过 `tools/mtest.mjs` 生成的临时 workspace 联到本地主模块源码。
///
/// 本文件的 `suite_manifest()` 把六个 import 各真实引用一次（否则
/// `unused_package` 警告会在 `--deny-warn` 下变红），同时产出一份
/// 可在 CI 日志里核对的运行时指纹。

///|
/// 套件运行时指纹：一次最小前向 + 一次优化器构造 + mtest 注册表长度。
pub fn suite_manifest() -> String raise @core.TorchError {
  let x = @tensor.ones([2, 2], requires_grad=true)
  let w = @tensor.ones([2, 2], requires_grad=true)
  let y = @ops.matmul(x, w)
  let layer = @nn.Linear::new(2, 2, seed=1)
  let logits = layer.apply(y)
  let opt = @optim.SGD::new([x], 0.1)
  let registry = @mtest.TestRegistry::new()
  let grad_mode = if @core.is_grad_enabled() { "on" } else { "off" }
  "shape=" +
  @core.shape_to_str(logits.shape) +
  " lr=" +
  opt.learning_rate().to_string() +
  " grad=" +
  grad_mode +
  " registered=" +
  registry.len().to_string()
}

///|
test "manifest fingerprint" {
  let manifest = suite_manifest()
  println("[mtest] manifest: " + manifest)
  // 指纹里的每一段都断言：只打印不断言是探针，不是用例（`scripts/check_probe_tests.mjs` 的口径）。
  assert_true(manifest.contains("shape=[2, 2]"))
  assert_true(manifest.contains("lr=0.1"))
  assert_true(manifest.contains("grad=on"))
  assert_true(manifest.contains("registered=0"))
}

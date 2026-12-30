# mtest 外部测试套件

MTorch 除主模块内建的一千多例 `test` 块外，另有一套由 [`walkzzz/mtest`](https://mooncakes.io/docs/walkzzz/mtest)
驱动的**外部测试套件**：独立模块 `testing/`（`walkzzz/torch.testing`），28 条表驱动用例 + 1 条
运行时指纹用例，全部只走公开 API。入口命令只有一条：

```
node tools/mtest.mjs
```

实测输出（0.1.416，本机工具链 `moon 0.1.20261218 / moonc v1.0.0-rc3+59b6157b9`）：

```
[mtest] workspace 成员：
  .
  ./testing
Using cached walkzzz/mtest@0.1.91
[mtest] manifest: shape=[2, 2] lr=0.1 grad=on registered=0
[mtest] total=28 passed=28 failed=0
Total tests: 2, passed: 2, failed: 0.
```

## 1. 为什么是独立模块

`walkzzz/mtest@0.1.91` **目前只能 native 编译**：模块级依赖 `hongweifei/lua`，自测包又用到
`fs` / `process`。主模块 `walkzzz/torch` 的 `moon.mod` 要覆盖 `wasm` / `wasm-gc` / `js` 三个
目标（`vendor/wasm`、`vendor/wasm_gc`、`vendor/js` 与四目标 CI 门禁都依赖它）——把 mtest 并进
主模块，那三个目标会立刻失效。因此：

- 主模块 `moon.mod` **零改动**，不依赖 mtest；
- 套件单独成模块 `testing/`：`moon.mod`（名称 `walkzzz/torch.testing`，`preferred_target = "native"`，
  依赖 `walkzzz/torch@<当前版本>` 与 `walkzzz/mtest@0.1.91`）+ 单文件 `moon.pkg`（import 五个公开包
  与 `walkzzz/mtest`）+ 三个 `.mbt` 文件；
- `tools/mtest.mjs` 每次运行时在仓库根写一个**临时** `moon.work`（成员只有 `.` 与 `./testing`），
  让 `testing/` 的 `walkzzz/torch` 依赖解析到**本地主模块源码**而不是注册表快照；`try/finally`
  保证跑完即删（`--keep` 可保留现场）。`moon.work` 已写进 `.gitignore`——留在仓库里会把整个
  workspace 拉进主目录的 `moon check` / `moon test`，与 CI 口径不一致。

`moon.work` 只有两行成员，mtest 本身仍从注册表解析（`Using cached walkzzz/mtest@0.1.91`），
**不注入任何本地源码或补丁**。只要工具链与 CI 同档（`setup-moonbit` 装 latest），注册表里
0.1.90 的源码可直接编译通过（实测 `moon check --target native` 0 errors）；更早的 `moonc`
（`2026-11-26 rc1`）会把它的旧式 `fn f(self : T)` 方法定义判成 4 处 Error 4021，那是工具链
版本差异，不是套件问题。

## 2. 怎么跑

```
node tools/mtest.mjs          # 跑一遍，退出码 = moon test 的退出码（0 = 全绿）
node tools/mtest.mjs --keep   # 保留临时 moon.work，调试用（用完自行删除）
```

前置：`moon` 在 PATH 上（与 CI 同档工具链）。脚本本身零依赖，只用 Node 内置 `child_process`
/ `fs`，Windows / macOS / Linux 行为一致；临时 workspace 就是仓库根的标准 `moon.work`，
`moon test . --target native` 在 `testing/` 下执行（只跑本套件，不跑 workspace 里 mtest 自己的
几百条自测）。

CI 里对应一个独立作业 `mtest`（`.github/workflows/ci.yml`，`needs: quality`，ubuntu-latest）：
安装工具链 → `moon update` → `testing/` 下 `moon fmt --check` → `node tools/mtest.mjs`。

## 3. 文件清单

| 文件 | 作用 |
| --- | --- |
| `testing/moon.mod` | 独立模块 `walkzzz/torch.testing` 0.1.0，依赖 `walkzzz/torch@<当前版本>`（随 `bump_version.mjs` 自动对齐，`check_release_ready` 的 `testingPin` 核对）+ `walkzzz/mtest@0.1.91` |
| `testing/moon.pkg` | import `walkzzz/torch/{core,nn,ops,optim,tensor}` 与 `walkzzz/mtest`（moon.pkg 没有 test-only 依赖键，六个 import 都要被真实引用，否则 `unused_package` 在 `--deny-warn` 下变红） |
| `testing/suite.mbt` | `suite_manifest()`：一次最小前向 + 优化器构造 + 注册表长度，产出指纹字符串；`test "manifest fingerprint"` 断言指纹四段（shape / lr / grad / registered） |
| `testing/suite_cases_test.mbt` | 28 条 mtest 用例的登记：`register_torch_suite(registry, fixtures)` 串起十组表驱动 `register_*` |
| `testing/suite_test.mbt` | `test "torch mtest suite"`：建注册表 → `run_registry` → 打印 `[mtest] total=… passed=… failed=…` 与逐条 FAIL → `assert_eq(summary.total, 28)`、`assert_eq(summary.failed, 0)` |
| `tools/mtest.mjs` | 跨平台 runner：写临时 `moon.work` → `moon test . --target native` → 删 `moon.work` |

## 4. 28 条用例

| 组 | 条数 | 守的性质 |
| --- | --- | --- |
| 逐元素二元（`ops/elementwise/*`） | 5 | `add` / `add-neg` / `sub` / `mul` / `div` 各一行数据表，形状不变 + 逐位 `assert_close_array` |
| 逐元素一元（`ops/elementwise/*`） | 8 | `abs` / `neg` / `exp` / `log` / `sqrt` / `tanh` / `sigmoid` / `relu`；超越函数期望值取 9 位有效数字，容差 1e-5（f32 量级） |
| `matmul` | 1 | 2×3 × 3×2 的逐位结果与形状 |
| `conv2d` 表 | 3 | 1×1 核；pad=1 的 2×2 全 1 核；stride=2 的 2×2 全 1 核在 4×4 输入上得 `[14, 22, 46, 54]` |
| 归约 | 1 | `sum=10` / `mean=2.5` / `max=4` / `argmax=3`（且 `argmax` dtype 为 I32） |
| `softmax` | 1 | 行和 = 1、单调保序、均匀行 = 1/3 |
| `layer_norm` | 1 | 两行相同输入得 `[-1.341640786, -0.447213595, 0.447213595, 1.341640786]` |
| `batch_norm` | 1 | 六元素输入得 `[-1.3516402, -0.4258201, 3.2774603, 0.6376276, 1.8623724, 1.25]` |
| 自动微分 | 3 | `linear-backward-by-hand`（dx `[5, 9]`、dw `[1, 1, 2, 2]` 手算对上）；`leaf-grad-accumulates`（两次 backward 梯度 `[2,4]→[4,8]`）；`no-grad-blocks-recording` |
| `nn` | 1 | `Linear(seed)` 确定性、`Sequential` 参数计数 = 4、`LayerNorm`、`SoftmaxLayer`（经 `&@nn.Module` 的 `forward`） |
| 优化器表 | 3 | `sgd` / `adam` / `adamw` 同一回归问题各 200 步：末步 loss < 1e-4 且 `w ≈ [2, 2, 2]`（容差 1e-2；AdamW 显式 `weight_decay=0.0`） |

全部用例只调 `@tensor` / `@ops` / `@nn` / `@optim` / `@core` 的公开接口，不碰内部实现；
库侧重构不会让这套测试失效，只会在行为变化时失败。与主模块内建 `test` 块的分工是：
内建块守单点契约（某个函数给出某个值），本套件守**跨入口的性质表**（同一算子多行数据、
conv2d 的 (stride, padding, kernel) 组合表、三个优化器在同一问题上的下降表）。

## 5. 接入时踩过的坑（写给后来的人）

- **mtest 自带 runner，失败不抛异常。** `run_registry` 把失败记进 `RunSummary` 就返回，
  不检查 `summary.failed` 的话，用例全红 `moon test` 也显示通过。`suite_test.mbt` 显式把
  `summary.failed != 0` 映射成 `assert_eq` 失败，并逐条打印 `FAIL <name> :: <message>`。
- **总条数也要钉住。** `assert_eq(summary.total, 28)`：注册函数改坏导致一条都没登记时，
  `failed=0` 照样成立。
- **moon.pkg 没有 test-only 依赖键。** `suite_cases_test.mbt` 是 `*_test.mbt`，但
  `moon.pkg` 的 import 对整包生效；六个 import 只要有一个没被引用就是 `unused_package`
  警告（主模块以 `--deny-warn` 跑）。`suite_manifest()` 把六个包各真实用一次，同时产出
  可写进 CI 日志的指纹。
- **`SoftmaxLayer` 没有 inherent `apply`。** 只有 `Module` trait 的 `forward`；要写成
  `let sm : &@nn.Module = @nn.SoftmaxLayer::new()` 再 `sm.forward(...)`。
- **`if/else` 两支给不同优化器类型会报类型不匹配。** 每支显式标注 `: &@optim.Optimizer`。
- **只打印不断言是探针。** `manifest fingerprint` 最初只有一句 `println`，按
  `scripts/check_probe_tests.mjs` 的口径属于「探针不是用例」；现在指纹四段各有 `assert_true`。
- **`moon fmt --check` 不扫嵌套模块。** 主目录的 `moon fmt --check` 看不见 `testing/`，
  改完 `testing/` 里的文件要在 `testing/` 下单独跑一次。0.1.418 起 CI 的 `mtest` 作业里
  已单列一步 `moon fmt --check`（`working-directory: testing`）。
- **嵌套模块的版本钉会悄悄过期。** `testing/moon.mod` 钉着 `walkzzz/torch@x.y.z`；0.1.417
  发布时它留在 0.1.416（下一版才被发现）。0.1.418 起 `bump_version.mjs` 把它当第五处
  「当前版本」引用一起改，`check_release_ready.mjs` 的 `testingPin` 在两者不一致时判红。

## 6. 与主模块测试门禁的关系

- 主模块 `moon.mod` 不变，`moon check --deny-warn --target {native,wasm,wasm-gc,js}`、
  `moon test --target all [--release]`、覆盖率门、基准门的口径**一律不变**；
- 根目录 `moon test --target native` 实测 1612/1612，通过输出中不含 `torch.testing` 任何用例；
- 套件是「额外一层」，不替代主模块的门禁；它红了说明公开 API 的行为表变了，而不是覆盖率或基准退化。

## 钉与门禁的关系

当前 mtest 钉：`walkzzz/mtest@0.1.91`

`testing/moon.mod` 的 `walkzzz/mtest@x.y.z` 是一个**手动钉**：`bump_version.mjs` 只对齐
`walkzzz/torch@…`。0.1.426 起 `check_release_ready.mjs` 的 `mtestPinProblem()` 把上面这一行
（本文件的「当前 mtest 钉」）、`testing/moon.mod` 的依赖钉、`tools/mtest.mjs` 的 `MTEST_PIN`
常量三方核对：任一处缺失或不一致都判红（`facts.mtestPin`）。`tools/mtest.mjs` 启动时也会先核
自己与 `testing/moon.mod` 这一对，不一致直接退出。

升钉流程仍是同一次提交改三处：先 `node tools/mtest.mjs` 跑一遍确认新版本可用
（`total=28 passed=28`），再把 `testing/moon.mod`、本文件这一行、`tools/mtest.mjs` 的
`MTEST_PIN` 一起改。

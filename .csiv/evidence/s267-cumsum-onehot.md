# S267 · 0.1.422 · ir.OpKind::Cumsum + ir.OpKind::OneHot（G12 第六切片）

- 版本：`0.1.422`（tag `v0.1.422`），线：src，风险档：M
- 缺口来源：`torch.mbt-缺口清单-0.1.414.md` §2 `G12 剩余`（`index_select` 已在 0.1.417 落地；本版收 `cumsum` / `one_hot`，
  `Nonzero` 因需要「属性给上界 + 运行期裁」的新机制留 0.1.423）
- 提交链：`ea7835a`（feat）→ `503601e`（bump）→ `bdb6d7b`（used 行）

## 改了什么

| 文件 | 改动 |
|---|---|
| `ir/op.mbt` | `OpKind` 追加 `Cumsum` / `OneHot`（第 60、61 个）；`to_str` 给 `cumsum` / `one_hot`；两者都归一元组 `=> 1` |
| `ir/serialize.mbt` | `OpKind::parse` 认 `"cumsum"` / `"one_hot"` |
| `ir/shape_infer.mbt` | `Cumsum`：形状恒等，只判轴存在，rank 0 单独拒 `cumsum needs at least one axis`；`OneHot`：输出 = 输入 shape `++ [num_classes]`，`num_classes < 1` 与 `ops.one_hot` 同句拒绝 |
| `ir/exec.mbt` | `Cumsum => @ops.cumsum(args[0], dim=attr_int(attrs, 0, -1.0, "cumsum dim"))`；`OneHot => @ops.one_hot(args[0], num_classes=attr_int(attrs, 0, 1.0, "one_hot num_classes"))` |
| `ir/op_coverage_wbtest.mbt` | 两条新用例：`cumsum`（两轴值、负轴与默认轴、与 eager 逐位、四条拒绝）、`one_hot`（rank 1 与 rank 2、与 eager 逐位、类数三条拒绝、越界与浮点下标两条执行期拒绝） |
| 计数门 | `ir/op_spelling_sprint29_wbtest.mbt`（59 → 61）、`ir/wasm_subset_wbtest.mbt`（`claimed` 50 → 52、`every_op()` 加两条）、`ir/backend_contract_sprint15_wbtest.mbt`（测试名与三条断言：61 / 52 / 9） |
| 文档 | `CHANGELOG.md`（0.1.422 块 + 头部「61 个原语 / 52 个」）、`docs/roadmap.md`（Phase 72 + 头部 0.1.422）、`docs/architecture.md`（四处计数）、`docs/limits.md`（两条计数 + 一条新边界）、`docs/acceptance.md`（59 → 61）、`README.mbt.md`（50 → 52，镜像同步）、`docs/errors.md`（两条） |
| 台账 | `docs/release-tags.md`（used 136 条、next 0.1.423、claimed 清回 `—`） |

## 判据

- `cumsum` 逐轴：`[[1,2,3],[4,5,6]]` 轴 1 → `[[1,3,6],[4,9,15]]`（`(1,1)=9`、`(1,2)=15`）、轴 0 → `[[1,2,3],[5,7,9]]`
  （`(1,0)=5`、`(1,2)=9`）。
- `cumsum` 默认轴：`attrs=[-1.0]` 与**省略属性**两条都与 `attrs=[1.0]` 逐位相同；再与 `@ops.cumsum(x, dim=1)` 逐位相同。
  这条不是「顺便再比一次」：形状恒等意味着轴写反不会改尺寸，只会改值 —— 唯一的判据在值上。
- `cumsum` 拒绝面：rank 0（属性空 / `0.0` 各一条）→ `InvalidArgument: cumsum needs at least one axis`；
  轴 2 对 rank 2 → 含 `out of range for rank 2`；`0.5` → `InvalidArgument: cumsum dim must be an integer, got 0.5`。
- `one_hot` 追加类轴：`[2]` 下标 `[0,2]`、`num_classes=3` → `[2,3]`，`(0,0)=1`、`(1,2)=1`、`(0,1)=0`、`(1,0)=0`；
  `[2,2]` 下标 `[[0,1],[2,0]]` → `[2,2,3]`，扁平下标 `0`/`8`/`9`/`10` 四格手算值；与 `@ops.one_hot` 逐位相同。
- `one_hot` 拒绝面：`num_classes = 0` / `-1` → `InvalidArgument: one_hot needs a positive num_classes, got …`；
  `2.5` → 含 `num_classes must be an integer`；下标 `3` 在 `num_classes=3` 下 → **执行期** `IndexOutOfBounds`；
  F32 下标张量 → **执行期** `DTypeMismatch`。后两条是这一版的重点：形状推断看不到下标**值**，
  把它放进形状规则会得到「装文档时拒、跑起来不拒」的两套口径。
- 词汇表与子集：`OpKind` 61、wasm 声明 52、排除 9；拼写测试遍历 61 条（无重复、只含 `a-z0-9_`、`parse` 往返一致）。

## 开发期

- **无自然 RED**（纯追加，属「先绿后破坏」形态）。四轮修正，全部是判据/工具口径问题，不是实现错：
  ① `Tensor` 没有 `get3`，`[2,2,3]` 的四格改用扁平下标 `data[0]/[8]/[9]/[10]`；
  ② `msg_of(...)` 返回的是 `e.to_str()`，带错误种类前缀（`InvalidArgument: …`），四条 `assert_eq` 的期望值补前缀；
  ③ `moon check --deny-warn` 首轮干净，但 `--target native` 需要单独跑一次（本仓 `preferred_target = wasm`）；
  ④ `moon fmt` 之后破坏脚本的锚点要按格式化后的文本取（`exec.mbt` 的两行折成四行）。
- 设计取舍在写代码前就定死，理由是「谁决定的形状」：`cumsum` 与 `one_hot` 都没有第二个操作数，轴与类数只能走属性；
  `Nonzero` 的输出宽度等于非零个数，那是**数据**决定的形状，属性给不了 —— 所以它不能和这两个算子共用同一套机制，
  留一版单做。

## 定向破坏（`break422_result.txt`）

| # | 变异 | 结果 |
|---|---|---|
| M1 | `Cumsum` 掉出一元组（arity 变 0） | KILLED（`arity` 断言红） |
| M2 | `to_str` 写成 `cum_sum` | KILLED（`unknown op cum_sum`，`parse` 往返红） |
| M3 | `parse` 不再认 `"cumsum"` | KILLED（`unknown op cumsum`） |
| M4 | 推断侧 `cumsum` 默认轴 fallback `-1` → `0` | **SURVIVED → 等价变异**（见下） |
| M5 | 删掉 rank-0 守卫 | KILLED（`dimension -1 out of range for rank 0` ≠ `cumsum needs at least one axis`） |
| M6 | `one_hot` 追加宽度写死 1 | KILLED（`node 1 (one_hot) declares [2, 3], inference says [2, 1]`） |
| M7 | `one_hot` 接受 `num_classes < 1` | KILLED（`"" != "InvalidArgument: one_hot needs a positive num_classes, got 0"`） |
| M8 | 执行侧 `cumsum` 恒扫轴 0 | KILLED（值断言红） |
| M9 | 执行侧 `one_hot` 忽略类数属性 | KILLED（`IndexOutOfBounds: one_hot index 2 outside [0, 1)`） |
| M10 | wasm 声明 `Cumsum` 为不支持 | KILLED（3 红：`51 != 52`、理由长度、`reasons.length()`） |

10 处 9 杀 + 1 等价变异。等价变异的判定要写清：

- **M4 是等价变异，不是漏网。** `shape_infer` 里 `cumsum` 的 fallback 只参与**范围检查**（形状恒等，轴号合法与否
  两种取值在 rank 1/2 上都成立），执行侧自读 `-1.0`，两边不共享这个 fallback。真正决定「扫哪一轴」的是 M8，
  它被杀了 —— 也就是说这条 fallback 在现行契约下**没有可观测差异**。留着的意义是文档一致性（默认轴处处写 `-1`）。

## 门禁与发布

- `quality_gate.ps1 -QualityOnly`：feat 后 **37/37**（首轮 36/37 只是 `moon info + mbti drift` ——
  `ir/pkg.generated.mbti` 尚未随 feat 提交，提交后同一棵树 37/37）。
- `moon test`：全仓 **1642/1642**；`moon test --target native` **1643/1643**；`moon test -p walkzzz/torch/ir` **234/234**。
- `moon check --deny-warn` 与 `--target native`：干净（零 warning）。
- `check_errors`：反查两条新消息各自的源文件行。
- `check_limits`：`paths = 130` 不变（新增行引用的都是已登记的路径）。
- `check_release_tags`：`used = 136`、`newest = 0.1.422`、`next = 0.1.423`。
- `check_readme_sync`：`bytes = 21712`（镜像同步，无字节漂移）。

## 发布记录

- CI `52646818714` success（9 job：Quality gates / Coverage gate (native) / Test ubuntu debug+release /
  Test windows debug+release / Local mirror (windows) / Bench + memory probe (ubuntu) / mtest external suite）。
- Release `52646818169` success（Verify release candidate / GitHub Release / Publish to mooncakes.io /
  Install the published module）。
- 注册表：`latest_version=0.1.422`、`build_status=success`。

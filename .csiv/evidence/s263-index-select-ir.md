# S263 · 0.1.417 · `IndexSelect` 进图

- 版本：`0.1.417`（tag `v0.1.417`），线：src，风险档：M
- 缺口来源：`torch.mbt-缺口清单-0.1.414.md` §2 `N-G6` 的后续（eager 内核已在 0.1.415 落地，这一版接线）
- 提交链：`03a35a9`（feat，标题误写 S262）→ `bdcfa6f`（claim + 切片改号 S263）→ `0d433ff`（bump）→ `7c71b0a`（used 行）

## 改了什么

| 文件 | 改动 |
|---|---|
| `ir/op.mbt` | enum 加 `IndexSelect`（`IndexAdd` 之后）、`to_str` → `"index_select"`、`arity` 进 2 元组 |
| `ir/serialize.mbt` | `OpKind::parse` 加 `"index_select" => IndexSelect` |
| `ir/shape_infer.mbt` | 新臂：rank-0 数据拒、索引秩 ≠ 1 拒、`dim_of` 解析轴、`out[d] = index[0]` |
| `ir/exec.mbt` | `IndexSelect => @ops.index_select(args[0], attr_int(...), int_values(args[1]))` |
| `ir/wasm_subset_wbtest.mbt` | `every_op()` 加变体、`claimed` 49 → 50 |
| `ir/op_spelling_sprint29_wbtest.mbt` | 列表加变体、长度 58 → 59 |
| `ir/backend_contract_sprint15_wbtest.mbt` | 标题与断言 58/49 → 59/50 |
| `ir/index_select_sprint263_wbtest.mbt` | 新建，5 条：推断规则（含负轴 / rank-0 / rank-2 索引 / 轴越界）、图跑三轴与 eager 逐位、声明与推断不一致被拒、越界索引在执行时报调用方写的数、文档往返 + wasm 声明 |
| `ir/op_coverage_wbtest.mbt` | 末尾追加「词汇表成员真跑一次」用例 |
| 文档 | `CHANGELOG.md`、`docs/roadmap.md`（Phase 68）、`docs/limits.md`（58/49 → 59/50）、`docs/architecture.md`（四处）、`docs/acceptance.md`、`docs/errors.md`（两条消息）、`README.mbt.md` + `README.md`（同步，bytes 21712） |
| 台账 | `docs/release-tags.md`（used 131 条、next 0.1.418） |

## 判据（哪条会红）

- 形状：`[2,3]` 轴 1 配长度 4 → `[2,4]`；轴 0 配长度 5 → `[5,3]`；`-1` 在 rank 2 上等于轴 1；rank-0 → `index_select needs at least one axis`；rank-2 索引 → `index_select expects a rank-1 index tensor, got rank 2`；轴越界 → `dimension 2 out of range for rank 2`（`dim_of` 的通用句）。
- 执行：轴 0 / 轴 1 / 负轴三组各与 `@ops.index_select` 逐位相同；越界 → `IndexOutOfBounds: index_select index 5 outside [0, 2) on axis 1`。
- 装载：声明 `[2,3]` 而推断 `[2,2]` → `ShapeMismatch`。
- 往返：文档里出现 `"index_select"`，读回来的图再跑逐位相同；`WasmBackend` 声明该算子。
- 计数：`ir` 226 → 232、全仓 1617（`ops` 362 不变）；词汇表 58 → 59、wasm 49 → 50、排除仍 9。

## 定向破坏（`break417_result.txt`，11 例 9 杀 + 1 编译期拒 + 1 等价变异）

| # | 变异 | 结果 |
|---|---|---|
| M1 | 片数取成秩而不是索引长度（`index[index.length() - 1]`） | SURVIVED —— 等价变异：秩≠1 已在上句被拒，`length() - 1 == 0` |
| M2 | 被选轴保持原长度 | KILLED（4 红） |
| M3 | rank-0 守卫失效 | KILLED（1 红） |
| M4 | 索引秩判据写成 2 | KILLED（4 红） |
| M5 | 执行侧把数据当索引读 | KILLED（4 红，未到编译期） |
| M6 | 执行侧换成 `gather` | COMPILE-REJECT（[4014]） |
| M7 | 拼写改成 `indexselect` | KILLED（2 红） |
| M8 | 反序列化把 `index_select` 认成 `IndexAdd` | KILLED（2 红） |
| M9 | arity 写成 1 | KILLED（6 红） |
| M10 | wasm 把 `IndexSelect` 移出声明 | KILLED（4 红） |
| M11 | 片数多算一格（替换 M1） | KILLED（4 红） |

## 门禁与发布

- `pwsh -NoProfile -File scripts/quality_gate.ps1 -QualityOnly`：**37/37**，两次（bump 前、used 行后）。
- CI `52559892471` success（9 job：Quality gates / Local mirror windows / Coverage gate native / mtest external suite / Test ubuntu debug+release / Bench + memory probe / Test windows debug+release）。
- Release `52559892872` success（4 job：Verify / GitHub Release / Publish / Install）。
- 注册表：`latest_version=0.1.417`、`build_status=success`。

## 开发期自然红（两条，均为我手写的期望错）

1. 轴越界消息我按「带算子名」的形态写，实际前缀是 `dim_of` 的通用句 `dimension 2 out of range for rank 2`。
2. 同一组 `[2, 0]` 索引在轴 0（只有 2 行）上越界，改成每个轴各一组落在轴长之内的索引。

## 跨线协作

`0.1.416` 由 perf/gate 线持有（mtest 接入，也是 Sprint 262）。本轮 src 线 claim `0.1.417` 被工具拒四次（本地/远端 next 都是 0.1.416、且被 perf/gate 占着），等约 25 分钟后对方发布并推进 `next`，再 claim。因此本切片改号 **S263**，`CHANGELOG` 与 `roadmap` 的 Phase 67 让给 mtest 那版，本切片是 Phase 68；rebase 时 `CHANGELOG.md` / `docs/roadmap.md` 两处冲突按「保留对方 0.1.416 段 + 本段改号」解决。

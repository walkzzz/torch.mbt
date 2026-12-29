# S261 · `nonzero` / `argwhere` / `index_select`（0.1.415，缺口 N-G6）

## 这一版解决什么

下游清单（`torch.mbt-缺口清单-0.1.414.md`）把 N-G6 列为唯一还悬着的**性能硬阻塞**：
moonmind 的 MoE 路由一直是 O(n·e) 手扫，因为「哪些行属于专家 j」在这套算子集合里拼不出来。
他们先试过 `argsort`，并在文档里写清了为什么不行：顺序对，但要先数一遍 1 的个数（又是一次
扫描），且没有「一次排所有列」的接口，`[n, e]` 掩码只能 `narrow` 后一列一列排。结论是
「在手扫之前，缺的是坐标与按轴取片，不是排序」。

这一版补的正是那两样：

| 新增 | 形状 / 类型 | 为什么是这个形状 |
|---|---|---|
| `nonzero(t)` | `I32` · `[count, rank]` | 跟 `torch.nonzero` 一致：1-D 掩码给 `[count, 1]`，不是 `[count]`。多出来的那一列让同一个调用既能回答「哪些行」也能回答「哪些 (行, 列)」 |
| `argwhere(t)` | 同上 | 同一判据的第二个名字，逐位断言，防两个拼写漂移 |
| `nonzero_indices(t)` | `Array[Int32]` | 1-D 向量，或 `[n, 1]` 单列（`narrow(mask, 1, j, 1)` 的真实形状） |
| `index_select(t, dim, indices)` | 任意轴的片，负下标、重复下标 | `take_rows` 只认首轴；`gather` 要一张与数据同宽的索引张量 |

## 发布记录

- tag `v0.1.415`，main `247dd90..8f84b43` 已推送。
- CI `52549351326` success：Quality gates / Local mirror / Test ubuntu+windows × debug+release（4）/ Bench / Coverage，8 job 全绿。
- Release `52549351064` success：Verify / GitHub Release / Publish / Install 四 job 全绿；注册表 `latest_version=0.1.415`、`build_status=success`。
- 本地 37 项门禁 37/37（`-QualityOnly`，两次：feat 后与 used 行后）。

## 判据（哪条测试会红）

`ops/g6_sprint261_wbtest.mbt` 共 9 条用例，覆盖：

1. `[2,3]` 掩码 → `[2,2]` 的 `I32`、坐标 `[0,1] [1,1]`；全零掩码 → `[0, rank]`；rank-0 拒。
2. `NaN` 计为非零、`-0.0` 计为零（判据是「是不是零」，不是「位干不干净」）。
3. 视图（`permute` / `narrow` / `expand`）上坐标按逻辑位置报。
4. `nonzero_indices`：1-D `[0,1,1,0,1]` → `[1,2,4]`；`[3,1]` 单列 → 行号；`[1,2]` 拒；rank-0 拒。
5. `argwhere` 与 `nonzero` 逐位相同。
6. `index_select` 任意轴、负下标与正写法逐位相同、`dim=0` 与 `take_rows` 逐位相同、空索引给长度 0 的轴。
7. `index_select` 反向：同一行取两次，`x.grad` 首行 `[2,2]`。
8. 越界消息引用**调用方写的数**（`2` 与 `-3`），不报解析后的值；轴越界走 `resolve_dim`；rank-0 单独一条守卫。
9. 下游链路对拍：4 行 3 专家的掩码，每列 `nonzero_indices` + `index_select` 与手扫写死的期望逐位相同。

## 定向破坏：14 处，13 杀，1 处判为等价变异

| 编号 | 变异 | 结果 |
|---|---|---|
| M1 | 计数改按扁平位置读 `t.data[flat]` | **ALIVE-等价** |
| M2 | 两遍都排除 `NaN` | KILLED(1) |
| M3 | 输出 dtype `I32` → `F32` | KILLED(2) |
| M4 | 坐标写扁平下标而不是逐轴坐标 | KILLED(3) |
| M5 | 摘掉 `nonzero` 的 rank-0 守卫 | KILLED(1) |
| M6 | `argwhere` 漂移成 `F32` | KILLED(1) |
| M7 | `nonzero_indices` 接受任意 rank-2 | KILLED(1) |
| M8 | 第二遍 `row` 不递增 | COMPILE-REJECT（算杀） |
| M9 | `index_select` 不解析负下标 | KILLED(1) |
| M10 | 反向写扁平位置（重复下标不累加） | KILLED(1) |
| M11 | 输出轴长写成输入轴长 | KILLED(2) |
| M12 | 沿轴取输出坐标而不是下标 | KILLED(3) |
| M13 | 摘掉 `nonzero_indices` 的 rank-0 守卫 | KILLED(1) |
| M14 | 摘掉 `index_select` 的 rank-0 守卫 | KILLED(1) |

**M1 为什么是等价变异（两轮实测，各补过一版判据）**：本仓的 `permute` / `narrow` / `expand`
全部**物化**——复制出新缓冲区、`strides` 依旧是连续 strides。所以「按 `strides` 读」与
「按扁平位置读」在同一份 `data` 上是同一个多重集，第一种补的测试（`permute` 后的单位阵）
与第二种（`narrow` 行切片、`expand` 广播行）都过。结论不是「判据太弱」，而是**没有真实存活
的反例**；按 `strides` 读保留的理由改成「带 padding 的视图出现那天仍然正确」，并写进代码
注释，避免下一个人以为测试已经保护了这条读法。

同类教训：M12 的第一版写成 `idx * out_strides[k]`，在连续张量上与 `idx * in_strides[k]`
恒等（`out_strides[d] == in_strides[d]` 只要其余轴同形），是先算了一遍才换成
`coord * in_strides[k]` 才转红的。

## 顺带落地的两条（下游 P3，文档口径）

- **N-G9**：`causal_forbid_mask(3, 0)` 拒——`docs/limits.md` 写明「窗口掩码在 `t = 0` /
  `s = 0` 时由调用方短路」，理由：允许 0 只能给出一张「什么都没遮蔽」或「处处被遮蔽」的
  空掩码，两条语义都说不清，而形状仍然合法。
- **N-G10**：eager 的 `sort` 一次给 `SortResult`（`values` + `indices`），IR 里是 `Sort` /
  `Argsort` 两个 `OpKind` 各一输出槽——「一次拿到两样」与「建两个节点」不是同一件事，
  已进 `docs/limits.md`。

## 留给下一版的话

- `IndexSelect` / `Nonzero` 没进 `ir.OpKind`（词汇表 58 不动）：`nonzero` 的输出宽度依赖
  数据，节点形状必须在前进前已知，接线的正确做法是「形状里带一个上界 + 运行期长度」，
  这是单独一版的活，不是顺手能补的。
- N-G7（batch matmul 融合 / SIMD）仍未动：`ops/matmul.mbt` 自 S254（0.1.408）起没有改过，
  下游的 ragged 批量仍不宣称增益。这是下一个真正影响吞吐的项。
- 下游的下一条验收（n = 4096 / E = 16 时 `expert_rows` 占比 < 5%）要在 moonmind 侧跑，
  本仓能提供的是「与手扫逐位相同」这条已钉住的判据。

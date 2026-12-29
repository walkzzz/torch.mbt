# S247 · 0.1.401 证据：移植脚本时最先撞上的算子，与"掩码必须同 dtype"这条旧边界

来源：外部复核 `mtorch-缺口总清单-0.1.397.md` §10 的第 5 项（G11 高频子集）。

## 1. 新增的七个入口

| 入口 | 行为 | 与清单的关系 |
|---|---|---|
| `where_(cond, a, b)` | `select` 的同义名 | `where` 是保留字，`pub fn where` 解析失败（实测报错 `unexpected token where`） |
| `zeros_like(t)` / `ones_like(t)` / `full_like(t, fill_value=)` | 同 shape / dtype / device，**无**历史、`requires_grad=false` | 常量不该在图上留一条值为零的分支 |
| `masked_select(t, mask)` | 行主序取真值，返回 1-D；反向只回到被选中的位置 | 难例挖掘、按 token 掩码求均值 |
| `sort(t, dim=-1, descending=)` | 任意轴；稳定；`NaN` 当最大；`values` 可导 | `topk` 无 `dim` 的替代路径 |
| `argsort(t, dim=-1, descending=)` | 同上，返回 `I32` 下标 | 采样与 beam-search 的门槛 |
| `chunk(t, n, dim=0)` | 宽度上取整，不丢尾巴；空轴返回 n 个空片 | 批次循环 |
| `split(t, sizes, dim=0)` | 尺寸之和必须等于该轴，否则拒绝 | 同上 |

`chunk` / `split` 的初版手写了 `narrow`，编译直接撞上 `ops/index.mbt` 已有同名函数 ——
改成组合它。这也是这一轮最便宜的一次"少写一份索引算术"。

## 2. 被改写的一条旧契约：掩码 dtype

S62 的 `ops/mask_dtype_wbtest.mbt` 原文把"`BOOL` 掩码被拒绝"钉成契约，并在注释里预言
了这次改动（"widening `check_compatible` for a mask exception would let `BOOL` through"）。

改的理由有两条，都写在文件里：

1. `@ops.attention` 从 0.1.396 起已经吃 `BOOL` 掩码（比较的结果就是 bool）。两个掩码入口
   对同一参数各说一套，比任何一条单一规则都糟。
2. 绕法（把 bool 乘 `-1e30` 再加）在 scores 超过 `1e30` 时失效，而 scores 恰好是最容易
   超过 `1e30` 的张量。

**没有放宽的部分**：`I32` 掩码配 `F32` 数据仍然抛 `DTypeMismatch`。把"任意整数当布尔"
放进去，掩码就变成缩放错误的乘法 —— 那正是 S62 真正在防的东西。新测试两个方向都钉住。

## 3. 定向破坏（负向证明）

| 破坏 | 被杀用例数 |
|---|---|
| D1 `sort` 反向按排好序的位置，而不是记录的 `indices` | 1 |
| D2 `masked_select` 反向把梯度铺到全部位置 | 1 |
| D3 `chunk` 用下取整宽度 | 1 |
| D4 掩码回到"必须同 dtype" | 5 |

D2 / D4 首轮脚本替换未命中（它们写在 `ops/where_like.mbt`，脚本按 `select.mbt` 找），
改路径后重跑才拿到数字 —— 记在这里是因为"0 杀"必须先排除"破坏没落地"。

## 4. 门禁与发布

- `moon check --deny-warn --target all`：无警告
- `moon test`：**1522/1522**（0.1.400 为 1507，+15）
- `quality_gate.ps1 -QualityOnly`：**37/37 ALL GATES PASSED**
  （首轮 35/37：`mbti` drift 是因为 bump 还没提交，`release-tags` 是因为行还没登记；
  按顺序提交 bump、再登记已用行后转绿）
- `check_errors.mjs`：新增 1 行锚点（`mask lives on a different device:`）
- 注册表 `walkzzz/torch@0.1.401`：`latest_version=0.1.401`、`build_status=success`
- CI `52457941626` / Release `52457942241` 均 success；GitHub release 2026-12-29T05:37:59Z

## 5. 边界（写进 `docs/limits.md` §3）

- 掩码：`BOOL` 或与数据同 dtype；`I32` 配 `F32` 拒绝。
- `chunk` / `split` / `narrow` 是**拷贝**不是视图：写片不改父张量，父张量之后的原地写也
  不会让片变旧（代价是每片一次分配，换来不必让原地写保护覆盖切片）。
- `sort`：`NaN` 当最大值，多个 `NaN` 保持相对顺序。

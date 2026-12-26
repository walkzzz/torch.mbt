# S191 — 校验器的失败路径从来没有被产生过一次

## 怎么找到的

覆盖率汇总（S189 之后重跑）：`454 uncovered line(s) in 34 file(s)`。逐个文件看，
`gradcheck/ops_check.mbt` 2 行，位置在 `assert_ops_check()` 里：

```moonbit
let detail = if row.note() == "" {
  "max_abs=\{row.report().max_abs_error}, max_rel=\{row.report().max_rel_error}"   // <-- UNCOVERED
} else {
  row.note()                                                                        // <-- UNCOVERED
}
```

## 为什么它不可达——不是没测试，是入口只有一个

```moonbit
pub fn assert_ops_check() -> Int32 raise @core.TorchError {
  let rows = ops_check()          // 唯一来源
  for row in rows { if !row.ok() { ... } }
}
```

`assert_ops_check()` 既产生表又断言表。表里的每一行都由 `ops_check()` 现算，而它现在**全过**，
所以 `!row.ok()` 永远不成立。

**这意味着：这条消息从未被任何一次运行产生过。** 而它正是这东西存在的理由——检查全过的
时候，断言器只需要一个 `ok`。失败时说什么、两个分支谁优先，此前没有任何证据。

## 处置：把入口拆成两个

```moonbit
pub fn assert_op_checks(rows : Array[OpCheck]) -> Int32 raise @core.TorchError { ... }

pub fn assert_ops_check() -> Int32 raise @core.TorchError {
  assert_op_checks(ops_check())
}
```

两个收益：

1. 失败行可注入 → 两条 `detail` 分支各有用例；
2. 调用方可断言子集（`rows.filter(...)`），不必等全部 op 齐备——这原本也做不到。

## 四条断言（8 组）

| 断言 | 它证明什么 |
| --- | --- |
| 无数值的坏行 → `gradcheck failed for add: max_abs=0.25, max_rel=0.125` | 分支一被执行，两个数取自 `report` |
| 带 note 的坏行（`max_abs=9.0`）→ 消息是 note 而不是 `9.0` | 分支二**优先**。note 非空意味着该 op 直接 raise，此时 `report` 是 `empty_report()` 的占位 0，打印它会把注意力引向错误的地方 |
| 好行在前、坏行在后 → 仍报坏行 | 循环不早退，且不把「第一行没事」当成「整表没事」 |
| 空表 → 通过，返回 0 | 没检查不等于不通过 |

第一条与第二条的**数值故意不同**（`0.25` vs `9.0`）：如果实现里把两个分支写反，第一条
仍然会因为 `9.0` 出现在消息里而被抓；如果只测一条，反写不会被发现。

## 一处连带

`docs/errors.md` 补登 `gradcheck failed for \{row.name()}: \{detail}`。它此前没登记，因为
它此前没被产生过——**「消息不在文档里」本身就是「这段从未运行」的旁证**（同 S183 的推理）。

第一次写进文档时按 `\{name}` 写，`check_errors` 报 `gradcheck/ops_check.mbt 里都找不到消息`：
源码是 `\{row.name()}`，字面不匹配。改成与源码逐字一致后通过。**门禁在这里起作用了**——
文档与源码的插值名必须一致，否则读者按文档去 grep 源码会 grep 不到。

## 结果

- `1328 → 1332` 测试全绿，`gradcheck/ops_check.mbt` 未覆盖行 `2 → 0`。
- 版本 `0.1.347`。

## 这一族还剩谁

覆盖率清单里剩下的「库内」未覆盖行（排除 `cmd/**` 与 `examples/**`）已经很少：

| 位置 | 行数 | 性质 |
| --- | --- | --- |
| `ops/conv.mbt` `inconsistent input shape` | 1 | 结构不可达（`numel` 由 shape 算出） |
| `nn/init.mbt` `None => zeros` | 1 | 枚举穷尽 |
| `optim/sgd.mbt` `None => ()` | 1 | 模式安全 |
| `ops/einsum.mbt` `dim == 0` | 1 | 除零护栏 |
| `ir/planner.mbt` ×2 | 2 | `Segment::size` 死 API + `last < 0` 索引安全 |
| `train/accum.mbt` ×2、`train/regress.mbt`、`train/epoch_run.mbt` | 4 | `count == 0`，`epoch_batches` 不产空批 |
| `ops/math_kernel.mbt`、`ops/exp_kernel.mbt`、`numerics/fastmath.mbt` | 5 | native 单行 body 的覆盖率假信号 |

`tensor/create.mbt`（`pad < 0`）、`ops/elementwise.mbt`、`ir/shape_infer.mbt` 各 1 行
尚未逐个核过 —— 是下一轮的候选。

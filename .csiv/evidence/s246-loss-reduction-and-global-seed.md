# S246 · 0.1.400 证据：损失的三种汇总方式，与一条真正会前进的随机流

两条都来自外部复核 `mtorch-缺口总清单-0.1.397.md` §10 的第 3、4 项（G08 收尾、G30）。

## 1. G08 收尾：`reduction`

**改前**：五个损失（`cross_entropy` / `nll_loss` / `bce_loss` /
`bce_with_logits_loss` / `mse_loss`）只有标量均值一个出口，`cross_entropy` 与
`nll_loss` 在 0.1.397 已有 `ignore_index`，其余三个连 `ignore_index` 都没有。

**改后**：`reduction~ : String = "mean"`，取值 `mean` / `sum` / `none`。

| 损失 | `"none"` 的形状 | 归约单位（`mean` 的除数） |
|---|---|---|
| `cross_entropy` | `[N]` | 非 `ignore_index` 的样本数 |
| `nll_loss` | `[N]` | 同上 |
| `bce_loss` | 与输入同形 | `numel` |
| `bce_with_logits_loss` | 与输入同形 | `numel` |
| `mse_loss` | 与输入同形 | `numel`（由 `mean(sub·mul)` 组合得出） |

三种取值共用 `reduce_loss`：`none` 原样返回未归约缓冲区、`sum` 是不除、
`mean` 除以归约单位。`ignore_index` 的位置在 `none` 下是 `0.0` —— 不是 `NaN`，
所以不做任何处理也不会把 `NaN` 带进下游的加权和。

**反向**：`none` 对**每一项**用它自己的上游值缩放（`g[i]`），`sum` 用 `g[0]`，
`mean` 用 `g[0] / 归约单位`。这一条不是"少一个除法"的副产品：只改前向、反向仍读
`g[0]` 的话，梯度对第一项之后全错，而训练照跑、loss 照降。

拼错的取值抛 `InvalidArgument: loss reduction must be one of mean/sum/none, got '…'`，
不回落 `mean`。

## 2. G30：`manual_seed` / `seed_state`

**改前**：`seed=-1` 走 `new_rand` 的 `seed < 0` 分支，即**不带 key** 的
`@random.Rand::chacha8()`。那是一条固定流，不是熵 —— 同进程内两次调用、两个进程之间
都返回同一组数（`seed_alias_wbtest` 从 0.1.x 起就钉住"两次负种子调用完全一致"）。
权重初始化、`Dropout`、打乱因此各自只见一条流，换不了也复现不了，想拿第二条流只能
把种子手工穿进每一个调用点。

**改后**（`tensor/create.mbt`）：

| 入口 | 作用 |
|---|---|
| `manual_seed(s)` | 设 `base=s`、`offset=0`、`seeded=true` |
| `seed_state() -> (Int32, Int32)` | 当前 `(base, offset)` |
| `set_seed_state(base, offset)` | 把两者一起搬走（续训用） |
| `clear_seed()` | 退回 0.1.399 的固定流语义 |
| `is_seeded() -> Bool` | 当前是否有全局种子 |

`new_rand(-1)` 的判定顺序：`seeded` → 由 `(base, offset)` 拼键并 `offset += 1`；
否则维持旧分支（固定流）。显式 `seed=` 永远走 `seed_bytes(seed)`，与全局位置无关。

**键的构造**：两个 16 字节字段（base、offset），右侧 `.` 补齐，共 32 字节 ——
映射是单射。若先把两个整数折成一个 `Int32` 再取键，碰撞会出现而**看不见**：
流看着随机，只是不是调用方要的那条。

## 3. 定向破坏（负向证明）

脚本按 `.bak` 备份、改完还原，`git status` 只剩预期改动。

| 破坏 | 被杀用例数 |
|---|---|
| B1 全局种子分支改 `if false`（永远走固定流） | 5 |
| B2 `manual_seed` 不重置 `offset`（重放不复现） | 3 |
| B3 键里丢掉 `offset`（两次抽样同一条流） | 4 |
| C1 `reduce_loss` 把 `none` 折成 `mean` | 7 |
| C2 `cross_entropy` 反向对 `none` 统一用 `g[0]` | 1 |
| C3 `bce_with_logits_loss` 反向对 `none` 统一用 `g[0]` | 1 |

C3 第一次跑是 **0 杀**：前向已经返回逐元素形状，而原来的用例只断言"形状对"和
"sum = 各项之和"，于是"反向缩放读错了下标"这条完全没被看见 —— 这正是这台机器的
典型失败形态（前向正确、反向静默错）。补了一条用例：种子 `[1, 3]`，断言
`g[1] = 3 × (sigmoid(2) − 0)`，读 `g[0]` 会落在 1 倍上，差 3 倍；再跑 C3 杀 1 条。

## 4. 门禁与发布

- `moon check --deny-warn --target all`：无警告
- `moon test`：**1507/1507**（0.1.399 为 1490，+17）
- `quality_gate.ps1 -QualityOnly`：**37/37 ALL GATES PASSED**
- `check_errors.mjs`：`ok: true`（新增 4 行登记：`reduction` 判据 + `bce` 两句 +
  `bce_with_logits_loss` 的空集句 —— 后三条是 `reduction` 参数与它们相邻，被门当作
  "改动过的语句"，文案本身未变）
- `check_roadmap_versions.mjs` / `check_release_tags.mjs`：`ok: true`
- tag `v0.1.400` 与 main 原子推送

## 5. 已知边界（写进 `docs/limits.md` §3）

- 全局流是**进程级**的：`rand` / `randn` / `uniform` 共享同一个 `offset`，所以调用
  顺序会影响结果。要彼此独立的流就显式传 `seed=`。
- 不调 `manual_seed` 时**没有随机性**：`seed=-1` 永远是同一条固定流。这是保留的旧契约。
- `reduction="none"` 的 `ignore_index` 位置是 `0.0`，未加权求和时要自己乘掩码。

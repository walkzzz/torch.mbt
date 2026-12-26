# S192 — 种子折叠：被钉在测试里的实现副作用

- 版本：0.1.348（claim 于 `docs/release-tags.md`，release 行已登记，next 推进为 0.1.349）
- 发现阶段：pre-release（覆盖率复查尾巴时撞上，非线上事故）
- 严重度：minor（默认种子路径不受影响；显式 `seed` 在高位可区分，低位不可）

## 缺陷

`tensor/create.mbt` 的 `seed_bytes(seed)` 先用 `seed % 100000000` 折叠再写成 32 字节
ChaCha8 密钥：

```moonbit
let digits = (seed % 100000000).to_string()
```

因此 `rand(seed=1)` 与 `rand(seed=100000001)` 使用**同一把密钥**，画出逐位相同的数。
`randn` 走同一个 `new_rand`，同样碰撞。

## 为什么它是缺陷而不是取舍

`tensor/seed_alias_wbtest.mbt` 曾把折叠写成"固定宽度种子字符串的有意取舍"，并断言
`seed=1` 与 `seed=100000001` 相同。核对折叠换来什么：**什么也没有**。定长来自补点
（`prefix` 12 字符 + 十进制数字 + `.` 补到 32 字节），与是否折叠无关。折叠唯一的可观察
后果是丢掉 `Int32` 高 24 位可区分性。一个静默忽略高位参数的 `seed`，比没有 `seed` 更糟。

这正是 S188/S191 那条判据的第三次变体：**一个被写进测试的"规格"，可能只是实现的副作用**
——测试不是在保护契约，而是在保护 bug。

## 先证缺陷，再修

新增 `tensor/seed_collision_sprint192_wbtest.mbt` 直接断言 `seed=1` 与 `seed=100000001`
不同，跑出：

```
test "seeds that differ only above 1e8 do not share a stream" failed:
  seed 1 and seed 100000001 drew the same 16 values
test "randn does not share a stream across the same seam" failed:
  seed 7 and seed 100000007 collided
Total tests: 124, passed: 122, failed: 2
```

## 修

```moonbit
let digits = seed.to_string()
let used = prefix.length() + digits.length()
let pad = 32 - used          // 原为 let mut pad
```

- 定长仍成立：整数到十进制字符串是单射，最宽 `-2147483648` 为 11 字符，`12 + 11 = 23 <= 32`。
- `if pad < 0 { pad = 0 }` 随 `mut` 一起删除。它在 `docs/limits.md` 登记为"长度上限变化时的自证"，
  但 `for 0..<pad` 对负上界本来就迭代零次——夹取从未改变过任何结果，是纯冗余。

## 测试合并

`tensor/seed_collision_sprint192_wbtest.mbt` 与本文件重复（同一族性质测两遍），删除，
全部并入 `tensor/seed_alias_wbtest.mbt`：

1. 一亿相隔的种子必须不同（`1/100000001`、`0/100000000` 两对）—— 从"钉住碰撞"反转为"钉住分离"。
2. `Int32` 上界仍可复现（`2147483647` 两次相同、与 `2147483646` 不同）—— 折叠本来要保护的宽度。
3. 窗内种子照旧分离 + 同种子复现（原样）。
4. 负种子是固定流，不是熵（原样，另一条契约）。
5. `uniform` 半开区间（原样）。

## 兼容性

非负 `seed` 的随机流整体改变。仓内无 golden 依赖具体数值，1333/1333 逐位通过；下游产物
需要重新生成。负种子（默认 `seed=-1`）走 `chacha8()` 无种子分支，不受影响。

## 门禁

- `scripts/quality_gate.ps1 -QualityOnly`：29/29（首次 28/29，`check_eol` 报 CRLF，`--fix` 后复跑全绿）。
- `moon test --target native`：1333/1333。
- `check_release_tags.mjs`：`ok: true`。
- `moon publish`：`Server status: 200 OK`。

## 顺带收的文档债

`docs/limits.md` 两处"仍登记为不可达"其实已被后续版本消除，按 S190 的"一次清零"改为已消除：
- `assert_ops_check` 的行失败分支（0.1.347 拆出 `assert_op_checks(rows)`，坏行可注入）。
- 混淆矩阵的预测类守卫（0.1.343 首批定宽后它是判据的下游）。

# S211 证据：numel 上限边界无判据

## 变异见证（发现）

`变异.py` 对 `core/shape.mbt`（seed 5, max 8）首跑：

```
candidates 27 / sampled 8 / killed 7 / survived 1 / MS 0.875
survivor: core/shape.mbt:69  <=→<  survived
```

第 69 行是 `if n <= numel_limit { n = n * dim.to_int64() }`——累加器的停止判据。

## 为什么它算漏测而不是等价变异

- `[65536, 65536]`、`[46341, 46341]`（`numel_limit_sprint68_wbtest.mbt` 已有）在**第一个轴就**
  越过上限，`<` 与 `<=` 给出同一结果，故不可区分。
- 只有「部分积**恰好等于** 2147483647，其后还有轴 > 1」才可区分：`[2147483647, 2]`。
  `<=`：继续乘 → 4294967294 > cap → 拒；`<`：跳过 → 停在 cap → 不触发拒绝 → 返回
  2147483647，形状声称要两倍的元素数而 numel 只报一半，正是 S68 修掉的
  「形状与计数不一致」形状，只是挪到边界另一侧。

## 正向（新用例在未变异代码上绿）

`moon test --target native -p walkzzz/torch/core` → `Total tests: 42, passed: 42, failed: 0`（rc=0）。

## 负向（定向破坏必红）

把 `core/shape.mbt:69` 改成 `if n < numel_limit {` 后重跑同一命令（rc=2）：

```
core/numel_cap_edge_sprint211_wbtest.mbt:27 ("a partial product that lands on the limit still has to grow") failed
FAILED: `"" != "InvalidArgument: shape [2147483647, 2] needs 4294967294 elements, above the 2147483647 limit"`
Total tests: 42, passed: 41, failed: 1.
```

还原后 `Get-FileHash SHA256` 与破坏前一致（`sha_restored=True`）。

## 复跑（判据变强）

同一 seed/预算复跑 `变异.py`：`killed 8 / survived 0 / MS 1.0`，survivor 消失。

## 未改实现

库代码零改动：判据本身是对的，缺的是能把它与 `>=` 家族区分开的断言。CHANGELOG/limits 只记「边界已被钉住」。

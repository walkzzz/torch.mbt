# S167 证据：索引范围判据写在 to_int 之后

## 探针

```
gather(t(3 元素), 0, index = 2^32)   -> IndexOutOfBounds: gather index 2147483647 outside [0, 3)
gather(t, 0, index = 2^31)           -> IndexOutOfBounds: gather index 2147483647 outside [0, 3)
gather(t, 0, index = 2.0)            -> 2（合法）
```

## 判读

两处拒绝都是「拒得对，理由错」。

`gather` 与 `embedding_gather` 的索引存在 `Tensor` 里（`Double`），原写法是：

```moonbit
let picked = raw.to_int()          // or: let row = raw.to_int()
if picked < 0 || picked >= limit { raise IndexOutOfBounds(...\{picked}...) }
```

`to_int` **不是检查型转换，它饱和**：`2^32` → `2147483647`，`-1e10` → `-2147483648`。
于是：

1. **判据测的是饱和器，不是索引。** 这一版恰好拒了，因为饱和值落在范围外。
   但「拒得对」寄存在一个没有任何文档承诺的转换行为上。若 `to_int` 改成截断，
   `2^32` 就是 `0`——一个合法索引，静默读到第 0 行，梯度也回到第 0 行。
2. **消息报的是转换后的值。** 用户写 `4294967296`，被告知 `index 2147483647`。
   `ops/embed_index_wbtest.mbt:63` 把这个饱和值当契约钉住了，注释写
   「keeping that shape means a token id of inf keeps reporting a range problem」——
   **测试钉住了一个实现细节，于是它变成了契约。**

## 修复

判断搬到 `Double` 域：

```moonbit
if raw < 0.0 || raw >= limit.to_double() {
  raise @core.IndexOutOfBounds("gather index \{raw} outside [0, \{limit}) on axis \{d}")
}
picked = raw.to_int()
```

- 判据只看 `raw`（用户给的），消息原样回引。
- `inf` 在这里落网：它的 `floor` 等于它自己，整数性检查放行；原来靠
  `to_int` 饱和到 `Int32::MAX` 才被挡住，是巧合。
- 删掉 `gather` 循环后那份重复范围检查：`picked` 来自已证明在 `[0, limit)` 的
  `Double`，`limit` 是轴长，转换精确。一条规则写两遍，是两遍开始分叉的方式。

## 测试

`ops/index_range_double_domain_sprint167_wbtest.mbt` 2 条：

- `gather`：`2^32` / `2^31` / `-1e10` / `inf` / `3` / `-1` 六种越界，消息逐字回引原值；
  `1.5` 与 `NaN` 走「不是整数」那条判据，不与范围混淆；合法 `2` 照常读值。
- `embedding_gather`：同一组越界 + 合法路径。

`ops/embed_index_wbtest.mbt` 的 inf 断言从 `2147483647` 改为 `Infinity`，
注释补上「这条断言原本测的是 `to_int` 而不是索引」。

## 门禁与发布

- `moon test --target all` 1255/1255（新增 2 条，改 1 条既有断言）
- `check_errors --since=HEAD` rc=0（消息锚点 `outside [0,` 未变，无新增登记项）
- `quality_gate -QualityOnly` 29/29
- `check_release_tags` `ok: true`
- `moon publish` `Server status: 200 OK`，tag `v0.1.323`，next 0.1.324

## 这一族还剩什么

`ir/exec.mbt` 有 20 余处 `attr(n.attrs, i, d).to_int()`，把图属性（`Double`）转成
`Int32` 交给 ops。`ir/serialize.mbt::ints_of` 已经在读图时判过整数性与范围，
但 `exec` 自己的转换没有第二道判据——若属性由程序直接构造（不经 JSON），
同一条饱和路径还在。已记入 deferred。

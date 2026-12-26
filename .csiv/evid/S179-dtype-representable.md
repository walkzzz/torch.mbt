# S179 证据 — 文档的 dtype 与 data 不一致，checksum 因为是「和」而免疫

日期 2026-12-26。基线 0.1.334（1288/1288），本轮 0.1.335（1292/1292）。

## 为什么查到这里

S178 修的是「`shape` 与 `data` 不一致」。同一处还剩一层没问：**`dtype` 与 `data`
是否一致？** 一个 `i32` 文档给出 `2.5`，这是文档自相矛盾。

## 探针（`tensor/probe_dtype_sprint179_wbtest.mbt`，实测后删除）

修复前，四种全部装载成功：

```
i32  [2.5]        -> data 2
i64  [7.25]       -> data 7
bool [2]          -> data 1
i32  [1.5, -1.5]  -> data [1, -1]      checksum 0 匹配前后两种和
i32  [3]          -> data 3            合法，作对照
```

修复后：

```
i32  [2.5]        -> IoError: data entry 2.5 is not representable as i32
i64  [7.25]       -> IoError: data entry 7.25 is not representable as i64
bool [2]          -> IoError: data entry 2 is not representable as bool
i32  [1.5, -1.5]  -> IoError: data entry 1.5 is not representable as i32
i32  [3]          -> accepted -> data 3
```

## 为什么 checksum 两次都救不了

`checksum` 是对 `data` 求的**和**。S178 的 `shape` 不参与求和，所以形状改了它看不出；
这里的截断往往**不改和**：`1.5 + (-1.5) = 0`，截断后 `1 + (-1) = 0`。篡改者写下
`checksum: 0` 时，他写的正是他预期的那份数据算出来的值——校验通过，而且通过了两次。

这是「一条防线覆盖了两件事，而两件事里只有一件在它的量程内」的第二个实例。
第一个是 S64：发散后的 `NaN` moment 必须能读回，所以「非有限」不能一律拒。

## 为什么用 `cast_value` 而不是再写一句 `floor`

`core/dtype.mbt::cast_value` 的注释写着「the single place where storage precision is
enforced」。既然它是存储精度的唯一执行点，`cast_value(n) == n` 就恰好是「这个 dtype
存得下 n 而不失真」：

- `i32`：`2.5 → 2 ≠ 2.5` 拒；`3.0 → 3.0` 过
- `i64`：同上
- `bool`：`2 → 1 ≠ 2` 拒；`1.0 → 1.0` 过，`0.0 → 0.0` 过
- `NaN` 在 `i32`：`NaN.to_int() = 0 ≠ NaN` 拒（`NaN` 本来也存不进整数）

一句判据覆盖三个 dtype 丢信息的所有方式，而不是给每个 dtype 各写一条。

## 为什么浮点不判

`serialize` 写出的值已经取整到本 dtype 的精度，所以 round trip 里
`cast_value(n) == n` 恒成立，判了也不会拒任何合法文档。但**手写**的 `f32` 文档写
`0.1` 一直是接受并取整的（`format_dtype_sprint40_wbtest.mbt` 就在用这个用法）。
把浮点也纳入判据会把一个既有用法变成错误，而那与「文档自相矛盾」不是同一件事——
`f32` 装 `0.1` 只是精度不足，`i32` 装 `2.5` 是类型不对。

## 回归

`tensor/dtype_repr_sprint179_wbtest.mbt`：

1. 三种非浮点 dtype 各一条，消息原文比对
2. 「截断保住和」单独一条——这是 checksum 天然看不见的构造，钉住它不会回归
3. 合法整数与 `bool` 的 round trip 仍成立（拒的是矛盾值不是字段）
4. 手写 `f32` 文档 `0.1` 仍被接受并取整（钉住判据没有越界到浮点）

## 方法论语料

第六次同形状，也是**第一次在一个文件里连做两层**（S178 形状、S179 dtype）。
经验：当一个校验机制是「求和」这类**有损聚合**时，凡是不改变聚合值的失真都在它
的量程之外——形状、类型、顺序、绝对值。查这类缺陷不该问「checksum 为什么没拦住」，
而该问「checksum 能测到什么，剩下的是什么」。

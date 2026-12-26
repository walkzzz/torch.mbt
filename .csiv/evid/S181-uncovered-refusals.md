# S181 证据 — 九条拒绝语句，零条被测试到达

日期 2026-12-26。基线 0.1.336（1296/1296），本轮 0.1.337（1299/1299，无实现改动）。

## 这一轮换了取证方式

前九轮都是「读代码找判据写一半」。这一轮改用覆盖率：`moon test --enable-coverage` 后
`moon coverage analyze`，得到 475 行未覆盖 / 44 文件。逐文件看下来，`src` 线里未覆盖的
绝大多数是 `raise` 分支——也就是**检查存在、但从未被执行过**。

这不是缺陷的缺席，是缺陷的温床：把任何一条比较改反，测试全绿。

## 实测（`ops/probe_conv_sprint181_wbtest.mbt`，实测后删除）

```
padding=-1 -> InvalidArgument: conv2d padding must not be negative
stride=0   -> InvalidArgument: conv2d stride must be positive
stride=-3  -> InvalidArgument: conv2d stride must be positive
rank3      -> InvalidArgument: conv2d expects 4-D input and weight
channel    -> ShapeMismatch: conv2d channel mismatch: 1 vs 2
kernel>in  -> InvalidArgument: conv2d kernel larger than padded input
pool k=0   -> InvalidArgument: avg_pool2d kernel must be positive
pool s=-1  -> InvalidArgument: avg_pool2d stride must be positive
pool k>in  -> InvalidArgument: avg_pool2d kernel larger than input
pool rank3 -> InvalidArgument: avg_pool2d expects a 4-D tensor
```

十条全中。所以这些检查**当前是正确的**，缺的只是守着它们的测试。

## 为什么这件事值得单独发一版

`docs/errors.md` 把每条消息的含义写得很清楚，但文档不能阻止回归，测试才能。这九条
里任何一条被改坏，症状分别是：stride=0 死循环或除零、padding=-1 报错指到 kernel、
channel 不匹配时越界读、kernel 过大时读越界。这些都是「结果错」，不是「报错」——
恰恰是最难事后发现的一类。

## 三处刻意不可达（写下来，避免以后当漏测补）

1. `avg_pool2d` 的 `out_h <= 0 || out_w <= 0`：上一句 `kernel > h || kernel > w` 已经先拒，
   走到这里时 `out_h` 必然 ≥ 1
2. `broadcast_index_map` 的 `out_strides[od] == 0`：只有零维才会让 stride 为 0，而零维使
   `numel_of(out_shape)` 为 0，`while flat < n` 一次都不执行
3. `nn/init.mbt` 的 `_ =>` 兜底：注释自称 by construction unreachable（每个变体都是
   uniform / normal / zero 三者之一）

## 排除的假线索

`cmd/main` 250 行未覆盖曾是最像缺口的一块（那是用户真会跑的 demo 入口）。实测
`moon run cmd/main --target native` 全程 `rc=0`，所有 demo 都通过。未覆盖的原因是
覆盖率只统计 `moon test`，命令入口本来就不在统计范围内。不再追踪。

## 回归

`ops/conv_refusals_sprint181_wbtest.mbt` 三条测试覆盖八条断言组：stride / padding /
rank（conv）；channel / oversized kernel（conv）；kernel / stride / rank / oversized（pool）。

## 方法论语料

这一轮的方法与前十轮互补：

- 前十轮是**正向**取证：顺着一条链问「谁还能从外部输入到这里」，找判据缺口
- 这一轮是**反向**取证：问「哪些已写下的判据从未被执行」，找回归缺口

两种都指向同一件事——一个判据的价值等于「它判断对了」乘「有人会因为它红了而知道」。
缺后者时，前者随时会悄悄变成假。

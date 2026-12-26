# S178 证据 — 张量文档的 shape 接受小数，截断后与 data 长度正好吻合

日期 2026-12-26。基线 0.1.333（1285/1285），本轮 0.1.334（1288/1288）。

## 为什么查到这里

0.1.333 修了计数器里的 `to_int()` 截断。顺着同一条思路往下走一层：**除了计数器，
还有谁从文档读一个必须是整数的值，却没问它是不是整数？**

先核了两个候选，都被既有判据兜住（记录下来，避免以后重复查）：

- `ir/model.mbt:216` 的 `dims.push(n.to_int())`——看着像漏的，实测
  `"inputs":[[2.5]]` / `[[3e9]]` 都报 `graph input shape holds a non-integer`，
  判据在 `Graph::from_json` 里，比这一行更早。
- `nn/checkpoint.mbt::load_parameters`——数量、形状、先全校验再写，都齐。

第三个候选成立。

## 探针（`tensor/probe_shape_sprint178_wbtest.mbt`，实测后删除）

修复前：

```
{"dtype":"f32","device":"cpu","shape":[2],"data":[1,2],"checksum":3}
2.5 -> accepted -> shape [2], data 2
-0.5 -> other
0.5 -> other
3e9 -> other
```

`2.5` 是唯一走漏的，而它是四个里最像合法文档的：有限、正、小。

修复后：

```
2.5 -> IoError: shape entries must be integers, got 2.5
-0.5 -> IoError: shape entries must be integers, got -0.5
0.5 -> IoError: shape entries must be integers, got 0.5
3e9 -> other        (仍走 numel / 长度那条既有路径，消息未变)
```

## 为什么这一处比前几处更靠底

张量文档是**所有**文档的底：`mtorch-model/1` 的权重、`mtorch-checkpoint/1` 的整模型
参数、优化器状态里的 `m` / `v`、续训状态里的张量，拆到底全是它。

两条既有防线恰好都绕开 `shape`：

- 长度校验比较的是 `data.length()` 与截断**之后**的 numel，`2.5 → 2` 与两个
  元素正好吻合，通过；
- `checksum` 是对 `data` 求和，`shape` 不参与，所以「这个文档被改过」它测不到。

于是文档装载成一个形状与自己所述不同的张量，而下次 `to_json` 写出去的是截断后
的值——原本写的是什么，在任何文件里都不再留下痕迹。

## 判据为什么不顺手把符号也并进来

`numel` 报 `negative dimension in shape`，语义是「文档被改过」；`numel` 的
「above the limit」语义是「形状本身太大」。这两种与「不是整数」是三件事。
0.1.332 / 0.1.333 两轮的教训一致：并进一句话就把这层区分丢了，而且会撞既有测试。
所以新判据只管整数性，其余原样。

## 同族先例

- `ir/model.mbt:189`（0.1.245）：`n != n.floor() || n > 2147483647.0 || n < -2147483648.0`
- `ir/serialize.mbt::ints_of`：图文档整数字段
- `nn/embed.mbt:32`、`nn/gather.mbt:54`、`nn/loss.mbt:28`：索引
- `optim` / `train` / `plateau` 七处计数器（0.1.330–0.1.333）

## 回归

`tensor/shape_integer_sprint178_wbtest.mbt`：

1. `[2.5]` 被拒、消息原文；同一文档的整数版本仍能加载（证明拒的是小数不是字段）
2. `[1.5, 2]` 多轴里任一维小数也拒
3. `[-2]` 仍报 `negative dimension in shape`（钉住新判据没有越界）

## 方法论语料

第五次同形状。这一轮的收获是**「往下走一层」比「往旁边扫一遍」更值**：扫全仓
`to_int()` 会得到十几个候选，多数被上层判据兜住；但顺着「文档 → 整数」这条链
从计数器往底部走，走到最底那一层时，前面所有层的判据都不再位于它上方。

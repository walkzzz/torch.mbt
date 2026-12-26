# S187 — `nn.Module` 是 `pub` 而不是 `pub(open)`，扩展点是关着的

## 怎么找到的

本轮本来要做的是 S186 复盘里记下的下一个候选：`train/confusion.mbt:194` 的
`predicted < 0 || predicted >= classes` 零覆盖。

要测它，得先**构造能触发它的情形**。`predicted` 来自 `row_argmax(logits)`，`classes` 来自
`logits.shape[1]`——同源，所以在正常代码路径上这道检查恒假。唯一能让它成立的是
「`classes` 被别的批次覆盖」，而要测这个，需要一个 forward 返回宽度变化的模型。

于是写一个测试替身：

```moonbit
impl @nn.Module for S187Wide with fn forward(self, x) { ... }
```

编译器拒绝：

```
Error: [4145]
  Cannot implement trait '@walkzzz/torch/nn.Module' because it is readonly.
```

**这就是第一个发现，而且比原目标大得多。**

## 发现一：`nn.Module` 在包外不可实现

`nn/module.mbt:3` 写的是 `pub trait Module`。MoonBit 里 `pub trait` 只允许**本包**实现，
包外实现需要 `pub(open) trait`。

影响面：

- `fit`、`evaluate`、`confusion_matrix`、`count_parameters`、`fit_accum`、
  `fit_validated_accum`、`fit_regression_accum` —— 全部收 `&@nn.Module`。
- 也就是说：**用户无法提供自己的模块**。想写残差块、自定义 head、带内部状态的层、
  任何被 `Sequential` 表达不了的结构，都做不到。
- 这不是「少了个便利函数」，是**扩展点被声明成了封闭的**，而所有训练 API 都长在这个
  扩展点上。

修复：`pub trait Module` → `pub(open) trait Module`，并在文档注释里写明为什么不是 `pub`。

## 发现二：门一开，`confusion_matrix` 的静默错位就露出来了

替身模块：`forward` 第一次返回 `[2, 2]`，第二次返回 `[2, 3]`（4 个样本，`batch_size=2`）。

**修复前实测**：

```
s187 -> classes=3 total=4 cell00=4
```

4 个样本，`classes()` 报 3，**无任何报错**。原因在 `confusion.mbt:176`：

```moonbit
classes = logits.shape[1]   // 每批无条件覆盖
```

矩阵按**最后一批**的宽度分配（`classes * classes`），而 `pairs` 里已经存着前批的
`(truth, predicted)`。前批的预测被放到一张它产生时还不存在的网格上。若前批某个
`predicted` 恰好小于新的 `classes`，静默错位；若不小于，才会被 `:194` 偶然拦住。

**修复**：首批定宽，后续批次不一致即拒。

```moonbit
let width = logits.shape[1]
if classes != 0 && width != classes {
  raise @core.ShapeMismatch(
    "confusion_matrix class count changed between batches: \{classes} then \{width}",
  )
}
classes = width
```

（`classes == 0` 同时是「还没见过批次」的哨兵，所以首个批次直接放行。）

## 发现三：`:194` 原来靠 bug 才能成立

修完之后，`predicted ∈ [0, logits.shape[1])` 由 `row_argmax` 保证，而
`logits.shape[1] == classes` 由新检查保证 ⇒ `predicted < classes` 恒真。

于是这道检查属于 S182 分类里的「第二道判据」——**同一件事做了两遍**。删，原处留注写明算术。

### 这一条给方法论补的缺口

S182–S185 处理的是「同一件事做了两遍」（删第二道）。本轮遇到的是**反面**：
一件事只做了一遍，但那一遍站在错误的位置——它之所以偶尔能成立，是因为上游有个 bug 在
给它制造条件。

所以「零覆盖的守卫」有三种健康解释：

1. **它多余**（S182）→ 删。
2. **它该存在只是没人走**（S186）→ 补测试。
3. **它依赖的那个错误还没被修**（本轮）→ 先修上游，它自己会消失。**不要先去补它的测试**，
   那会把 bug 的产物当成规格钉住。

第 3 种是本轮新增的：如果先给 `:194` 补一条「predicted 越界要报错」的测试，那条测试
必须构造「批次宽度变化」，而批次宽度变化正是要修的 bug——**测试会变成 bug 的护城河**。

## 结果

- `nn.Module` 开放实现；新增 `train/confusion_class_count_sprint187_wbtest.mbt`（2 条测试 /
  4 组断言：双向宽度变化被拒、同宽两批与单批仍正常）。这个测试文件本身放在 `train` 包并
  `impl` 了 `nn.Module`，是「门已开」的活证据。
- `confusion.mbt` 少 5 行。
- `docs/errors.md` 新增 `confusion_matrix class count changed between batches`。
- `1320 → 1322` 测试全绿，覆盖率清单上 `train/confusion.mbt` 的 `:194` 不再存在。
- 版本 `0.1.343`。

## 遗留

`classes == 0` 一值两义（「还没见过批次」与「见过但宽度为 0」）。`[N, 0]` 的 logits 会让
`row_argmax` 读越界，但 `[N, 0]` 本身就是退化形状，且这条路径需要模型返回零宽输出——
记在这里，本轮不动。

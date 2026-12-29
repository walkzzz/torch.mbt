# S243 证据 — 0.1.397（G01 / G14 / G08）

任务：把外部复核 `mtorch-缺口总清单-0.1.396.md` 的 G01、G14、G08 三条落地。
版本：0.1.397。日期：2026-12-29。

## 1. G01 同一张图重复 `backward` 的乘性放大

**根因**（`tensor/autograd.mbt`）：`acc_grad` 对父节点是累加；`backward_impl` 只给输出节点
重新播种（`self.grad = Some(initial)`），从不清理中间节点（`grad_fn != None`）上一遍留下的
`grad`。第二遍走图时每个中间节点把自己的旧梯度**再推一次**给父节点。`zero_grad` 只清叶子，
所以"清一下再反向"也错。

**改法**：播种前遍历 `order`，把所有 `grad_fn != None` 的节点 `grad = None`；叶子不动。

**RED → GREEN（实测数字）**

| 步骤 | 命令 | 结果 |
|---|---|---|
| RED（改前） | `moon test -p tensor` | `deep graph` 得 `96`（期望 `64`）；`untracked parent` 得 `36`（期望 `24`） |
| GREEN（改后） | `moon test -p tensor` | `Total tests: 131, passed: 131, failed: 0` |

**定向破坏**（改回 `Some(_) => ()`，跑完还原，SHA256 前后一致）：

```
BREAK=a rc=2 sha_restored=True
  repeated backward on one graph advances like rebuilding it: [32, 96, 192, 320] != [32, 64, 96, 128]
  deep graph: a second pass adds one copy of the true gradient: 96 != 64
  an untracked parent contributes nothing across passes: 36 != 24
Total tests: 131, passed: 128, failed: 3.
```

`[32, 96, 192, 320]` 正是"第 n 遍多推 n-1 份"的形状，与外部报告的
`4 → 12 → 24 → 40` 同源（本仓库的复现用两层 `square`，量级更大）。

**一条被这次破坏验出来的弱判据**：起初第一条用例用单节点图 `square(x)`，去掉清理后
仍然绿（单节点时输出缓冲本来就被种子覆盖）。改成两层图后才红。已写进用例注释。

## 2. G14 通用 `catch` 丢 payload

改前：`catch { e => e.to_string() }` → `walkzzz/torch/core.TorchError.InvalidArgument`。
改后：`InvalidArgument: matmul expects rank-2 tensors`。

实现：`impl Show for TorchError`（转调 `to_str`）+ 固有方法 `TorchError::to_string`。
`impl` 单独存在时不能当方法调（MoonBit 报错原文：`impl cannot be invoked directly as method
unless explicitly promoted via extend`），所以两者都留，文案只有 `to_str` 一个主人。

定向破坏（把 `to_string` 体换成占位串）：

```
BREAK=b rc=2 sha_restored=True
  generic catch keeps the sentence and the reason: "TorchError.placeholder" != "InvalidArgument: ..."
  every variant prints its own prefix, not just the name: "TorchError.placeholder" != "ShapeMismatch: a"
  Show and to_str agree on an empty reason: "TorchError.placeholder" != "InvalidArgument: "
Total tests: 49, passed: 46, failed: 3.
```

## 3. G08 `ignore_index`

`cross_entropy` / `nll_loss` 各加 `ignore_index? : Int32 = -100`：命中样本不计入均值、
不产出梯度（整行零缓冲），均值除以存活数；全部命中抛 `InvalidArgument` 而不是 `NaN`。

**为什么默认 `-100` 是安全的**：`class_index` 只接受 `[0, C)`，`-100` 永远不是合法类别，
所以不传参的老调用逐字节不变（用例 `the default ignore_index keeps the old answer` 直接对拍）。

RED → GREEN：

| 步骤 | 命令 | 结果 |
|---|---|---|
| GREEN | `moon test -p ops` | `Total tests: 351, passed: 351, failed: 0` |

定向破坏（`valid_d` 换回 `n.to_double()`，即"只跳过计数、照旧除以 N"）：

```
BREAK=c rc=2 sha_restored=True
  cross_entropy: a padded row leaves the loss and the gradient alone: 0.2038... != 0.4076...
  cross_entropy: the mean divides by the surviving samples: 0.2038... != 0.4076...
  nll_loss: a padded row leaves the loss and the gradient alone: 1 != 2
  ignore_index can name a real class, and then that class is padding: 0.5493... != 1.0986...
Total tests: 351, passed: 347, failed: 4.
```

## 4. 本轮没做什么（诚实边界）

- `reduction` / `label_smoothing`：要改返回值语义（标量 → 张量），单独一版做。
- G02（原地写保护 / version 计数）、G03（matmul ND）、G04（dtype 提升）、G05（f64 存储）、
  G06（二进制 checkpoint）、G07（CUDA 标签）、G10（RMSNorm/RoPE/GQA）、G11/G12/G13、
  G15–G27：本轮未动。
- `backward` 仍不释放图结构本身（`parents` 不置空）：只清 `grad`，`graph_size` 不变。

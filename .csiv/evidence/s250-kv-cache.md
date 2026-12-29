# S250 / 0.1.404 — KV cache 与增量解码（G10 后半之一）

- 任务：`S250`，风险档位 `M`，线 `src`，版本 `0.1.404`
- 外部输入：`D:\forPycharm\mtorch-缺口总清单-0.1.397.md` §G10（解码相关）
- 结论一句话：解码不再是「每个 token 重算整个前缀」；判据是**逐 token 走缓存 == 整段一次性
  causal 前向**，8 处定向破坏 8 杀。全仓 1543 → 1548。

## 1. 为什么这不是性能优化

没有缓存时唯一的写法是每次调用都把整段前缀当输入再算一遍，或者调用方自己维护一对不断拼接
的 k/v。前者把「位置」的语义绑死在调用方手里（`offset` 得自己算），后者在项目侧重写一遍
注意力。两者都不是「慢」，是**解码写不出来**。

## 2. 形状与状态

`KVCache` 存 `[B, H, S, Dh]`，`S` 每次 `append` 增长：

| 状态 | 表示 |
|---|---|
| 还没追加 | `keys = None`（不是 `[B,H,0,Dh]`：`B` 要等第一次 `append` 才知道） |
| 已追加 | `Some(k)`，`len()` = `k.shape[2]` = 下一个 token 的绝对位置 |

`B`/`H`/`Dh` 由第一次 `append` 钉死；之后不一致就拒。理由是错的缓存与对的缓存在形状上
分不开——混了两种几何的缓存给出的答案是「可读的数」，没有任何形状错误会报出来。

## 3. 唯一的强判据

```
逐 token 走缓存（T = 1，append 一次）  ==  整段 apply(x, causal=true)
```

这条同时管住五种错法，它们的形状全都合法：

| 错法 | 表现 | 谁抓的 |
|---|---|---|
| 忘了 append | 每步都只看当前 token | 逐 token 对拍（M1） |
| `past` 写成 `past + row` 的一半（`col <= past`） | 当前 token 看不到自己 | 逐 token 对拍（M2） |
| 对齐只用 `row`，忘了 `past` | 只看得见第 0 个 key | 逐 token 对拍（M3） |
| 每步 `reset` | 与「忘了 append」同形 | `len()` 与恢复用例（M4） |
| 全部放行（看不到未来这层约束） | 因果失效，答案「更准」 | 逐 token 对拍（M6） |

`causal=true` 不能直接传下去：它按 `S = T` 造 `col > row`，而解码时 `S = past + T > T`。
这不是「实现细节」，是 4d 核的契约写在 `T > S` 就拒的那一条上（M8 证明传下去会死两个用例）。

## 4. padding 掩码的轴长

`keep` 是 `[past + T]`，覆盖**整条** key 轴，不是 `[T]`。prefill 的左侧 padding 必须在
后续每一步仍然被屏蔽；一个只覆盖 `T` 的掩码会在第二步起把 padding 放进来，而形状检查
不会说话——所以这里按 `total` 校验并给出「要几位」的报错。

`keep` 与因果对齐是**合取**：任一侧挡掉全部 key 就拒（`cached attention leaves query row
0 with no key`），理由与 `sdpa_4d` 相同——softmax 对全空行返回均匀分布，那是「什么也没看」
的平均值。

## 5. 定向破坏（8 处，8 杀）

| # | 破坏 | 杀 | 打死的用例 |
|---|---|---|---|
| M1 | `append` 只留最新一步 | 2 | 逐 token 对拍、梯度 |
| M2 | 对齐用 `col <= past` | 2 | 逐 token 对拍、prefill |
| M3 | 对齐用 `col <= row` | 2 | 逐 token 对拍、prefill |
| M4 | `reset` 什么都不做 | 1 | 形状/空读/几何守卫 |
| M5 | 批次守卫删掉 | 1 | 同上（批次冲突那一段） |
| M6 | 对齐全放行 | 2 | prefill、梯度 |
| M7 | `keep` 掩码丢弃 | 1 | 掩码跨轴 |
| M8 | 传 `causal=true` 代替对齐掩码 | 2 | 逐 token 对拍、prefill |

无 PATCH-MISS、无 SURVIVED：8 条断言的强度与实现一一对应。

## 6. 复现

```powershell
cd D:\forMoonbit\torch.mbt
moon test                                      # 1548 / 1548
moon test -p walkzzz/torch/nn                  # 219 / 219
moon check --deny-warn
pwsh -NoProfile -File scripts/quality_gate.ps1 -QualityOnly   # 37 / 37
```

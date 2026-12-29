# S251 / 0.1.405 — 分组查询注意力（GQA）

## 缺口

G10 三条：decoder 层（0.1.403）、增量解码（0.1.404）、GQA。前两条把 `kv_heads == heads`
写死了；而 Llama-2 70B / Llama-3 8B 的权重都是 64/8、32/8。**缓存省下的内存正好是
`heads / kv_heads` 倍**——不接 GQA，省下来的那部分是别人的数。

## 判据（哪条会红）

| 判据 | 用例 | 被它杀掉的错法 |
|---|---|---|
| `kv_heads == heads` 逐位不变 | `s251 kv_heads == heads is bit-identical` | 展开路径在 `group = 1` 上走偏，所有既有模型被动一次 |
| 映射连续而非平铺 | `s251 grouped attention gives each query head...` | 对 head 轴直接 `repeat`（平铺） |
| k/v 投影收窄 | `s251 ... narrower by the group size` | `kv_width` 仍按 `heads * head_dim` |
| GQA 下解码恒等式 + 缓存行数 | `s251 a grouped layer decodes through a kv_heads cache...` | 先展开再 append（省内存点被抹掉）、读取时用错头数 |
| 构造期三条守卫 | `s251 grouped constructor refuses...` | 去掉整除/正数判定（截断除法让 6/4 得 1） |
| 缓存头数与层不匹配必须拒 | `s251 a cache shaped for the query heads is refused` | 用 `heads` 建缓存却被放行 |

## 实现里两处非显然的选择

1. **`expand_kv_heads` 先拆轴再重复**。`@ops.repeat` 对给定轴是平铺语义
   （`[k0,k1]` × 2 → `[k0,k1,k0,k1]`），直接对 head 轴重复得到的正是要排除的平铺布局。
   拆成 `(kv_heads, 1)`、重复那个 1、再合并，才得到 `[k0,k0,k1,k1]`。
2. **缓存存未展开的 k/v**。`apply_cached` 先 `append` 再对读出的 `keys()/values()`
   做展开；顺序反过来形状照样合法，只是把 GQA 的全部收益丢掉。

## 定向破坏

8 处，8 杀（首轮 M1 = PATCH-MISS、M2 = COMPILE-ERROR，按「编译失败不算杀」重写后全杀）：

| # | 破坏 | 结果 |
|---|---|---|
| M1 | 对 head 轴直接 `repeat`（平铺） | killed（逐头对拍） |
| M2 | `group` 偏一 | killed |
| M3 | 先展开再 `append` | killed |
| M4 | `kv_width` 按 `heads * head_dim` | killed |
| M5 | 删整除守卫 | killed |
| M6 | 删 `kv_heads` 正数守卫 | killed（除零） |
| M7 | 只展开 k、不展开 v | killed |
| M8 | 读缓存时用 `heads` 当 `kv_heads` | killed |

## 退出

`nn` 219 → 225；全仓 1554/1554；门禁 37/37。

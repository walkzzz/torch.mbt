# S221 — `ir/shape_infer.mbt`：三个「只有输入挑得太好才沉默」的守卫

版本：0.1.374　任务：S221　日期：2026-12-27

## 起点

`ir/shape_infer.mbt` 此前从未进过变异扫描（`.csiv/变异.jsonl` 只有 core / nn / ops / train 的包），
它 565 行里 93 行含比较运算符，是 shape 契约唯一的静态判据所在。

```
python <skill>\scripts\变异.py . --files ir/shape_infer.mbt \
  --cmd "moon test --target native" --syntax-cmd "moon check --target native" \
  --max 14 --seed 232 --write
```

结果：`candidates 68 / sampled 14 / killed 11 / survived 3 / invalid 0 / MS 0.7857`。

三个 survivor 全部不是等价变异——它们的错答案都能被调用方看见：

| 行 | 变异 | 位置 | 为什么既有用例看不见 |
|---|---|---|---|
| 141 | `!=→==` | gather 的非轴越界守卫 `if k != d && index[k] > data[k]` | 既有用例只让**被 gather 的那根轴**变宽（那是合法的），非轴加宽一次都没试过 |
| 262 | `*→/` | conv2d 的 numel 连乘 `total = total * d` | 既有用例的输出元素数都装得进 cap，除法和乘法的结果一样「不超过」 |
| 400 | `==→!=` | stack 的轴插入 `if k == d { push 2 }` | 既有用例是 `[2,2] + [2,2]`，方形操作数让「2 插哪儿」不改变结果 `[2,2,2]` |
| 69 | `>=→>` | `dim_of` 的轴上界 `if d < 0 \|\| d >= rank` | 越界轴一律用 `7` 这种远值；`d == rank` 这个边界没人试过（全采后才出现，见后文） |

## 修法（新增 `ir/shape_infer_gaps_sprint221_wbtest.mbt`，4 条）

1. **stack**：操作数 `[2,3]`，三个插入位置都断（0 / 1 → `[2, 2, 3]`，2 → `[2, 3, 2]`）。
   方形操作数会让这条判据失效，所以操作数**必须**不是方形。
2. **gather**：两侧都断——被 gather 轴加宽合法（`[2,3]` + 索引 `[2,5]`，`dim=1` → `no error`），
   非轴加宽被拒且点名（`[3,2]` 索引 → `ShapeMismatch: gather index axis 0 is 3, wider than the data's 2`）。
   反向着色很重要：`k != d → k == d` 会让**合法**输入被拒、**非法**输入被放行，只断一侧会漏掉一半。
3. **conv2d**：`2 * 2 * 32768 * 32768 = 2^32`，每个因子都远低于 2147483647，只有连乘能看见；
   断的是 cap 文案 `conv2d output needs 4294967296 elements, above the 2147483647 limit`。
   另加一条装得下的（`[1,1,4,4]` × `[1,1,3,3]`）证明拒绝与「图本身不合法」无关。
4. **`dim == rank`**（`Transpose` 的 `dim1 = 2`，rank 2）：断 `dimension 2 out of range for rank 2`；
   负端 `-rank` 归一为 0 仍合法。守卫放到 `>` 时不是换一句话，而是 `shape[rank]` 越界读——用例名
   把这件事写在标题里（"refused by name, not by an index fault"）。

### 一个必须记下的构造坑

conv2d 的声明形状走 `add_node`，而 `add_node` 自己就按 numel 拒收（S68 加的）：
声明真实输出 `[2,2,32768,32768]` 时**图根本建不起来**，测到的是 `add_node` 而不是 infer 的连乘守卫。
所以用例声明一个装得下的假形状 `[1,1,1,1]`，再直接调公开的 `Graph::infer_shapes`——
`verify` 不合适，它会先比声明与推断，把这条变成 `ShapeMismatch`，掩盖 cap 守卫。

## 负向证明（三处定向破坏，各跑一次）

| 破坏 | 结果 |
|---|---|
| `k != d` → `k == d`（141） | 红在 `shape_infer_gaps_sprint221_wbtest.mbt:50`，`"ShapeMismatch: gather index axis 1 is 5, wider than the data's 3" != "no error"` |
| `total * d` → `total / d`（262） | 红在 `:72`，`"no error" != "InvalidArgument: conv2d output needs 4294967296 elements, above the 2147483647 limit"` |
| `k == d` → `k != d`（400） | 红在 `:40`，`"[2, 2, 2]" != "[2, 2, 3]"` |
| `d >= rank` → `d > rank`（69） | 红在 `:73`，而且是 **PanicError**（守卫放到 `>` 后 `shape[rank]` 越界读）；`moon test` 的 `Active test at executable exit` 点名该用例 |

四次还原后 `SHA256 86C87AC5375744D15168D21F457780721D8FE8582A8F14CE178A8312587EF492`
与破坏前逐字节一致；复跑 `moon test --target native -p walkzzz/torch/ir` = 209/209。

## 全量复扫与第 4 个 survivor

`--seed 232` 的 14 个只截到 3 个。按「被截断的面不能当清洁证明」全采 68 个（`--seed 233 --max 68`）：

- 修前：`sampled 68 / killed 66 / survived 2 / MS 0.9706`，多出来的 survivor 是
  **`ir/shape_infer.mbt:69` 的 `d < 0 || d >= rank`（`>=→>`）**——`dim_of` 的轴上界。
  既有用例的越界轴一律用 `7` 这类远值，`d == rank` 这个**边界本身**没人试过；
  顺序也值得记：14 个采样先给出 3 个，第 4 个只在全采后出现，**截断确实藏住了它**。
- 修后：`sampled 68 / killed 67 / survived 1 / MS 0.9853`，唯一 survivor 是 `:533`。

### `:533` 为什么记「不可达」而不是「缺口」

`Graph::infer_shapes` 里的 `if idx < 0 || idx >= values.length()` 是 `values[idx]` 的索引安全边界。
S185 的注释同时说明了它为何结构上不可达：`add_node` 追加节点时就拒同样的引用，
`graph_from_json` 也走 `add_node`，而 `Graph` 只能经 `add_node` 构造。所以 `>=→>` 存活是
**按公开 API 不可达**，不是判据缺口。补后门用例（在 wbtest 里直接拼一个引用越界的 `Graph` 结构体）
会把「内部代码未来可能写坏」当成对外契约来钉，也会造出第二份合法性判据（规则 13①）。
处理方式：写进本文件与 CHANGELOG，不写用例、不记待办。

详见 `.csiv/变异.jsonl` 的 `ir/shape_infer.mbt` 两行（`0.9706` 与 `0.9853`）。
同批扫过而干净的文件：`ops/index.mbt`（31 候选、采 12、12 killed、MS 1.0）。

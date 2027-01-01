# S321 / 0.1.474：`einsum` 不再白拷一遍（`scores` 15.1x、`attn @ v` 9.8x）

- 版本：0.1.474（tag `v0.1.474` → `994f30b`；claim `34988dc`、bump、release 同一链）
- CI：`53103008265` success；Release：`53103008138` success；注册表 `latest_version = 0.1.474`
- 线：`src`；下一号：0.1.475

## 1. 上一版的归因是错的

0.1.473 记的是「`einsum` 每次调用约 90 µs 固定开销，来源大概是 spec 解析 / `EinsumPlan` /
分配」。写 `cmd/einsumcost` 逐段量同一次 `scores` 调用（97.6 µs 那次）：

| 段 | 单次 |
| --- | --- |
| 最小形状的完整 `einsum`（scan / plan / 分配 1 个元素 / track 全含） | **4.6 µs** |
| `q.contiguous()`（768 元素） | 1.5 µs |
| `k.contiguous()`（8448 元素） | **63.7 µs** |
| 输出缓冲分配（176 元素） | 0.28 µs |
| 操作数缓冲分配（8448 元素） | 4.8 µs |

固定成本只有 4.6 µs，不是 90。**65 µs（69%）是 `contiguous()`。**

## 2. 真凶

```moonbit
pub fn Tensor::contiguous(self : Tensor) -> Tensor {
  self.copy()          // 不判断 is_contiguous()
}

pub fn Tensor::copy(self : Tensor) -> Tensor {
  Tensor::from_data(self.data.copy(), ...)   // 拷第一遍
}

pub fn Tensor::from_data(data, shape, ...) {
  let buf = Array::make(n, 0.0)
  for i, v in data { buf[i] = dtype.cast_value(v) }   // 拷第二遍 + 逐元素舍入
}
```

一次「确保连续」= **两遍全量拷贝 + 两份 buffer**。`einsum` 对两个操作数各调一次。

## 3. 修法（一行判断，在调用点）

```moonbit
let ac = if a.is_contiguous() { a } else { a.contiguous() }
let bc = if b.is_contiguous() { b } else { b.contiguous() }
```

不改 `contiguous()` 本体：它返回新对象这件事被 `ops/contiguous_grad_sprint279_wbtest.mbt`
的既有约定依赖（「`contiguous()` 悄悄变成叶子」），要单独一版探清。

## 4. 实测（同进程交替 A/B，两份二进制，各 5 轮取最小）

| 桶 | 0.1.473 | 0.1.474 | 倍数 |
| --- | --- | --- | --- |
| `scores` | 94.4 µs | **6.26 µs** | **15.1x** |
| `attn @ v` | 92.4 µs | **9.44 µs** | **9.8x** |
| 两桶 / 8 层折算 | 1.96 ms/token | **0.16 ms/token** | 12x |

与 0.1.472 的生产线对比：`scores` 112.3 → 6.26 µs（**17.9x**）。0.1.473 的八列快路只值
1.19x，正因为它省的那部分本来就不是主要成本——两个版本叠起来才成立。

## 5. 判据（`ops` 580 → 582，全仓 native 1905 → 1907）

`ops/einsum_contiguous_sprint321_wbtest.mbt`：

| # | 测什么 |
| --- | --- |
| 1 | 输出与输入不共享缓冲：写输出不改输入，前向不改写输入（16 个元素逐一比对） |
| 2 | 生产路径 == oracle == 「显式先 `contiguous()` 再算」三者逐位（第三者是修复前的实际输入形态） |

## 6. 定向破坏：2 处，1 杀——第二处是刻意记录

| 破坏 | 结果 |
| --- | --- |
| 右侧操作数误用左侧（`let bc = ac`） | **15 杀**（形状错、数值错） |
| 判断写反（连续时反而拷） | **0 杀**（582 条全绿） |

第二行不是失败，是结论：**纯开销改动无法被语义判据守**。数值一模一样，红绿什么都抓不到。
所以本版证据只能是交替 A/B 与成本分解表——这也是为什么先写 `cmd/einsumcost` 再动手。

## 7. 留下的东西

- `cmd/einsumcost`（新增，永久）：分解表可复跑，`moon run cmd/einsumcost --target native --release`。
- `docs/limits.md` 两条：① 纠正 0.1.473 的归因；② `Tensor::contiguous()` 是 `copy()` 的同义
  词，且**对真正非连续的 strides 只拷数据、不按 strides 重排**——本仓张量全连续（`transpose`
  等一律物化），这条缺陷至今没触发，所以「连续就不拷」在当前仓里等价于「永远不拷」。
- `docs/roadmap.md` Phase 52。

## 8. 下游

无需改代码，`moon add walkzzz/torch@0.1.474` 即得。`einsum` 的签名、语义、梯度都没变。
`no_grad` 与否也不影响这次收益（省的是拷贝，不是梯度记录）。

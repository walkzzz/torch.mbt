# S324 / 0.1.477 —— 一次「拷贝」里藏着的第二份缓冲

## 这一版改了什么

`Tensor::copy` 一直是：

```moonbit
let out = Tensor::from_data(self.data.copy(), self.shape, dtype=self.dtype, ...)
```

读起来是一次拷贝，跑起来是**两次**：`self.data.copy()` 分配并写一遍，`from_data` 再
`Array::make` 一份、逐元素 `cast_value` 再写一遍。12 MiB 的张量上，同一块数据被分配两次、
全量写两次。

现在是直接构造：

```moonbit
let n = @core.numel(self.shape)
if n != self.data.length() { raise @core.ShapeMismatch(...) }
let out = {
  id: @core.fresh_id(),
  shape: self.shape.copy(),
  strides: @core.contiguous_strides(self.shape),
  data: self.data.copy(),
  dtype: self.dtype, device: self.device,
  requires_grad: self.requires_grad && @core.is_grad_enabled(),
  grad: None, grad_fn: None, parents: [], parent_versions: [],
  version: 0, name: "",
}
```

**逐位等价**：本仓每条构造路径（`from_data` / `from_data_unchecked`）在写入时都已经做过一次
`dtype.cast_value`，所以 `self.data` 里存的就是 cast 之后的值，`cast_value` 再作用一次是**恒等**。
省掉的只有那份多余缓冲。

## 为什么先量后改

`cmd/f32prefill` 的分配探针，`[2048, 768]` = 1,572,864 个 `double` = 12 MiB：

| 操作 | 时间 |
| --- | --- |
| `Array::make(n*k, 0.0)` 只填零 | **3.5–4.4 ms** |
| `Tensor::from_data(flat, [n,k], F64)` | 6.2 ms |
| `Tensor::copy`（旧路） | **15.0 ms** |
| `Tensor::transpose(0, 1)` | 10.8–16.4 ms |

结论：**`copy` 与 `transpose` 同价**——转置 kernel 不是瓶颈，瓶颈是「分配 + 全量写」本身就在
10 ms 以上。一次多余的全量写就是白烧一半。

## 数字

同进程交替量（`cmd/ltbench` 尾部新增 `ltb_copy_old` / `ltb_copy_new`，两条路各 5 轮取最小；
跨进程绝对值一概不采信）：

| 张量 | 旧路 µs | 新路 µs | 新/旧 | 旧 GB/s | 新 GB/s |
| --- | --- | --- | --- | --- | --- |
| `[2048, 768]` f64 = 12 MiB | 11666 | **4557** | **0.39x** | 2.16 | 5.52 |

产品路径（`cmd/f32prefill` 的 `w.copy()` 探针，同一台机器）：**14964 → 4275 µs = 3.5x**，
带宽 1.6 → 5.5 GB/s。

顺带一个反直觉的数：新 `copy`（4275 µs）比 `Tensor::from_data`（6178 µs）还快——后者要多跑
一遍逐元素 `cast_value` 循环，前者用 `Array::copy` 整块搬。

## 判据

`tensor/copy_identity_sprint324_wbtest.mbt` 4 条：

1. 整块逐位相同（64×96，非平凡尺寸，逐元素 `!=` 计数为 0）
2. F32 张量的取整值原样保留，且与「再 cast 一遍」的结果一致（这正是旧路多做的那次写）
3. `strides` 等于 `contiguous_strides(shape)`、`name` 保留（绕开 `from_data` 就绕开了这两处的计算）
4. 一致形状不抛（同时守住签名里的 `raise`）

`tensor` 169 → **173**；全仓 native 1913 → **1917**。

## 定向破坏（4 处，全杀）

| 破坏 | 结果 |
| --- | --- |
| `data: self.data.copy()` → `data: self.data`（共享缓冲） | 杀 1 条（`copy keeps its own buffer`） |
| `strides: contiguous_strides(self.shape)` → `contiguous_strides([shape[1], shape[0]])` | **panic**（rc=-1），1D 形状上 `shape[1]` 越界 |
| 同上换成 `strides: []` | 编译不过（类型层就挡住「strides 必须算」） |
| 校验 `if n != data.length()` 取反成 `==` | 杀 8 条 |
| `requires_grad: self.requires_grad && ...` → `false` | 杀 2 条 |

## 这一版否证掉的：f32 四行共用权重

在 `cmd/ltbench` 加了 f32 四行内核（16 个 `Float` 累加器）做同进程 A/B：

| rows | 4 | 8 | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- | --- |
| 四行/逐行 | 0.92x | 1.27x | 0.96x | 0.89x | 1.79x | 0.75x |

**方向完全不一致**。原因清楚：f32 权重只有 6.3 MB，整块驻在 L3，「每行重扫一遍」根本不是
DRAM 流量问题，四行块没有东西可省。这也解释 0.1.476 里 f32 两行版为什么在 rows 8/32 上反而
变慢（0.78x / 0.86x）。**f32 是 decode 的杠杆，不是 prefill 的杠杆。**

## 还没动的

`permute_data` 里那次 `Array::make(n, 0.0)` 填零（3.5–4.4 ms）在每个元素都会被覆盖的情况下一
纯浪费；绕开它需要 core 的免填零分配（`Array::unsafe_make_uninit`，要 `#trust_unsafe`），牵动
unsafe 口径，留单独一轮。

## 走过的弯路

- 上一版结尾在查 core 有没有免填零分配器时看到 `UninitializedArray::make` /
  `Array::unsafe_make_uninit` 就以为可以顺手用上；实际这条要 `#trust_unsafe` 块 + 
  `#warnings("+unsafe_operation")`，不是「省一次填零」能抵的改动面，所以本轮改走「少一次全量写」
  这条路——同样省一份 12 MiB，但完全不碰 unsafe。
- `Tensor::copy` 的签名带 `raise @core.TorchError` 但不能没有 raise 来源：去掉 `from_data`
  之后编译器直接报 `unused_error_type`。解法是把 `from_data` 那条形状校验显式搬过来，
  顺带登记进 `docs/errors.md`（门禁要求）。
- `cmd/f32prefill` 的探针一开始对 `w.copy()` / `Array::make` 直接 `ignore(...)`，两个都会 raise，
  编译不过；改成 `catch { _ => () }`。

# S193 — 两层 dropout 丢同一批位置

- 版本：0.1.349
- 发现阶段：pre-release
- 严重度：major（多 dropout 层模型的噪声相关性恒为 1，正则化静默失效，无报错）

## 缺陷

`nn/dropout.mbt` 的 `Dropout::new` 用 `@random.Rand::chacha8()`（不带种子）建流。
`chacha8()` 让每个实例从同一出发点开始，所以：

```moonbit
let x = @tensor.ones([64])
let a = Dropout::new(0.5).apply(x)
let b = Dropout::new(0.5).apply(x)
// a.data 与 b.data 逐位相同：同样 32 个位置被置 0
```

实测（修前）`failed: two Dropout(0.5) layers dropped the same 32 positions`。

## 为什么是缺陷而不是设计

`Dropout` struct 上有一段注释解释过流的归属：

> One stream per layer, advanced by each draw. `Rand::chacha8()` builds a *fixed*
> stream, so constructing one per call would hand every forward pass the same
> mask -- a dropout that never moves.

这段注释把 `chacha8()` 的固定起点当成**必须在实例内保存流**的理由，只覆盖了
「per forward pass」；「per layer」这一维没被考虑。结果：

- 同一层连续两次前向 ✓ 不同（流在推进）。
- 同一模型的两个层 ✗ 完全相同（两条流起点相同）。

dropout 的全部意义是**独立**噪声。两层同步 = 一层的两倍宽度，方差不是两层叠加，
而是把同一批位置抹掉两遍。`Sequential::new([Dropout::new(0.5), ..., Dropout::new(0.5)])`
这类模型一直在退化，且不报错、不偏差 loss 数量级——只是更差。

`docs/usage.md` 当时写的是「每层持有一个随机流」，写的是意图，代码没做到。

## 修

```moonbit
pub fn Dropout::new(p : Double, seed~ : Int32 = -1) -> Dropout raise @core.TorchError {
  ...
  let key = if seed >= 0 { seed } else { -1 - @core.fresh_id() }
  { p, training: true, rng: @random.Rand::chacha8(seed=@tensor.seed_bytes(key)) }
}
```

- **约定与 `Linear::new` 一致**：`seed >= 0` 复现，默认 `-1` 派生新流。这样「带种子的
  模型可精确重建」「不带种子的层互相独立」两个都有。
- **派生键落在负半轴**（`-1 - fresh_id()`），因此调用方显式传的正 seed 永远撞不上它。
- `@core.fresh_id()` 是 Tensor id 的同一个全局计数器，不需要新状态。
- `@tensor.seed_bytes` 由 `fn` 提升为 `pub fn`：32 字节密钥是 `chacha8` 的性质，不是
  tensor 包的私有细节，`nn` 构造有状态层的流要用同一个形状。

## 测试

`nn/dropout_stream_sprint193_wbtest.mbt`（5 条 / 11 组断言）：

1. 两层不共遮罩（缺陷本身）。
2. 十层两两不同（一对可能碰巧相同，矩阵才说明「每层都有」）。
3. `seed=3` 两次复现、`seed=3` 与 `seed=4` 分离（可重建的那一半）。
4. 单层两次前向仍推进（修法不能把「per instance」退化成「per call」）。
5. `p=0` 恒等、`NaN` 仍被 `[0, 1)` 守卫拒（新参数没在旧判据上开口子）。

## 兼容性

默认构造的 `Dropout` 遮罩序列与旧版不同（旧版所有实例共享一条流）。模型权重不受影响；
需要逐位复现旧行为的调用方不存在合理用法（旧行为就是缺陷）。1333 → 1338。

## 门禁

- `quality_gate.ps1 -QualityOnly`：29/29。
- `moon test --target native`：1338/1338。
- `check_release_tags.mjs`：`ok: true`（首次 `ok: false`——`--row` 里的反引号被 PowerShell
  当转义吃掉，表格行断成两行；`release-tags.md` 已修复，见复盘）。
- `moon publish`：`Server status: 200 OK`。

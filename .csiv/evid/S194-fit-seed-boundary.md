# S194 — `fit(seed=)` 只决定批序：可复现性的真实边界

- 版本：0.1.350
- 发现阶段：pre-release
- 严重度：minor（行为无误，缺的是契约；但用户据此做出错误假设的代价高）

## 缺陷（契约缺口）

`fit(seed = 42)` 跑两次，含 `Dropout` 的模型得到**不同**权重：

```
test "a seeded fit of a dropout model should reproduce" failed:
  weights diverged between two seed=42 runs
```

`fit` 的 `seed` 自始至终只用于批序（`seed + row` 打乱），从不进模型。随机层的流属于层自己。

## 为什么现在才暴露

S193 之前，**所有** `Dropout` 共享同一条固定流（`chacha8()` 同起点）。那时两次运行确实一致
——但一致的原因是「层与层也一致」这个缺陷，不是 seed 起了作用。S193 把流拆成每实例一条，
层间不相关了，两次运行也就分叉了。

**「碰巧可复现」是碰撞的另一面。** 修好碰撞，碰巧一起消失。这不是回归，是边界现形。

## 处置：不改行为，把边界写成契约

没有在 `Module` trait 上加 `reseed(self, seed)`。理由：

1. 「重置某层的随机流」不是模型的属性，是运行时的操作，塞进 `Module` 会让每个外部 impl
   都要考虑它（`pub(open) trait` 自 S187 起可被包外实现，加方法是破坏面）。
2. 即使有 `reseed`，`fit` 也没有一个自然的位置决定「该给它什么种子」——层序在 `Sequential`
   里是数组序，但它不是 `Module` 契约的一部分。

可用的路已经存在：`Dropout::new(p, seed=…)`（S193 加的，与 `Linear::new` 同约定）。

## 交付

1. `train/fit.mbt`：docstring 新增一段，写明 `seed` 只管批序、不管模型，并指向两半用例。
2. `docs/usage.md`：训练示例后加同一段（中英文口径一致），给出 `Dropout::new(p, seed=)` 写法。
3. `docs/limits.md`「训练语义」表新增一行，含上面两条「为什么不加 reseed」的理由。
4. `train/dropout_repro_sprint194_wbtest.mbt`（2 条）：
   - **无种子 dropout → 两次分叉**（`assert_false`：把边界本身变成用例，一旦哪天"变好"了会红）。
   - **带种子 dropout → 两次权重逐位相同**（`assert_true`：承诺确实可达）。

## 门禁

- `quality_gate.ps1 -QualityOnly`：29/29。
- `moon test --target native`：1340/1340。
- `check_release_tags.mjs`：`ok: true`。
- `moon publish`：`Server status: 200 OK`。

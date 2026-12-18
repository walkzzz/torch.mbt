# 形式化证明（Lean 4）

版本：0.1.148

`formal/` 是一个独立的 Lean 4 工程，把 MoonBit 实现在内核里**默认成立、却从未被写下来**的几条前提变成定理。它不依赖 Mathlib，冷构建约 5 秒，`omega` + 结构归纳即可判定。

## 为什么证明的不是「张量代数」

`Tensor` 的算术是 IEEE `f32`：加法不满足结合律，`(a+b)+c ≠ a+(b+c)` 在真实数据上随时会发生。因此「证明 `f32` 是环」只会证明一件代码没做的事。这里选择的是**恰好精确成立**的四组命题：

| 模块 | 对应 MoonBit | 定理 |
|---|---|---|
| `MTorch/Shape.lean` | `tensor/tensor.mbt`、`tensor/view.mbt` | `offset_lt_numel`：越界不可能发生在一个合法索引上；`strides` 与维度一一对应；最内维 stride 为 1 |
| `MTorch/Clip.lean` | `optim/clip` | 裁剪结果落在 `[lo, hi]`；裁剪幂等；区间内值原样通过；两个端点是不动点 |
| `MTorch/Accum.lean` | `train/accum.mbt`、`train/batching.mbt` | 梯度累加与顺序无关（`gsum_append`、`gsum_reverse`）；逐片加权等于对整和加权（`gsum_weighted`）；`drop_last` 保留不超过 `n` 行、丢弃不足一批 |
| `MTorch/Softmax.lean` | `ops/norm.mbt` | 分子同乘 `k` 则分母同乘 `k`，定点缩放不改变权重；单类行必然归一 |

共 16 条定理，无 `sorry`、无 `axiom`。

## 与本项目的对应关系

三条最直接：

1. **`offset_lt_numel`** 是每个 kernel 展平多索引时的义务。证明对形状与索引同时归纳，只用到「每一维都小于对应维度」这一前提，没有额外假设。
2. **`clip_idempotent`** 是断点续训的前提之一：恢复后再裁一次，步长不会变。0.1.150（S4）要断言的「续跑与不断跑逐位一致」在这里有算术依据。
3. **`gsum_weighted`** 是梯度累加的核心：`weighted = loss * size / count` 之所以正确，是因为「逐片缩放再求和」等于「求和再缩放」——等片损失下，切片一步与整批一步同值。0.1.151（S5）会把这条从等价扩展到「带统计量的层不等价」的量化结论。

## 构建与核验

```bash
cd formal
lake build                       # 期望以 Build completed successfully (12 jobs). 结束
cd ..
node scripts/check_formal.mjs --self-test
node scripts/check_formal.mjs    # 静态：文件齐、工具链钉住、无 sorry/axiom
node scripts/check_formal.mjs --build   # 额外真编译
```

`lean-toolchain` 钉在 `leanprover/lean4:v4.36.0`，本机 elan 直接命中该工具链，无需联网。静态部分已进 `quality` 作业：`sorry` 或 `axiom` 会让 CI 失败，不需要 CI 机器上装 Lean。

## 实测记录

| 项 | 结果 |
|---|---|
| `lake build` | `Build completed successfully (12 jobs).`，冷构建 4.9 s ~ 5.6 s（含四个模块与根模块） |
| 定理数 | 16 |
| `check_formal.mjs` | `ok: true`，`lakeBuild.ok: true` |
| `sorry` / `axiom` | 0 |

## 边界

- 不含浮点误差模型：`f32` 的舍入不在证明范围内，跨后端一致性仍由测试保证。
- 不含自动微分正确性：链式法则的完整形式化需要实分析库，本项目用 `gradcheck` 的有限差分对拍承担这一职责。
- 不含 IR 规划器/执行器：那部分由 `ir/*_wbtest.mbt` 的行为测试覆盖。
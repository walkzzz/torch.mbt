# S222 — `optim/` 第一次进扫描：`norm + 1e-6` 的减号写法会在亚 eps 区间反向放大梯度

版本：0.1.375　任务：S222　日期：2026-12-27

## 起点

`optim/` 整个包此前从未进过变异扫描（`.csiv/变异.jsonl` 只有 core / nn / ops / train / ir）。
两个入口各扫一遍：

```
python <skill>\scripts\变异.py . --files optim/scheduler.mbt \
  --cmd "moon test --target native" --syntax-cmd "moon check --target native" \
  --max 14 --seed 301 --write
python <skill>\scripts\变异.py . --files optim/sgd.mbt \
  --cmd "moon test --target native" --syntax-cmd "moon check --target native" \
  --max 20 --seed 302 --write
```

| 文件 | 候选 / 采样 | killed | survived | MS |
|---|---|---|---|---|
| `optim/scheduler.mbt` | 19 / 14 | 12 | 2（第 51、85 行 `<=→<`） | 0.8571 |
| `optim/sgd.mbt` | 20 / 20 | 18 | 2（第 163、224 行 `+→-`） | 0.9 |

## 一类：scheduler 的两条是**数值等价**，不补用例

`StepLR::lr` / `ExponentialLR::lr` 的 `if epoch <= 0 { return base }` 改成 `<= → <` 后，
`epoch == 0` 走进 `pow` 分支：

- `StepLR`：`k = 0 / step_size = 0`，`base * pow(gamma, 0)`；
- `ExponentialLR`：`base * pow(gamma, 0.0)`。

IEEE 下 `pow(x, 0)` 恒为 `1.0`（`gamma ∈ (0, 1]` 有限正数），于是结果与直接返回 `base`
**逐位相同**。负数 epoch 也一样：Int32 整数除法向零截断，`-1 / step_size = 0`。
任何输入都区分不出这两个实现 → 等价变异。补用例只能钉住「走了哪个分支」，那不是行为；
把它记成待办会让下一轮把同一个 survivor 再「发现」一次。

`revisit_if`：哪天 `lr` 改成按 epoch 连续插值（不再是阶梯除法），这两条立刻变真缺口。

## 另一类：sgd 的两条是**真缺口**，写契约级用例

`max_norm / (norm + 1.0e-6)` 的 `1e-6` 是把分母推离 0。改成减号后：

- `max_norm < norm < 1e-6`：`norm - 1e-6 < 0`，scale 变负 → 梯度**方向反了还被放大**
  （`norm` 越接近 `1e-6` 放大越多）。裁剪存在的理由是「把爆炸的一步压回预算内」，
  反向放大是它最不该做的事。
- `norm == 1e-6`：正好除以 0，整条梯度变 `inf`。

既有用例全部落在 `norm >> 1e-6` 的区域，加减 1e-6 的差别淹没在容差里——这正是
「输入挑得太好」的又一例。

### 判据写在契约层

新增 `optim/clip_epsilon_sprint222_wbtest.mbt` 三条，断的是**方向不变、结果有限、
幅度不超预算**，不是 `max_norm/(norm+eps)` 这个算式：

| 用例 | 输入 | 断言 |
|---|---|---|
| 全局裁剪 · 方向 | grad `5e-7`，`max_norm 1e-7` | 结果为正、`|g| ≤ 1e-7`（减号写法给 `-0.2`） |
| 全局裁剪 · 零点 | grad `1e-6`，`max_norm 1e-7` | 有限、非 NaN、为正、`|g| ≤ 1e-7`（减号写法给 `inf`） |
| 逐参数裁剪 · 方向与记账 | grad `5e-7`，`max_norm 1e-7` | 为正、`|g| ≤ 1e-7`、返回的范数 `≤ 1e-7`（不许虚报） |

不钉算式的原因：换成 `norm.max(1e-6)` 这类等价写法应当仍然通过。只钉零点也不行——
零点只挡住除以 0，挡不住「变负」，而变负覆盖的是整片亚 eps 区间。

## 负向证明

| 破坏 | 结果 |
|---|---|
| `sgd.mbt:163` `norm + 1.0e-6` → `-` | 163 → 161，两条红：`:55`（方向）与 `:67`（零点有限） |
| `sgd.mbt:224` 同一式子 → `-` | 163 → 162，红在 `:82`（逐参数方向） |

两次还原后 `SHA256` 与破坏前一致；复跑 `optim` 163/163。

## 复扫

修后 `optim/sgd.mbt` 全采 20 个：**20 killed / 0 survived，MS 1.0**。
`scheduler` 保持 12/14（两条等价，见上）。`optim` 160 → 163 条用例。

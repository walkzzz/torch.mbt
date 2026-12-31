# S306 — `ops.rms_norm`：组合型算子的融合路，以及「一条规则一个主人」（0.1.461）

> 任务号取 S306：0.1.454–0.1.460 的另一条线（perf/gate）已连用 s299–s305 六个证据文件，
> s304 也被它用在 0.1.459 上，同号会撞，故按 `.csiv/evidence/` 现有最大号 +1 顺延。

## 问题与方向

下游 `moonmind` 的解码循环里，归一化是每 token 每层都要跑一遍的：一层一次 hidden 归一化，
有的模型 q/k 前再各一次。而在 0.1.460 之前，RMSNorm 只有两种用法——`nn.RMSNorm`（0.1.446 起
自己带一份融合内核），或者调用方手拼六个算子：

```
mul(x, x) → mean_dim(·, -1, keepdim) → add_scalar(·, eps) → sqrt · → div(x, ·) → mul(·, weight)
```

手拼是对的，但每步都分配一个与输入同形的中间张量；解码形状 `[1, 1, d]` 下延迟主要由分配和
访存决定，六个中间张量就是六趟。

本版做两件事，第二件比第一件重要：

1. 把这条链收成 `ops.rms_norm(input, weight, eps~ = 1e-6)`，按「要不要图」分两条路：需要梯度走
   上面六步组合（反向继续由自动微分传播，不手写内核），不需要梯度走一趟扫描。
2. **同一个取整序列此前有两份实现**（`nn/rmsnorm_fused.mbt` 与新增的 `ops.rms_norm`），各自
   声明「逐位等价」。两份都有用例、都绿，改一处忘另一处就会悄悄分开。本版把内核收到 op 里，
   `nn.RMSNorm::apply` 直接调它，删掉 `nn/rmsnorm_fused.mbt`。

## 实现

`ops/rms_norm.mbt`：融合路要求与组合式**逐位相同**，因此照抄组合式的每一个取整点，而不是
「数学上等价」的写法——`x*x` 逐项取整、和对整张量 f64 累加结果取整一次、`/d`、`+eps`、
`sqrt`、`x/denom`、`*weight`，行内升序累加。第一版漏了「和先取整一次」，在 `[1, 2, 4, 6]` 上
差一个 f32 ulp；`ops/rms_norm_wbtest.mbt` 的 `atol = 0` 对拍就是为它写的。

路由：`tracked = @core.is_grad_enabled() && (input.requires_grad || weight.requires_grad)`，
`tracked || !input.is_contiguous()` → 组合路，否则融合路。空/退化形状（`d <= 0` 或
`numel == 0`）在融合路里显式交回组合式，错误文案保持 `mean_dim` 那一句，不会除零成 `NaN`。

## 复核：三条守卫为什么收在 op 入口上

这是本版价值最大的一段。合入前用一个临时探针（`ops/zz_probe_rms_wbtest.mbt`，跑完即删）让
**同一个调用**分别走两条路（组合路靠 `requires_grad = true` 强制），逐项对比返回或报错：

| 输入 | 组合路径 | 修前融合路径 |
|---|---|---|
| `BOOL` 输入 | `InvalidArgument: mul on a bool tensor is not defined: bool is a mask, not a number…` | `no error`，返回 0/1 量级的垃圾 |
| `I32` 输入 | `no error`（数值无意义） | `no error`（数值无意义） |
| `F32` 输入 × `F64` 权重 | `DTypeMismatch: operands have different dtypes: f32 vs f64` | `no error`，静默把乘积 cast 回 f32 |
| 权重 `[d, 1]`（`numel == d`） | 广播到**行**（另一层的意思） | 按行读 `wd[j]`（元素级）；两路给不同结果且都不报错 |
| 权重 `[1, d]` / `[d]` | 同一结果 | 同一结果 |

结论不是「融合路有 bug」，而是**入口守卫的位置错了**：把守卫当成「融合路的前置条件」，就等于
让「合法输入集合」依赖于「要不要梯度」——同一个调用会因调用方写没写 `requires_grad` 而成功或
失败。于是三条守卫落在 `ops.rms_norm` 自己的入口上，与走哪条路无关：

- 非浮点 → `rms_norm needs a float tensor, got {dtype}; convert it with to_dtype(f32) first`
- dtype 不齐 → `rms_norm weight must share the input dtype: {a} vs {b}`
- 权重形状只收 `[d]` 或 `[1, d]` → `rms_norm weight must be one row of {d} (shape [{d}] or [1, {d}]): got shape {shape}`

`numel` 不再是判据：`[d]`、`[1, d]`、`[d, 1]` 三者的 `numel` 都等于 `d`。

修完探针复跑：A/B/C/D/E 五组用例两条路的报错逐字一致。

一处放宽是被既有用例逼出来的：`nn/rmsnorm_fused.mbt` 删掉后，s291 的
`s291 rms_norm declines on non-default weight shape and mismatches` 变红，它断言 `[1, 4]`
权重经组合广播仍能出结果。这条是对的——`[1, d]` 与 `[d]` 的广播语义相同、扁平读也相同，于是
守卫放宽成「`[d]` 或 `[1, d]`」，`[d, 1]` 与 `[1, 1, d]` 仍拒，并在 op 测试里补了
「`[1, d]` 与 `[d]` 结果逐位相同」与两条被拒的形状。

## 测试

`ops` 525 → 531（新增 6 条：五形状 `atol = 0` 逐位对拍、全 1 权重、梯度落两侧、七条拒绝 +
三条守卫、`[1, d]` 与 `[d]` 等价、转置输入）；`nn` 274/274（s291 六条融合路用例一条未改即通过，
因为内核逐位相同）；`tensor` 169/169；全仓 `moon test` **1849/1849**；
`moon check --deny-warn` 默认与 `--target native` 均干净。

定向破坏 7 处，6 杀：

| 变异 | 结果 |
|---|---|
| M1 跳过 `eps` 有限非负守卫 | KILLED |
| M2 跳过浮点守卫 | KILLED（需全包跑） |
| M3 跳过 dtype 齐性守卫 | KILLED（需全包跑） |
| M4 权重判据退回 `numel` | KILLED（`RuntimeError: unreachable`，说明错读真的会崩） |
| M5 和不先取整 | KILLED |
| M6 丢掉权重乘 | KILLED |
| M7 去掉 `!is_contiguous()` 回退 | **SURVIVED → 判等价变异** |

M7 的判定不是「没杀掉就放过」：探针实测 `transpose(0, 1)` 与 `permute` 返回的张量
`is_contiguous() == true`，而 `tensor/tensor.mbt:4-6` 的结构体文档写明 `strides` 恒为 shape 的
连续步长——`Tensor::is_contiguous`（`tensor/tensor.mbt:185`）是
`strides == contiguous_strides(shape)`，因此该分支在当前张量模型下不可达。

工具坑一条：`moon test -p … -f "<glob>"` 与「改源文件后立刻跑」组合时，三次返回
`Total tests: 0`（rc=0），而同一变异单独跑 red、全包跑也 red —— 过滤 + 增量构建的时序问题。
破坏判定改走全包 `moon test -p walkzzz/torch/ops` 后才稳定。

## 性能

`moon run cmd/rmsnormbench --target native --release`，best of 5 × 20 iterations，
`mismatches = 0`（即融合路与组合式逐位相同）：

| 形态 | 组合式 | 融合路 | 倍数 |
|---|---|---|---|
| rows=1, d=768 | 0.0546 ms | **0.0041 ms** | 13.4× |
| rows=8, d=768 | 0.480 ms | **0.0573 ms** | 8.4× |
| rows=64, d=768 | 3.45 ms | **0.226 ms** | 15.3× |
| rows=2, d=2048 | 0.318 ms | **0.0417 ms** | 7.6× |

倍数随行数不单调（8 行的 8.4× 低于 1 行与 64 行），原因是组合路每个算子的固定开销在大形状上被
摊薄、而融合路在 8 行时还没摊满一个缓存行；这条不解释成缺陷，只记下来。

## 发版与过程记录

- **发版号一度被挡**：另一条线（perf/gate）从 02:14:07Z 起占着 `claimed = 0.1.460`，45 分钟无
  新提交。`claim_version.mjs` 只接受「要占的号 == `next`」，不能跳号，也没有 TTL/接管；直接改
  `docs/release-tags.md` 去抢 0.1.460 会与可能复活的对线撞号（AGENTS.md 明写的「两条线各自
  bump 同一号」事故形态）。处理是继续轮询而不是抢占——10:37:21 观测到对方把 0.1.460 发出、
  `claimed` 已清 `—`、`next` 变 0.1.461，随即 rebase 后 claim 0.1.461。**没有清理别人的占号。**
- **claim 提交上的 CI 红了一次**（`52887757104`，main `8d63e22`，job `Quality gates` 的
  `Error catalogue` 步）：那是本线 rebase 后的中间提交，`docs/errors.md` 还留着分支原写的旧消息
  （`rms_norm weight must match the last dim: got …`，比较 `numel`），而源里已经没有这句话，
  `check_errors.mjs` 的反向门按源文件查就红了。这条不影响已发布版本（该提交上 `moon.mod` 仍是
  0.1.460），但它说明**「占号提交只改一个文件」这条纪律只管住版本号，管不住带在同一个提交里的
  源码与文档不一致**——分支合入时文档必须在 claim 之前就改干净。
- `claim_version.mjs release` 同样要显式 `--line=src`：不带时默认 `perf/gate`，会报
  「本地 0.1.461 已被「src」线占着」并拒绝（这不是 bug，是脚本在核占号归属）。
- **CHANGELOG 段落位置错了**：新段按锚点插在 `## [0.1.458]` 之前，而 0.1.459 / 0.1.460 的段在
  它上面，于是 0.1.461 落在了最新两条之后；`check_roadmap_versions.mjs` 报
  「docs/roadmap.md 顶部写「版本：0.1.461」，最新 CHANGELOG 块是 0.1.460」，据此把段移到文件顶部。
- `docs/roadmap.md` 的 Phase 105 撞号（perf 线 0.1.455 与本线 0.1.458 各一个）：0.1.458 那节改成
  **Phase 103**（空号），本版用 **Phase 110**（0.1.460 已占 109）。
- 分支遗留的 docs 改动仍是旧契约（`0.1.434`、旧消息、`numel` 口径），全部改写：`errors.md` 5 行、
  `limits.md` 2 处（含新增的「融合快路边界」行）、`architecture.md`、`usage.md` 8.9 新增
  `ops.rms_norm` 段落、README 归一化一行补 `rms_norm`。

## 发版链

- 门禁：`pwsh -NoProfile -File scripts/quality_gate.ps1 -QualityOnly` → **37/37**（首轮 36/37，
  只差 `check_roadmap_versions`；CHANGELOG 段位置修正后 37/37）。
- tag `v0.1.461` → `c9007ca`；`git push --atomic origin HEAD:main refs/tags/v0.1.461` 一次成功
  （main `8d63e22..c9007ca`，tag 新建），这次 main 与 tag 同时前移，没有再出现 0.1.458 那种
  「atomic 只送了 tag」的形态。
- CI **52888118868**（main `c9007ca`）9/9 success：Quality gates / Coverage gate (native) /
  mtest external suite / Test ×4（ubuntu·windows × debug·release）/ Local mirror / Bench + memory probe。
- Release **52888119198**（tag `v0.1.461`）4/4 success：Verify release candidate / GitHub Release /
  Publish to mooncakes.io / Install the published module。
- 注册表：`latest_version = 0.1.461`、`build_status = success`、该版本 `yanked = false`。

## 判据清单（下游可据此使用）

- `ops.rms_norm(x, weight, eps~ = 1e-6)` 可用；`nn.RMSNorm` 仍可用且行为不变（它内部就是它）。
- 有梯度需求时结果是组合式，图能反传到 `x` 与 `weight`；无梯度时结果与组合式**逐位相同**。
- 非法输入会在 op 入口报出，与「要不要梯度」无关。

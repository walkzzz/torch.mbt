# S264 · 0.1.419 · floor / ceil / round / sin / cos / erf

- 版本：`0.1.419`（tag `v0.1.419`），线：src，风险档：M
- 缺口来源：`torch.mbt-缺口清单-0.1.414.md` §2 `G11 剩余`（九项里不需要轴 / 批次 / 归约的六个）
- 提交链：`bea521f`（feat）→ `320ca8b`（fix：跨目标未用常量）→ `6ce615a`（bump）→ `16abc25`（used 行）

## 改了什么

| 文件 | 改动 |
|---|---|
| `ops/rounding_trig.mbt`（新） | 六个 `pub fn` + `round_half_even` 私有 helper |
| `ops/math_kernel.mbt` | `sin_kernel` / `cos_kernel`（native `libm`、wasm/js turns 版）、`erf_kernel`（A&S 7.1.26） |
| `ops/rounding_trig_sprint264_wbtest.mbt`（新） | 7 条用例 |
| 文档 | `CHANGELOG.md`（0.1.419 块）、`docs/roadmap.md`（Phase 69 + 头部）、`docs/limits.md`（三条：erf 精度 / round tie / sin-cos 分派）、`docs/acceptance.md`（64 → 96 个公开函数） |
| 台账 | `docs/release-tags.md`（used 133 条、next 0.1.420） |

## 判据

- `floor` / `ceil`：`[-0.5, 0.5, 2.7, -2.7]` → `[-1,0,2,-3]` / `[0,1,3,-2]`；整数不动；NaN 与 ±inf 穿出；形状与 dtype 跟随输入。
- `round` 半到偶：`0.5→0`、`1.5→2`、`2.5→2`、`3.5→4`、`-0.5→0`、`-1.5→-2`、`-2.5→-2`、`0.4→0`、`0.6→1`、`-0.6→-1`；并用 `@math.round(2.5)==3` 钉住「两条口径不同」。
- 舍入梯度：`floor` / `ceil` / `round` 各回传 `[0,0,0]`（`x.grad` 的 `Some` 分支断言，`None` 直接 `assert_true(false)`）。
- `sin` / `cos`：`sin(π/2)=1`、`cos(π)=-1`（1e-12）；`sin'` 在 0 处 1、`cos'` 在 π/2 处 −1；NaN 穿出。
- `erf`：`0.5/1/2/3` 与 SciPy 参考差 ≤ `1.5e-7`；`erf(0)` 恰为 0；奇函数逐点对称；`±inf → ±1`；NaN 穿出。
- `erf'`：`2/sqrt(π)=1.1283791671` 与 `2/sqrt(π)e^-1=0.4151074974`，阈值 `3e-7`（见下）。
- bool 拒：六个入口各报自己的名字（`floor on a bool tensor is not defined` 等）；空张量 `[0]` 空进空出。

## 开发期自然红（三条，两条是判据本身写错）

1. `erf(0)` 用 A&S 多项式算出来是 `9.9999997e-10` 而不是 0 —— 系数是拟合的，常数项与 1 不精确抵消。加 `x == 0.0` 直通，判据才能写成「恰为 0」。
2. `erf` 梯度阈值首轮写 `1e-12`，实测 `g[1] = 0.41510752503222226`（差 `2.8e-8`）：默认测试目标是 `wasm-gc`，`exp_kernel` 在那走 `approx_exp`（相对误差 `1.2e-7`），native 才走 `libm`。阈值改 `3e-7` 并把「这是 `exp_kernel` 的分派误差」写进注释。
3. 首轮门禁 35/37：`two_pi` 顶层常量在 native 目标上被编译掉的 `#cfg(not(target="native"))` 分支独占，成了 `unused_value`，`--deny-warn` 当错误（`deprecated_syntax` 门也报同一处）。改成在两个非 native kernel 里各写一次 `2.0 * @math.PI`，并把「为什么不共享常量」写进注释。

## 定向破坏（`break419_result.txt`）

| # | 变异 | 结果 |
|---|---|---|
| M1 | tie 判据写成 `>=`（半向上） | KILLED（1 红） |
| M2 | 平局挑奇数 | KILLED（1 红） |
| M3 | `floor` 接成 `ceil` | KILLED（1 红） |
| M4 | `ceil` 接成 `floor` | KILLED（1 红） |
| M5 | `round` 梯度写成 1 | KILLED（1 红） |
| M6 | `sin` 前向接成 `cos` | KILLED（1 红） |
| M7 | `cos` 梯度丢负号 | KILLED（1 红） |
| M8 | `erf` 丢奇函数符号 | KILLED（1 红；首轮 PATCH-MISS：`moon fmt` 把分支拆成三行，锚点对不上，改锚点后成立） |
| M9 | `erf` 去掉 `x==0` 直通 | KILLED（1 红） |
| M10 | `erf` 梯度漏掉 `2/sqrt(π)` | KILLED（1 红） |
| M11 | native 的 `sin_kernel` 接成 `cos` | **默认目标（wasm）SURVIVED**；`--target native` 上 KILLED（1 红） |

M11 是本轮最值钱的一条：native 分支在 wasm 目标里被 `#cfg` 编译掉，同一个变异在默认目标下不可见。CI 的四目标矩阵覆盖了它，但**本地单跑默认目标不算验证过** —— 这条写进了 `docs/roadmap.md` Phase 69。

## 门禁与发布

- `quality_gate.ps1 -QualityOnly`：首轮 **35/37**（见上第 3 条），修后 **37/37**，used 行后再 37/37。
## 发布记录

- CI `52564877780` success（9 job：Quality gates / mtest external suite / Local mirror windows / Coverage gate native / Test ubuntu debug+release / Bench + memory probe / Test windows debug+release）。
- Release `52564876732` success（Verify / GitHub Release / Publish / Install）。
- 注册表：`latest_version=0.1.419`、`build_status=success`。


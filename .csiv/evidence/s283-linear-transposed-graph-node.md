# S283 / 0.1.438：`linear_transposed` 记录路径成为独立图节点

## 1. 起点（0.1.432 留下的明边界）

`docs/limits.md` 在 0.1.432/0.1.435 之后明确写着：`ops.linear_transposed` 只在“本次调用不建图”
时走不复制权重的快路；权重 `requires_grad = true` 且梯度开着时回退 `matmul(x, w.t())`——
每步前向物化整张 `[out, in]` 转置（768×768 F64 为 4.7 MB），反向再为 `w.t()` 的反向转置一份
`dW`。原因不是缺失实现，而是 tape 上记的是 `matmul` 的反向，要省副本就得同时写自己的 VJP。

## 2. 改动（`ops/matmul.mbt`）

- `linear_transposed`：`rows >= 1 && (rows <= 32 || rows >= 65)` 现在无论 recording 与否都走
  免转置前向（行内核 / 4x4 tiled，与 0.1.437 一致），并用
  `@tensor.tracked_output(data, [rows, n], x.dtype, x.device, [x, weight], fn(g) { ... })`
  建图。`tracked_output` 自己按 `is_grad_enabled()` 与父节点 `requires_grad` 决定是否挂
  `grad_fn`：`no_grad` 或冻结权重下仍是普通输出。`rows == 0` 与 `33..64` 原样回退
  `matmul(x.reshape([rows, k]), weight.t())`。
- 新增 `linear_transposed_dx(g, rows, n, k, wd) -> Array[Double]`：
  `dX = G @ W`（`W : [n, k]` 行主序原位读）。四个输出行共用一次 `W` 行扫描：外层每组 4 行，
  依次读 `W[j, :]` 连续一行并更新四行输出；每个 `dx[r, p] = Σ_j g[r, j] · w[j, p]` 按 `j`
  递增单链累加。余数行（<4 行）单独按同一顺序累加。不分配权重尺寸转置。
- 新增 `linear_transposed_dw(g, xd, rows, n, k) -> Array[Double]`：
  `dW = Gᵀ @ X`（`dW[j, p] = Σ_r g[r, j] · x[r, p]`，输出 `[n, k]`）。只把输入尺寸的 `G`
  和 `X` 转置成 `[n, rows]` / `[k, rows]`（各 rows×dim，远小于权重），再调用既有
  `matmul_kernel(gt, n, rows, xt, rows, k)`；这样直接得到 `[n, k]` 顺序的 `dW`，不需要为
  `w.t()` 的反向再把 `[k, n]` 转回 `[n, k]`。权重尺寸的 scratch 不分配。
- VJP 里 `@tensor.acc_grad(x, ga)` 与 `@tensor.acc_grad(weight, gb)` 与既有 `matmul` 一致：
  父节点版本在 `tracked_output` 里快照，`set_at`/`mark_updated` 后旧图会被拒绝。

### 数值口径

- 前向 op 与 0.1.437 完全相同，因此与 `matmul(x, w.t())(+b)` 仍逐位相同。
- `dX` 每个元素按 `j` 升序单链累加，与闭式 `Σ_j g[r,j]·w[j,p]` 逐位相同。
- `dW` 复用 `matmul_kernel` 的 4x4 tile；`n`/`k` 或 `rows` 不是 4 的倍数时，余数行列走
  `dot_transposed`（四个模 4 累加器再 `acc0+acc1+(acc2+acc3)` 求和），分组与标量链/旧
  `matmul` 在转置后不同输出行上的余数位置不同，可能差最后 1 ulp。新用例对 `dW` 闭式按
  `1e-12 * (1 + |want|)` 相对容差核对，`dX` 与偏置梯度仍逐位 `assert_eq`。

## 3. 用例（`ops/linear_transposed_graph_sprint283_wbtest.mbt`，5 条）

1. **小行数 rank-2 记录路径**：`rows=9, n=7, k=5`（覆盖 4 行/4 列 tile 与两边余数），
   `x,w,b` 都 `requires_grad=true`；前向每个输出与 `add(matmul(x,w.t()),b)` 逐位相等；
   反向用非均匀非二进小数 `gd`，`x.grad` 逐位等于闭式，`w.grad` 相对容差等于闭式，
   `b.grad` 逐位等于 `Σ_r gd[r,j]`。
2. **rank-3 65+ 行**：`[6,11,7]` → 66 行，`n=9,k=7`，输出形状恢复 `[6,11,9]` 且逐位等于
   旧路；反向 `x.grad` 长度 66×7 并逐位等于闭式，`w.grad` 按 `1e-12` 相对容差等于闭式，
   `b.grad` 精确。
3. **`no_grad` 仍是叶子**：`rows=80,n=13,k=7`，x/w/b 都 `requires_grad=true`，`no_grad` 里
   `y.requires_grad == false`、`y.graph_size() == 1`，输出与 `no_grad` 的
   `add(matmul(x,w.t()),b)` 逐位相同。若误把记录开关去掉（直接挂 grad_fn）这里会红。
4. **冻结权重**：`rows=8,n=7,k=5`，只 `x.requires_grad=true`，`w.requires_grad=false`；
   `y.requires_grad` 真、`x.grad` 逐位等于闭式、`w.grad is None`。
5. **旧图失效**：`rows=4,n=3,k=3` 前向后 `w.set_at([0,0], 99.0)`，
   `y.backward_with(...)` 必须抛 `InvalidArgument`；自定义节点漏登记父节点则不会拒绝。

既有 0.1.433/0.1.435 的 `linear_transposed` 前向逐位用例、0.1.433/0.1.435 的 `rows=4` / `rows=80`
梯度精确用例（二进/整数数据）全部保持通过；`ops` 包 435 → **440/440**，全仓 native
1711 → **1716/1716**。

## 4. 同进程 A/B（`cmd/linearbench`）

命令：`moon run cmd/linearbench --target native --release`。同一进程、同一组
`requires_grad=true` 的 x/w/b，`old = add(matmul(x, w.t()), b)`，
`new = linear_transposed(x, w, Some(b))`；每次迭代前 `zero_grad`，`fwd+bwd` 用全 1 上游。
5 轮 × 10 次取最快，2026-12-30 本机 native release 三次运行：

| rows (k=n=768) | 纯 fwd old | 纯 fwd new | fwd+bwd old | fwd+bwd new | fwd+bwd 倍数（三次） |
|---|---|---|---|---|---|
| 1 | 2.49–2.91 ms | 0.17 ms | 7.98–9.11 ms | 2.87–3.05 ms | 2.83× / 2.62× / 3.02× |
| 8 | 4.25–4.70 ms | 1.39–1.43 ms | 13.0–14.3 ms | 7.37–8.34 ms | 1.76× / 1.67× / 1.81× |
| 32 | 8.43–10.72 ms | 6.55–7.16 ms | 28.1–29.5 ms | 25.2–26.4 ms | 1.10× / 1.10× / 1.17× |
| 80 | 21.39–23.39 ms | 17.79–20.84 ms | 64.2–68.3 ms | 61.4–67.2 ms | 1.06× / 1.06× / 0.96× |

解释：小 rows 的收益主要来自前向省掉 4.7 MB 权重转置与反向省掉 `dW` 再转置；rows=80 时
反向两个大核占主导，旧/新总时间落在噪声内（0.96–1.06×），只说到“大致打平”。纯前向三次都
更快（rows 80 1.04–1.28×）。

## 5. 走过的弯路（为何最终不是两个手写核）

- **第一版 `dW` 手写 4x4 寄存器 tile（内层 `r`）**：每个 `(j,p)` tile 扫描 80 行，`G`/`X`
  列段跨行步长约 6 KB，每次 4 个 double 落在不同 cache line，访存放大到 ~1.5 GB；同一版
  `dX` 还是四行流式时 rows=80 前向+反向已经 68.4→70.8 ms（0.97×，反而慢）。改成行流式
  `j0` 分组后 rows=80 前向+反向 65.97→74.37 ms（0.89×，仍慢）；最终改为转置输入尺寸的 G/X 后调用
  `matmul_kernel`，既复用已验证的 tiled 内核又把 `[n,k]` 输出一次到位。
- **中间版 `dX` 4x4 输出 tile（内层 `j`）**：要保持 16 个寄存器累加，`W` 的每行只取
  4 个 double 却占 64 B cache line，且 tile 顺序让同一行被读取两次；rows=80 在 `dW` 已换
  内核后仍 72.8 ms（旧 69.6，0.96×）。改成“4 行一组、逐 `W` 行流式更新 4 行输出”，`W`
  顺序读、4 行 `dx` 留在 cache，rows=80 前向+反向变为 61.4–67.2 ms（0.96–1.06×）。
- 教训：**没有先 profile 就以为“寄存器 tile 一定快”**。这里 `dW` 的转置输入尺寸只有 0.5 MB
  级，复用现有 kernel 比再写一个 GEMM 内核更快也更少代码；权重尺寸的转置才是要避免的。

## 6. 验证

- `moon fmt` / `moon check --deny-warn --target native` 通过；
- `moon test --target native -p walkzzz/torch/ops`：**440/440**；
- `moon test --target native`：**1716/1716**。
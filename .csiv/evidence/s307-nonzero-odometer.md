# S307 — `nonzero` 两趟扫描改坐标里程表（0.1.462）

日期：2026-12-31
线：src
基版本：0.1.461（tag `v0.1.461` → `c9007ca`，并行线 S306 `ops.rms_norm`）
占号提交：`9f1f273`（`chore(release): claim 0.1.462 (src line)`，已推送）

## 动机与范围

0.1.455–0.1.457 清掉广播族与索引拷贝类的逐元素逐轴除法，0.1.459 清掉 `pad`，0.1.460 清掉 `stack` / `index_select` / `topk` / `transpose`。收尾核对后，`ops/nonzero.mbt::nonzero` 还在前向的两趟扫描里逐元素逐轴算除法：

| 趟次 | 旧写法 | 新写法 |
|---|---|---|
| 第一趟（数数） | 每元素 `for k in 0..<rank { src += flat / logical[k] % shape[k] * in_strides[k] }`，判 `t.data[src] != 0.0` | 坐标 `coords` 里程表 + 增量源偏移 `src`：最右轴前进 `coords[k] += 1; src += in_strides[k]`，回绕 `coords[k] = 0; src -= (dim - 1) * in_strides[k]` 并向左进位 |
| 第二趟（填坐标） | 同样重算 `src`；非零时再对每轴重算 `flat / logical[k] % shape[k]` 写 `data[row * rank + k]` | 同一里程表；非零时直接写 `coords[k].to_double()` |

不变量（均保持）：输出形状 `[count, rank]`、dtype `@core.I32`、`device = t.device`；`NaN` 计非零、`-0.0` 计零；`n == 0`（任一轴长 0）两趟不执行、结果形状 `[0, rank]`；`count == 0` 第二趟不执行；rank 0 拒绝文案 `nonzero needs at least one axis`；源读取仍经 `src = Σ coord[k] * in_strides[k]`（当前恒为连续步长，保留为将来 padded view 的正确形式）；公开签名不变。

范围外（本轮不改）：`ops/gather.mbt` 非末轴路径仍用除法——S302 已实测该路由与参照持平，故不重开；`ops/util.mbt::coords_of` 是公开工具函数、逐次调用无状态，不属热循环。

## 实现后结构要点

- 删除 `logical` 局部变量（不再需要）；`in_strides = t.strides`、`n = t.numel()` 保留。
- 两趟各自新建独立局部 `coords`（不复用前向状态，与 S305 反向闭包同一写法）。
- `if n > 0` 包住第一趟、`if count > 0` 包住第二趟；`Array::make(count * rank, 0.0)` 仍在两趟之间分配。
- 两趟各写一份进位循环（不抽闭包，避免每元素调用开销）。

## 测试

新增 2 条（`ops/nonzero_odometer_sprint307_wbtest.mbt`，`ops` 包 594 → 596）：

- 旧路由参照 `s307_old_nonzero`（与改动前 `nonzero` 实现同字面量的除法版本）与 `s307_tensor` 确定性模式（每 5 项出现 `0.0` / `-0.0` / `NaN` / 非零，首项强制非零、末项置零）。
- `nonzero odometer matches the division route across ranks and edge shapes`：形状 `[1]`、`[6]`、`[4,4]`、`[3,5,2]`、`[2,3,4,5]`、`[2,2,2,2,2]`、`[1,4,1,3]`、`[4,1,1]`、`[2,0,3]`、`[0]`、`[3,0]`、`[0,2,0]`、`[1]`、`[2,1]` 逐一对一比；另加全零 `[2,3]`、全非零 `[2,3]`、转置、`narrow`、`expand` 视图。比较形状与数据（`s307_same_bits` 把 `NaN` 与 `NaN` 视为相同）。
- `nonzero odometer reports row-major logical coordinates directly`：`[2,3,4]` 非零在 flat 0 / 7 / 23（含 `NaN`）→ 行 `(0,0,0)`、`(0,1,3)`、`(1,2,3)`；空掩码 `[0]`、`[2,0,3]`、`[0,4]` 形状 `[0, rank]`；标量拒绝文案不变。

运行证据（本机 native，2026-12-31）：

- `moon fmt` / `moon check --deny-warn --target native`：干净。
- `moon test --target native -p ops`：596/596。
- `moon test --target native` 全仓：**1852/1852**（0.1.461 后 1850，本轮 +2）。

## 基准（`cmd/nonzerobench`，同进程 A/B）

`moon build --target native --release cmd/nonzerobench` 后连续运行 3 次（5 轮 × 20 次取最快），每次全部配置 `mismatches=0`。旧路由保留在本进程为 `old_nonzero`（两趟逐轴除法）。数据模式：`1/zero_mod` 位置为零，其余为 `((i * 17 % 31) - 15) * 0.0625`。

| 配置 | old ms（3 次范围） | new ms（3 次范围） | 倍数范围 |
| --- | --- | --- | --- |
| `[512,512]` dense（1/13 为 0） | 7.25–7.53 | 3.84–4.09 | 1.84–1.89× |
| `[512,512]` sparse（1/97 为 0） | 7.71–8.52 | 4.09–4.28 | 1.82–2.08× |
| `[1024,1024]` dense | 28.62–29.28 | 15.11–18.93 | 1.51–1.94× |
| `[64,128,256]` dense | 84.44–85.49 | 41.63–50.32 | 1.69–2.05× |
| `[16,32,32,16]` dense | 14.32–15.65 | 6.46–7.85 | 1.94–2.22× |
| `[8,8,8,8,8]` dense | 2.09–2.62 | 1.05–1.42 | 1.85–1.99× |
| `[256,1024]` sparse | 7.26–8.92 | 4.28–5.85 | 1.51–1.70× |

结论与诚实口径：

- 七组配置全部落在 1.51–2.22×，每次 `mismatches=0`；两趟都受益：第一趟只读一个 `Double` 判零，第二趟对非零元素写 `rank` 个 `Int32` 坐标。
- 秩越高倍数略高（rank 4/5 的 `[16,32,32,16]` 为 1.94–2.22×），与被去掉的除法数随秩线性增长一致。
- `sparse` 列（1/97 为 0，约 99% 非零）与 `dense` 列（1/13 为 0，约 92% 非零）倍数相近，未观察到「里程表在少写坐标场景反而变慢」。
- 本机运行间波动可见（如 `[1024,1024]` 1.51–1.94×），只报三次实测范围，不取单次最好值作结论。

## 事实核对

- 所有张量在 V0.1 均物化，`strides` 始终等于 `contiguous_strides(shape)`；里程表的源偏移维护与逻辑坐标输出在连续步长下等价，跨步读法保留。
- 0.1.461 由并行线（S306 `rms_norm`）发布，tag `v0.1.461`（对象 `a30e3eb`）→ commit `c9007ca`；本版占号 `9f1f273` 已推送。
- 发布链：本地门禁 → `v0.1.462` tag → 原子 push → CI / Release / mooncakes 注册表核验（见回填）。

## 发布回填

- 本地门禁：`pwsh -NoProfile -File scripts\quality_gate.ps1 -QualityOnly` 首跑 36/37，失败 `check_errors.mjs`（基准里的 `old_nonzero` 触发 `nonzero needs at least one axis` 未登记 `cmd/nonzerobench/main.mbt` 来源）；修复提交 `2172116`（`docs(errors): register S307 nonzero test and bench sources`），二跑 37/37 ALL GATES PASSED。
- 提交：实现 + bump + 文档 `b97578c`（`perf(ops): replace per-axis divisions in both nonzero scans with a coordinate odometer (0.1.462)`），错误登记 `2172116`；tag `v0.1.462` → `2172116`，`git push --atomic origin main refs/tags/v0.1.462` 成功（`9f1f273..2172116`）。
- CI run `52893844667`：9/9 success（Quality gates、Bench + memory probe、Test windows debug/release、Test ubuntu debug/release、mtest external suite、Local mirror、Coverage gate）。
- Release run `52893844702`：4/4 success（Verify release candidate、GitHub Release、Publish to mooncakes.io、Install the published module）。
- mooncakes 注册表 `https://mooncakes.io/api/v0/modules/walkzzz/torch`：`latest_version=0.1.462`、`build_status=success`（先 queued，约 25 秒后 success）。
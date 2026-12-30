# S266 · 0.1.421 · ops.conv1d + ops.group_norm（G11 收口）

- 版本：`0.1.421`（tag `v0.1.421`），线：src，风险档：M
- 缺口来源：`torch.mbt-缺口清单-0.1.414.md` §2 `G11 剩余`（`norm` 已在 0.1.420 落地，本版收掉 `conv1d` 与 `group_norm`）
- 提交链：`6825470`（feat）→ `000e75a`（bump）→ `16abc3b`（used 行）

## 改了什么

| 文件 | 改动 |
|---|---|
| `ops/conv1d.mbt`（新） | `pub fn conv1d(input, weight, bias, stride~, padding~)`：`L` 轴先 `pad`、再看作 `[N,C,1,L']` 交给 `conv2d`（`padding = 0`），收回 `[N,O,L_out]` |
| `ops/norm.mbt` | 追加 `pub fn group_norm(input, gamma, beta, num_groups~, eps~)`：`[N*G, (C/G)*rest]` 上逐行归一化 + 仿射摊成 `[1,C,1,...]`；组合式，无手写反向 |
| `ops/g11_finish_sprint266_wbtest.mbt`（新） | 9 条用例：`conv1d` 前向/通道与偏置/反向/补边无梯度/拒绝面 5 条、`group_norm` 分组/仿射/反向/拒绝面 4 条 |
| `docs/errors.md` | 十一条新消息登记（`conv1d` 五句、`group_norm` 六句） |
| 文档 | `CHANGELOG.md`（0.1.421 块）、`docs/roadmap.md`（Phase 71 + 头部）、`docs/limits.md`（三条：补边轴 / 无 dilation-groups / 组划分 + 一条空集）、`docs/acceptance.md`（97 → 99 个公开函数） |
| 台账 | `docs/release-tags.md`（used 135 条、next 0.1.422、claimed 清回 `—`） |

## 判据

- `conv1d` 前向：`x=[1..5]`、`w=[1,0,-1]` → `[-2,-2,-2]`；`padding=1` → `[-2,-2,-2,-2,4]`；`padding=2` 形状 `[1,1,7]`、首元素
  `-1`（右侧两个 0 进窗）；`stride=2` → `[-2,-2]`。形状是「补边只落在 `L`」的第一道判据：透传 `padding` 会给 `[1,1,5,3]`。
- `conv1d` 通道与偏置：双通道 + `bias=0.5` → `[23.5, 35.5, 47.5]`（`c1` 的核是 `[0,1]`，验证的是通道求和而不是复制第一通道）。
- `conv1d` 反向：无 padding 时 `dW=[6,9,12]`、`dB=3`、`dX=[1,1,0,-1,-1]`；`padding=1` 时 `dX=[1,0,0,0,-1]`、`dW=[10,15,14]`
  —— 补出来的两个 0 参与前向但不接收梯度（`pad` 的反向是纯裁剪）。
- `conv1d` 拒绝面：秩不是 3、`stride=0`、`padding=-1`、核比补过的输入长、通道不一致 —— 五句各含 `conv1d` 自己的名字
  （不是被委托的 `conv2d`）。
- `group_norm` 分组：`[1,4,2]`、`G=2`、`eps=0` 的八个值逐位比对（组 0 `σ = 0.7071…`、组 1 `σ = 2.4494…`）；`G=1` 时首元素
  `-0.9701425…`。第二条不是「顺便再算一遍」：它是「`num_groups` 是否被真的用上」的唯一判据。
- `group_norm` 仿射：`gamma=[1,2,3,4]`、`beta=[0,1,0,-1]`，`c1` 第二格 `1.0`、`c2` 首格 `-4.898979485566356`、
  `c3` 第二格 `2.265986323710904`；rank 2 + `G=1` 与 `layer_norm` 逐元素一致（`1e-12`）。
- `group_norm` 反向：两组 `grad_x` 各自求和 `~0`（`1e-12`）；`dB` 每通道 `2`；`dGamma` **按通道** —— `c0`/`c1` 为 `0`，
  `c2 = -1.632993161855452`、`c3 = +1.632993161855452`（只有组级别才相消）。
- `group_norm` 拒绝面：rank 0/1、`num_groups = 0`、不整除、仿射长度不符、`eps` 负与 `NaN`、空集（`C = 0` 与尾轴 `0` 两条）。

## 开发期

- **无自然 RED**（纯新增，属「先绿后破坏」形态）。首轮 `moon check --deny-warn` 报两处，都不是实现错：
  ① `msg_of(fn() { ... })` 的匿名 `fn` 推断出 `raise` 效果 —— 新版 moonc 判 `deprecated_syntax`，改成顶层
  `gn_msg(...)` 助手（拒绝面共用的取消息函数）后干净；② `numel_of(input.shape[2:])` 的 `ArrayView[Int]` 与
  `Array[Int]` 不匹配 —— 尾轴乘积改成显式 `while` 循环算（顺带让 `cg * rest` 全程 `Int32`）。
- 测试首轮 4 红，全是**期望值写错**，不是实现错：`padding=2` 我按「9 个元素」写的（实际 `5 + 4 - 3 + 1 = 7`，且首元素是
  `-1` 而不是 `-2`）；`group_norm` 的两条值断言用了 `from_data` 的默认 dtype（`F32`），
  `-1.4142135381698608` vs `-1.4142135623730951` 差在 `2.4e-8`；`want[5]` 我写成 `0.816496580927726`，而 `c2` 是
  `[0, 4]`（中心化后 `[-4, 0]`，第二格就是 0）；`dGamma` 断言写成「每通道都是 0」——组内和为零不等于每通道为零，
  红的是**对的**实现。四条一起改：三条补 `dtype=@core.F64`、一条改期望值、一条把断言改成逐通道手算值。
- 一次自我修正写进了 Phase 71 的第三条方法论：「组内和为零 ≠ 每通道为零」是这一版最容易记错的一条，
  它不会让实现出错，只会让**判据**出错（断言写反时绿的是错实现）。

## 定向破坏（`break421_result.txt`）

| # | 变异 | 结果 |
|---|---|---|
| M1 | `conv1d` 的补边条件写成恒真（padding 失效） | KILLED（2 红：形状 `[1,1,3] != [1,1,5]`） |
| M2 | 补边只补右侧 `pad(x, [0, p])` | KILLED（2 红：形状 `[1,1,4] != [1,1,5]`） |
| M3 | 删掉 `conv1d` 的核长守卫 | KILLED（1 红：`"conv2d kernel larger..." != "conv1d kernel larger..."`） |
| M4 | 收 `L` 轴时取 `shape[2]`（`H` 的 1） | KILLED（4 红：`cannot reshape [1,1,1,3] into [1,1,1]`） |
| M5 | 通道不匹配消息把两个数换位 | KILLED（1 红：`"3 vs 1" != "1 vs 3"`） |
| M6 | `conv1d` 不把 `stride` 传给 `conv2d` | KILLED（1 红：`[1,1,3] != [1,1,2]`） |
| M7 | `group_norm` 忽略组划分（全通道一起归一） | KILLED（3 红：`pos 0: -0.9701… want -1.4142…`、`group 0 sum -1.2554…`） |
| M8 | 组内通道数取成通道总数 | KILLED（3 红：`cannot reshape [1,4,2] into [2,8]`） |
| M9 | 仿射不宽化（按 `[C]` 广播） | KILLED（2 红：`cannot broadcast [1,4,2] and [4]`） |
| M10 | 方差用未中心化的二阶矩 | 首轮 **PATCH-MISS**（锚点撞上 `layer_norm` 的同名行，2 命中）→ 换锚后 KILLED（3 红） |
| M11 | `gamma` 当加法用 | KILLED（2 红） |
| M12 | 整除判据写成「商为零」 | KILLED（1 红：`cannot reshape [1,4] into [3,1]` vs 具名消息） |
| M13 | 删掉空集守卫（由 `mean_dim` 报自己的措辞） | KILLED（1 红） |

13 处 13 杀，没有等价变异。两条要写清楚的判定：

- **M10 的 PATCH-MISS 是我的锚点问题，不是漏网。** `let variance = mean_dim(mul(centered, centered), 1, keepdim=true)`
  在 `layer_norm` 与 `group_norm` 里各有一份（2 命中）；把锚点扩到含 `n * num_groups` 的那四行后一次命中。
  这正是「锚点要带上下文」的又一次实例（S264 的 M8 是同一个坑）。
- **M3 杀掉的是「措辞」不是「守卫」。** 删掉 `conv1d` 自己的核长守卫后，`conv2d` 依然会拒（它拿到的是已补齐的
  `[N,C,1,L']`，`kw > padded_w` 照样成立）。所以这条守卫的**正确性**由 `conv2d` 兜底，存在的意义是让调用方看到
  `conv1d` 而不是被委托的那一层。判据因此必须断言**逐字消息**而不是「抛了错」—— 写「抛了错」的断言在这个变异下是绿的。

## 门禁与发布

- `quality_gate.ps1 -QualityOnly`：首轮 **36/37**（`moon fmt --check` 红 —— 我在最后一轮改完 `want` 与 `dGamma`
  断言后没重跑 `moon fmt`），`moon fmt` + amend 后 **37/37**。
- `moon test`：全仓 **1640/1640**；`moon test -p walkzzz/torch/ops` **385/385**。
- `moon check --deny-warn` 与 `--target native`：干净。
- `check_errors`：`reverse.checked = 6`、`problems: []`（十一条新消息，两条源文件各登记自己的那份）。
- `check_roadmap_versions`：`newest = 0.1.421`、`header = 0.1.421`、`missing: []`。
- `check_limits`：`paths = 130`、`problems: []`。
- `check_release_tags`：`used = 135`、`newest = 0.1.421`、`next = 0.1.422`。

## 发布记录

- CI `52644034612` success（9 job：Quality gates / Coverage gate (native) / Test ubuntu debug+release / Test windows
  debug+release / Local mirror (windows) / Bench + memory probe (ubuntu) / mtest external suite）。
- Release `52644034207` success（Verify / GitHub Release / Publish to mooncakes.io / Install the published module）。
- 注册表：`latest_version=0.1.421`、`build_status=success`。

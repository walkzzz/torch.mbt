# S304 — `pad` 行游走：外轴里程表与末轴三段填充/拷贝（0.1.459）

## 问题与方向

0.1.455–0.1.457 已把广播族（`binary_op`、`cmp_mask`、`extremum`、`select`、`masked_fill`、
`masked_select`）与索引拷贝类（`permute`/`narrow`/`gather`/`take_rows`）的逐元素逐轴除法清掉，
但 `ops/pad.mbt::pad` 仍在前向拷贝与反向散射两处、对每个输出元素、每条轴各算一遍
`flat / out_strides[k] % out_shape[k]` 并逐轴累加源偏移：

- 前向：`for flat in 0..<n { for k in 0..<rank { coord = flat / out_strides[k] % out_shape[k]; ... } }`。
- 反向：纯裁剪，但同一份坐标循环再跑一遍。

`pad` 的输出结构是「行的矩形网格」：外轴（`0..<rank-1`）选行，末轴一行内只有三块——
前缀填充、输入区间、后缀填充。除法正好花在每元素重复解析同样的行坐标上。

## 实现

- 输出按末轴切行：`inner_out = out_shape[rank-1]`、`rows = inner_out == 0 ? 0 : n / inner_out`
  （这是全程唯一一次除法，只把总元素数换成行数）。
- 外轴里程表：维护 `coords : Array[Int32]`（长度 `rank-1`）、行源基址 `src_base` 与越界填充外轴
  计数 `bad`。每行进位从最内一条外轴开始：坐标加一或回绕到 0，只有发生变化的轴才更新贡献：
  - 填充外轴：旧坐标在 `[left[k], left[k] + in_shape[k])` 内则从 `src_base` 减去
    `(old - left[k]) * in_strides[k]`，新坐标在内则加上 `(next - left[k]) * in_strides[k]`；
    `was_in && !is_in` 时 `bad += 1`，`!was_in && is_in` 时 `bad -= 1`。
  - 非填充外轴：`src_base += (next - old) * in_strides[k]`。
  - 初始坐标全 0：填充外轴仅当 `left[k] == 0 && in_shape[k] > 0` 时在界内（贡献 0），否则
    `bad += 1`。
- 每行：`bad == 0` 时三段循环——`[0, left_in)` 填 `value`；`[left_in, left_in + inner_in)` 按
  `in_strides[last]` 步进拷贝 `xdata`；剩余后缀填 `value`（未填充末轴时 `left_in = 0`、
  `inner_in = inner_out`，前缀与后缀为空）。`bad != 0` 时整行填 `value`。
- 反向闭包内重建同一里程表（闭包内独立局部队列），只保留存活行的输入区间，逐元素
  `gt[s] = gt[s] + g[o]`（`expand` 的 0 步长输入下同一 `s` 会被多行命中，必须累加）。
- 边界：`rank == 0` 直接 `data[0] = xdata[0]`（反向 `gt[0] += g[0]`）；`rows == 0`（末轴输出长 0）
  时循环不进；`pads = []` 走同一路径（`left = 0`、`bad = 0`、`left_in = 0`）。原有校验
  （偶数 pads、轴数不超秩、非负、逐轴 `Int64` 上界）与文案全部未动；`out_strides` 不再构造。

## 测试与门禁

新增 `ops/pad_rowwalk_sprint304_wbtest.mbt` 4 条，测试内自带旧除法路由 `s304_old_pad` 作独立
参照；`s304_compare` 对前向值逐位比较，再以同一确定性种子 `backward_with` 后逐位比较叶子梯度；
`s304_expect_error` 检查拒绝文案子串：

1. `s304 pad rank 1 and rank 2 rows match the division route`：rank 1 五组（无填充 / 两侧 /
   单侧 ×2 / size-1，含非零 `value`）、rank 2 十二组（仅内轴、仅外轴、两轴、无填充、宽于输入、
   非零 `value`）、转置输入两组、`narrow` 视图一组。
2. `s304 pad padded outer axes and higher ranks match the division route`：rank 3 六组（无填充、
   仅末轴、末两轴、全三轴、仅外轴、permute `(2,0,1)` 输入）、rank 4 两组（四轴全填、permute
   `(3,1,0,2)`）、rank 5 一组（五轴全填）、`expand` 0 步长三组（rank 2 全填 / 仅外轴、rank 3）。
3. `s304 pad empty and scalar inputs match the division route`：rank 0 标量、`pads=[]`（`[3]`、
   `[1,1,1]`）、零长输入 `[0]` / `[2,0]` / `[0,3]` / `[0,0]` / `[2,3,0]`。
4. `s304 pad refusals keep their wording`：奇数 pads、轴数超秩、负填充、`2^31` 逐轴上界、
   两段之和触上界共 5 条。

定向 `moon test --target native -p ops`：586/586；全仓 native：1840/1840（0.1.458 实际
1836，本轮 +4；0.1.458 的 roadmap/CHANGELOG 记为 1835，差 1 的原因是当时只把新增 7 条中的
6 条计入了增量——已在 0.1.459 的条目里按实测值写 1836→1840）。`moon check --deny-warn
--target native` 干净。`moon info` 后 `ops/pkg.generated.mbti` 无变化（未改公开签名）。

## 基准（`cmd/padbench`）

同进程保留旧路由 `old_pad`（每元素每轴除法 + `tracked_output`）作参照；先逐元素比
`mismatches`，再 `best of 5 轮 × 20 次` 计时。2026-12-31 本机 native release 连续 3 次：

| 配置 | old ms（3 次范围） | new ms（3 次范围） | 倍数范围 |
| --- | --- | --- | --- |
| `[256,512]` pads `[1,1]` value 0 | 1.31–1.73 | 0.61–0.86 | 2.01–2.15× |
| `[256,512]` pads `[0,1,1,0]` value 0 | 1.37–2.13 | 0.59–0.94 | 2.27–2.41× |
| `[256,512]` pads `[32,32,16,16]` value -1 | 2.13–2.65 | 0.85–1.02 | 2.08–2.76× |
| `[64,128,96]` pads `[2,2,2,2]` value 0.5 | 12.07–13.76 | 4.34–4.83 | 2.58–2.92× |
| `[32,64,32,16]` pads `[1,1,0,1,1,0,1,1]` value 0 | 22.03–25.78 | 6.65–6.85 | 3.21–3.88× |
| 转置 `[256,512]` pads `[1,1,1,1]` value 0 | 1.42–1.79 | 0.59–0.67 | 2.40–2.68× |

每次 `mismatches=0`。旧路径成本随轴数线性增长（每元素每轴两次整数除法 + 一次取模），
rank 4 收益最高（3.21–3.88×）；转置输入仍按 `in_strides[last]` 逐元素步进而非连续行拷贝，
收益只来自去掉除法（2.40–2.68×）。以上只计时了前向；反向与 `tracked_output` 闭包使用同一
行游走结构，不单独计时，不声称反向倍数。

## 口径与留档

- 未试其它写法：S302 已实测「先建长度 `n` 的整表再单趟拷贝」比直接走慢（多一趟全量遍历），
  `pad` 的行结构允许零额外表直接三段写，因此没有引入偏移表，也没有被否决的替代实现数字。
- 顺带修复 `docs/limits.md`：0.1.457 行写入时把换行写成了字面 `` `n ``，导致
  「同形操作数免恒等映射的统一边界」与「索引类核去逐元素除法」两条表格行并成同一物理行；
  本轮拆回两行并在其后追加 `pad` 行游走边界行。
- 门禁首跑 36/37，失败项 `node scripts/check_errors.mjs`：测试文件自带旧路由与
  `s304_expect_error` 的文案引用，被当作新增错误消息且登记行未含测试文件路径。处理：
  `docs/errors.md` 的「`pad result needs`」行来源列补 `ops/pad_rowwalk_sprint304_wbtest.mbt`，
  并新增「`pad expects an even number of pad amounts`」行登记三条参数校验文案（同样标注
  `ops/pad.mbt` 与测试文件）；测试内 `s304_id` 不再自造哨兵文案，改为先 `ignore(@core.numel(t.shape))`
  满足 `raise @core.TorchError` 签名。二跑 `check_errors` 通过，全量本地门禁 37/37。
- 监控快照 `.inbox-monitor-seen.json` 不属本 Sprint 写域，未改。

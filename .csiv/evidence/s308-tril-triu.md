# S308 — `ops.tril` / `ops.triu`：值版本与掩码版本的分工（0.1.463）

> 任务号取 S308：0.1.459–0.1.462 的另一条线（perf/gate）已连用 s304–s307，
> 同号会撞，故按 `.csiv/evidence/` 现有最大号 +1 顺延。roadmap 的 Phase 111 也被它 0.1.462 占用，
> 本版用 **Phase 112**。

## 问题与方向

下游 `moonmind` 的上游缺口文档（`D:\forPycharm\moonmind-开发进展与上游缺口-0.1.405.md` §4）
列了四项 ask，其中第三项是 `tril` / `triu` / `causal_mask`：`causal_mask` 早在 0.1.429 就有，
但「**手上已经有一张 `[T, S]` 张量、只要它的三角形**」这一半一直缺。当时能给的替代是
`select(tril_mask(t, d), t, zeros_like(t))`——三行、三次分配，而 `tril_mask` 返回 `BOOL`，
被低估的一点是：下游真正要的是**值**，不是掩码。

本版把这一半补上，同时不新增第二份带判据。四份缺口清单的其余项：① `index_add(dim=0)` /
`scatter(dim)` 已补；② batch `matmul` 已支持（`ops/matmul.mbt:356`），`linear` 仍 rank-2；
④ DX 两项中 `from_data_unchecked` 已有、默认 dtype 改 `F64` 用户已明确拒绝。

## 第一版与改判（本版最该记的一段）

第一版是融合内核 `band_part`：扁平下标按 `plane` 取模算 `(r, c)`、`Int64` 判界、
`tracked_output` + 手写 VJP、`dtype.cast_value(0.0)` 填零，7 条测试，**定向破坏 7 处全杀**
（含一次 `PATCH-MISS`：`moon fmt` 把 `raise` 折成多行，锚点失效；和一次「编译拒」：
`Int64` 没有 `to_int32()`，改 `(i.to_int() + diagonal.to_int())` 后才发现 wasm-gc 上 `Int`
是 32 位、`2147483647 + 2` 会回绕）。

它跑得通，但把 `j - i <= diagonal` 又写了一遍。这条判据 0.1.407 起已经住在
`ops/index_add.mbt` 的 `tril_mask` 里，服务 `select` / `masked_fill` / `sdpa_4d` 三个消费方。
**这正是 0.1.461 刚处理过的失败模式**：一条规则两个主人，改一处忘另一处时两份都还绿、各有各的用例。

于是值版本改成组合：

```moonbit
tril(t, d) = select(tril_mask(t, d),     t, zeros_like(t))
triu(t, d) = select(tril_mask(t, d - 1), zeros_like(t), t)
```

新增的只有两件原语不知道的事：错误文案里的名字（`tril` / `triu` 而不是 `tril_mask`），以及
值侧的 dtype 跟随（`BOOL` / `I32` / `F64` 的零都是同 dtype 的零，不经浮点字面量）。反向不再手写：
`select` 的 VJP 直接给出「带外是结构零」。代价明说：同形布尔掩码 + 零缓冲，读 `t` 三趟。

`triu` 的 `d - 1` 是这条路上唯一的 `Int32` 陷阱：`Int32::min - 1` 回绕成语义相反的
`Int32::max`，`triu(x, Int32::min)` 会从「全留」变成「全删」。写法是
`if diagonal > -2147483647 { diagonal - 1 } else { diagonal }`，只放过精确的最小值，
比较本身不会溢出。

## 顺带修的 `tril_mask` 两处真缺陷

组合把 `tril_mask` 变成值版本的必经之路，于是它的缺陷第一次有了「谁会踩到」的答案：

1. **末轴为 0 时除零 panic**。旧实现先算 `batch = numel / (rows * cols)` 再进嵌套循环，
   `[2, 0]` 的分母是 0。修后用扁平下标算 `(r, c)`，空平面下 `n == 0`、循环不进，
   除数为零这件事从「加一条守卫」变成「不需要」。
2. **`rows * cols` 是 `Int32` 乘积**。`[65536, 65536]` 回绕成 0，掩码会静默变成
   「全零且形状合法」。修后平面尺寸与带判据都在 `Int64` 里。

第 1 条不是推测：把旧 body 原样回填后，新加的用例直接红在
`RuntimeError: divide by zero` at `ops.tril_mask.inner`。这条回填变异同时证明「去掉空平面守卫」
那次存活不是漏洞，而是守卫在扁平下标写法下已经是死代码——守卫已删除，注释改成说明
「空平面下没有除数可除」，而不是留一条恒真的分支。

## 测试

`ops` 532 → **541**（新增 9 条）：`tril` 三档 `diagonal`、`triu` 三档、批量 plane 与两次 rank-2
调用逐位相同、`diagonal` 越界与 `±2147483647`/`Int32::min` 极端、dtype（`BOOL`/`I32`/`F64`）跟随、
反向结构零、秩 0/1 逐字拒绝 + 空末轴、`tril_mask` 自身空末轴与正常带。
全仓 `moon test` **1859/1859**，`--target native` **1860/1860**（native 多一条既有目标专用用例）；
`moon check --deny-warn` 默认与 `--target native` 均干净。

开发期自然红过一条，值得记：我把 `triu(ints, diagonal=1)` 的期望手算成 `[0, 2, 0, 4]`，
实际是 `[0, 2, 0, 0]`——把 `d = 0` 的结果套到了 `d = 1` 上。手算错的不是实现，是本人在脑子里
少减了一次。

## 定向破坏（针对最终的组合实现重跑）

第一版那 7 处变异针对已废弃的自写内核，结论不能沿用，所以按组合版重新取锚点（在 `moon fmt` 之后）。

| 变异 | 结果 |
|---|---|
| N1 `tril` 的 `select` 两支对调（等价于返回 `triu`） | KILLED（用例 1） |
| N2 `triu` 的偏移差一格（`d - 1` 改回 `d`） | KILLED（用例 2） |
| N3 `triu` 的 `Int32` 下界守卫失效（总是减一） | KILLED（用例 4，`Int32::min` 回绕） |
| N4 `tril` 的秩守卫失效（`< 2` 改成 `< 1`） | KILLED（用例 8） |
| N5 `tril_mask` 的空平面守卫失效 | **SURVIVED → 判死代码，已删除** |
| N5′ 旧 body 回填（`numel / (rows * cols)` 的嵌套循环） | KILLED（`RuntimeError: divide by zero`） |
| N6 `tril_mask` 不再按平面取模（批折叠） | KILLED（用例 3） |
| N7 `tril_mask` 的带边界差一格 | KILLED（用例 1） |

## 一处文案纠错（本版自己写错的）

第一版 docstring 写「`tril(x, d) + triu(x, d)` 只有 `d == 0` 时等于 `x`」，测试名也跟着这么叫。
这句话是错的：两边都保留 `j == i + d` 那一条，所以同 `diagonal` 相加是 `x` **再加上那条线**，
`d == 0` 时就是 `x + diag(x)`。真正成立的是 `tril(x, d) + triu(x, d + 1) == x`。

判据改成了数字断言（两条循环逐元素对拍），而不是保留一句听起来对的散文：读文档的人默认
「tril + triu = x」，而那正是需要被钉住的地方。

## 顺带修掉的两处重复段落

`docs/errors.md` 与 `CHANGELOG.md` 里各有一处 0.1.461 变基留下的重复：前者 5 条 `rms_norm`
行出现三遍（15 行），后者 `## [0.1.462]` 与 `## [0.1.461]` 两块各出现两次（逐字相同，66 行，
版本顺序因此不单调：462、461、460、462、461）。检查脚本不看重复，所以一直绿着。
两处都按「同一消息/同一版本只留第一处」删重，内容一字未改。

## 发版与过程记录

- **CHANGELOG 段落位置又错了一次**（与 0.1.461 同款）：脚本按「重复段落开始处」插新块，
  于是 0.1.463 落在 `## [0.1.459]` 之后。`check_roadmap_versions.mjs` 当场报
  「CHANGELOG 有 [0.1.463]，docs/roadmap.md 里没有它的出处」，据此把块移到文件顶部后转绿。
  该门覆盖了这件事，代价是一轮；根因是「按锚点插入」而不是「按标题顺序确定插入点」，
  已在两个脚本里改成按 `## [` 排序定位。
- `check_errors.mjs` 首轮红：新消息 `tril needs at least a rank-2 tensor, got rank` 未登记。
  补行时又红一次，原因是文档首列必须**逐字**含插值表达式（源码是 `\{t.rank()}`，
  我图省事写成 `\{r}`）——这条门的口径是「首列在首个实现位置里逐字找到」，占位符名字也算内容。
- `claim_version.mjs release` 仍要显式 `--line=src`（默认 `perf/gate`），与 0.1.461 一致。
- 门禁：`pwsh -NoProfile -File scripts/quality_gate.ps1 -QualityOnly` → **37/37**
  （首轮 36/37，只差 `check_errors`；登记后 37/37，bump 与台账提交后各复跑一次仍 37/37）。

## 发版链

- tag `v0.1.463` → `39eb68c`；`git push --atomic origin HEAD:main refs/tags/v0.1.463` 一次成功
  （main `f1f06e1..39eb68c`，tag 新建）。

### 实测结果

- CI **52897256156**（main `39eb68c`）**9/9 success**：Quality gates (fmt / check / mbti /
  release-ready)、mtest external suite (ubuntu, native)、Test ×4（ubuntu·windows × debug·release）、
  Local mirror (windows)、Coverage gate (native)、Bench + memory probe (ubuntu)。
- Release **52897256067**（tag `v0.1.463`）**4/4 success**：Verify release candidate、GitHub Release、
  Publish to mooncakes.io、Install the published module。
- 注册表 `walkzzz/torch`：`latest_version = 0.1.463`、`build_status = success`、该版本
  `yanked = false`（同查 0.1.462 / 0.1.461 均未撤回）。
- 台帐 commit `a86dc28` 后的 CI **52898187679** success（37/37 门禁在 `Quality gates` 里复跑通过）。

## 判据清单（下游可据此使用）

- `ops.tril(t, diagonal=0)` / `ops.triu(t, diagonal=0)` 可用；末两轴是行列、前面的轴是批。
- `diagonal` 收任何 `Int32`，越过远角即全留/全删，不必先 clamp；`±2147483647` 与
  `Int32::min` 都已钉成数字。
- 带外是结构零：`sum(tril(x)).backward()` 的梯度是「带内 1、带外 0」。
- 只要掩码就继续用 `tril_mask`（返回 `BOOL`），省一次零缓冲与一次选支。
- 两半相加的口径：`tril(x, d) + triu(x, d + 1) == x`；同 `diagonal` 相加会多算一条线。
- 图里（IR）目前只有 `Tril` 的**掩码**节点，值版本只在 eager；`diagonal` 在图里被限制在
  `[-cols, rows]`，跨后端不要依赖越界 `diagonal`（已写进 `docs/limits.md`）。
- `tril_mask` 现在能接空末轴（`[2, 0]` / `[0, 3]`），不再除零 panic。

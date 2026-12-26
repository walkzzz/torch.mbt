# S166 证据：体检轮零命中，但第 16 道门的判据小于它的承诺

## 一、选题：从「找入口」改成「扫入口」

前八轮修的每个 blocker 都是同一形态：某个入口把用户给的输入当成约定（负轴、负 padding、
超上限、除零），算出一个看起来合法的数，然后在 `Array::make` 或下标访问处炸成 `PanicError`。
`PanicError` 不可捕获，调用方的 `try` 救不了它。

逐个入口手写探针是 O(n) 的，漏一个就重演一次。改成扫描：

- `ops/shape_sweep_sprint166_wbtest.mbt`
  - 扫描器 A：固定种子 LCG（`seed * 6364136223846793005 + 1442695040888963407`，取低 63 位）
    生成 60 组形状，rank 0–4，轴值 0–4 之外刻意掺入 0（空轴）与 1（广播）；
    把 55 个 ops 入口全喂一遍。判据只有两种结局：正常返回，或 `TorchError`。
  - 扫描器 B：rank 0–4 × dim −7..7 × `Int32` 极值（−2147483648 / 2147483647），
    打 `concat` / `stack` / `sum_dim` / `mean_dim` / `narrow` / `gather` / `permute` 的带轴入口。
  - **文件跑完本身就是结论**：一次 panic 就会让测试进程退出。
  - 另加 `assert_true(executed > 20)`：防止「没 panic」其实是「没执行」。

结论：**零命中**。0.1.315 起那批修复在讨厌输入下没有残留的 panic 面。

## 二、`OpKind` 的四张表各写各的 `match`

`moon coverage analyze` 显示 `ir/op.mbt::is_elementwise` 两行**从没被执行过**：
`pub` 函数、零调用、零测试。分类错了没人会发现，直到某个下游拿它做融合决定。

`ir/op_kind_contract_sprint166_wbtest.mbt` 钉四条**定义级**判据（不是把同一张表抄第二遍）：

1. `parse ∘ to_str` 恒等，41 个 op 全部往返。`to_str` 里有 `Sum => "reduce_sum"` 这种
   不对齐词形的别名，手写 `match` 漏一项的表现不是报错，而是反序列化在运行时抛
   `unknown op`。
2. `is_elementwise` 为真的 op，`infer_shape` 必须把输出算成**广播后的输入形状**：
   rank 不变、不 reduce、不扩张。这正是 elementwise 的定义，reduce op 被误标会立刻红。
3. `is_elementwise` 与 `is_compute_heavy` 互斥。
4. `arity` 与 `infer_shape` 的入参个数检查一致：少给一个必须被拒。

## 三、`model_from_json_string` 的拒绝面同样未覆盖

未被执行的判据等于没有判据。`ir/model_reject_sprint166_wbtest.mbt` 把七类坏文档各喂一遍：
非 JSON、顶层非对象（数组 / 数字）、无 format 标签、标签非字符串、格式版本不匹配、
有格式无 graph，并要求**抛 `IoError` 且消息点明原因**（不允许「抛了但含糊」，
更不允许「不抛」）。

## 四、真缺陷：第 16 道门的判据小于它的承诺

体检轮本来可以到此为止。收尾时 `quality_gate -QualityOnly` 红在 **25/29**：
`moon check --deny-warn` 四个目标全红。

红因是我这轮新写的测试里两条 `deprecated`（`not(expr)` 应写 `!expr`）和一条
`unused_value`（循环变量没用）。

但真正的问题不是那两行测试，而是**第 16 道门为什么全绿**：

```
check_deprecated_syntax.mjs:  MARKER = 'deprecated_syntax'  →  count === 0 → ok
```

门名承诺的是「警告」，实现兑现的是「**一类**警告的名字」。`deprecated` 不叫这个名字，
`unused_value` 也不叫，于是从门外走了过去。

这与 0.1.318 那次 `mixingChecked: null` 被读成「没问题」是同一个错法：**判据的覆盖面
没人量过**——门绿不代表检查过了，只代表它查的那一小块干净。

修复：门改成与 CI 同一把尺。

```js
spawnSync('moon', ['check', '--deny-warn', '--target', 'native'])
countWarnings(out) // 数全部 Warning (<kind>)
// 零警告且退出码 0 才 ok
```

schema 升 `no-compile-warnings-gate@2`；self-test 用含三类警告的样例输出钉住
计数（3）、类别集合（`deprecated` / `deprecated_syntax` / `unused_value`）与定位。
`docs/ci.md` 同步改写。

踩坑：`String.prototype.match` 带 `g` 标志时返回**全部完整匹配、不含捕获组**，
`match(/Warning \(([a-z_]+)\)/g)[1]` 是 `undefined`——self-test 当场红了 `kinds: [null]`。
取捕获组要用不带 `g` 的正则。

## 五、门禁与发布

- `moon test --target all` 1253/1253（四目标；新增 3 条）
- `moon coverage analyze`：`ir/op.mbt` 未覆盖行归零
- `quality_gate -QualityOnly` 29/29
- `check_release_tags` `ok: true`
- `moon publish` `Server status: 200 OK`，tag `v0.1.322`，next 0.1.323

## 六、事实纠正

summary 里写「库包只剩零星几行」，实际 `moon coverage analyze` 是 **474 未覆盖行 / 43 文件**。
大头是 `cmd/`（main 250、bench 82、memcheck 28、convbench 18）与 `examples/` 的可执行入口，
那些不进测试是合理的；库包内确实只剩十余行（ir/model 4、ir/shape_infer 3、ir/planner 3、
ops/conv 3、sysinfo 6 等）。「nn 零未覆盖」这一条是对的。

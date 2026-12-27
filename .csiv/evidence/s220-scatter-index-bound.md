# S220 scatter_add 的索引进位上界：idx == last 从未被走过

**任务 ID**：S220（round 160）
**日期**：2026-12-27
**版本**：0.1.373
**文件**：`ops/scatter.mbt:38`；新增 `ops/scatter_index_bounds_sprint220_wbtest.mbt`

## 怎么找到的

`变异.py --files ops/scatter.mbt --seed 143 --max 20`：8 个候选，7 killed，**第 38 行
`>=→>` 存活**（`MS 0.875`）。同批 `ops/select.mbt` 5/5、`ops/take_rows.mbt` 9/9、
`ops/util.mbt` 11/11、`ops/pad.mbt` 17/17、`core/dtype.mbt` 6/6 全 `MS 1.0`。

```
ops/scatter.mbt:36-43
let last = t.shape[rank - 1]
for i, idx in index {
  if idx < 0 || idx >= last {
    raise @core.IndexOutOfBounds("scatter_add index {idx} at {i} outside [0, {last})")
  }
}
...
data[row * last + index[i]] = data[row * last + index[i]] + src.data[i]
```

## 为什么不是等价变异体

既有拒绝用例（`ops/ops_index_wbtest.mbt:545`）传的索引是 `5`，而 `last = 3`——
**远远越界**，`>=` 与 `>` 都拒。

唯一能区分两者的值是 `idx == last`，而这个值在当前实现里会造成**静默的跨行写**：

- `row = i / last`；`idx == last` 时写入偏移 `row * last + last`；
- 对这一行的非末行，这个偏移正好是**下一行的第一个元素**——越界检查已经放过，
  形状检查全对，不抛异常，一行更新悄悄进另一行；
- 对最后一行，偏移等于 `n`，越界写数组 → 进程崩（这就是定向破坏那次的
  `rc=4294967295`）。

所以这是**判据缺失**，而且缺的正好是把「崩溃」与「静默串行」区分开的那一次比较。

## 用例设计：三侧都钉

| 侧 | 断言 | 只缺这一侧会怎样 |
|---|---|---|
| 上界恰好越界 | `idx == 3`（`last = 3`）被拒，消息为 `scatter_add index 3 at 3 outside [0, 3)` | `>= → >` 静默成功，写进下一行 |
| 下界恰好越界 | `idx == -1` 被拒，消息点名 `at 0`；两条拒绝后基张量、源张量逐元素未变 | 负索引被当成合法索引（负偏移） |
| 最大合法值 | `idx == last - 1`（2）合法，`[2,3]` 两行各三元素全指列 2 → `[0,0,6, 0,0,15]` | 守卫收紧到 `>= last - 1` 时最大合法索引被拒；同时这一条钉住 `row * last + idx` 的行内步长 |

第三侧是关键：只钉「越界被拒」会让守卫**悄悄变紧**——一个把最大合法索引也拒掉的
实现，在「越界都拒了」的用例下同样全绿。

## 证据

- `moon test --target native -p walkzzz/torch/ops` → `Total tests: 263, passed: 263`，`rc=0`
- 定向破坏三处：
  - `idx >= last → idx > last`：新用例名出现在失败列表，整个测试进程被越界写带崩，`rc=4294967295`
  - `idx < 0 → idx <= 0`：`rc=2` 红（`idx = 0` 被误拒）
  - `idx >= last → idx >= last - 1`：`rc=2` 红（最大合法索引被误拒）
- 每次还原后 `SHA256` 回到 `a6d8d0a9c967…`（逐字节一致）
- 复跑 `变异.py --seed 143`：`candidates 8 / sampled 8 / killed 8 / survived 0 / MS 1.0`
- 全仓 `moon test --target native` → `1379/1379`，`rc=0`；本地门禁 `37/37`（第一次
  36/37 是 `moon fmt --check`，`moon fmt` 后复跑 37/37）

## 工具侧观察（本轮无脚本改动）

- `core/device.mbt` 的 6 个候选全是 `"DTypeMismatch: " + m` 这类**字符串拼接**，
  `+ → -` 过不了类型检查 → 6 个 `invalid`、`MS` 不可测。这是变异算子的覆盖面
  （String 没有 `-`），不是库的缺陷；但它说明**错误文案的拼装完全在变异测试射程之外**。
- 同理，`match` 里的**字符串字面量**（`"f32" =>`、`"unknown dtype"`）按 MUT-008 不是
  变异点。所以「dtype 名 / op 名的白名单」这类闸门只能靠**枚举全员的往返用例**来钉
  （已有先例：`tensor/format_dtype_sprint40_wbtest.mbt` 逐个 dtype 走
  `to_str` → `dtype_from_str`）。这一类已覆盖，本轮不重复造。

## 判定

库代码零改动——`idx >= last` 本来就是对的（半开区间），缺的是把上界钉在**恰好越界**
那个点上的用例。因此本版只加断言，`ops` 261 → 263。

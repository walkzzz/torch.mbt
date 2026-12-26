# S176 · 同一个 `to_int()` 判据的第三处

- 版本：0.1.332
- 发现阶段：pre-release
- 结论：修复并发布，1282/1282，门禁 29/29

## 一、扫描

按 S175 的教训（「修完之后再扫谁还在用同一个转换」），这一轮把全仓
`*.to_int()` 列了一遍，逐个问「这个值能不能从外部文档读进来」。

能读进来的候选，都在解析 JSON 的路径上：

| 位置 | 状态 |
|---|---|
| `optim/state.mbt` 的 `steps` | 0.1.330 已修 |
| `train/training_state.mbt` 的 `step` / `epoch` | 0.1.331 已修 |
| `optim/plateau_state.mbt` 的 `seen` / `bad` / `cooldown_left` / `reductions` | **未修** |
| `ir/shape_infer.mbt`、`ir/serialize.mbt`、`ir/model.mbt` 的维度 | 另案（维度还经 `numel` 的上限判据） |
| `tensor/*`、`ops/*`、`nn/*` 里的 `to_int()` | 输入是已校验的 `Int32` 或索引，不经外部文档 |

## 二、探针实测（已删）

```
seen=1e999           -> accepted, to_int() = 2147483647
seen=3e9             -> accepted, to_int() = 2147483647
bad=1e999            -> accepted
cooldown_left=1e999  -> accepted
reductions=1e999     -> accepted
seen=2147483647      -> accepted（合法，Int32 真能数到）
seen=-1              -> IoError: plateau state records a negative counter
```

## 三、危害

比前两处更直接，因为它落在**调度器**而不是计数器上：

- `bad` 饱和后恒大于 `patience` → 续训第一个没进步的 epoch 立刻降档，并且每步都降，
  一路到 `min_lr`
- `cooldown_left` 或 `reductions` 饱和 → 之后永远不再降档

两种都表现为「训练看着在跑、loss 在动，而学习率曲线已经死了」。

## 四、修复分两半

**判据上界进 `core`**：`core/shape.mbt` 新增

```moonbit
pub fn count_fits_int32(value : Double) -> Bool {
  value >= 0.0 && value <= numel_limit.to_double()
}
```

`numel_limit` 早就在那里（`Int32` 的上限，`numel` 用它判形状），所以这不是新造一个
常量，是把已有的一处真值暴露成可调用的判据。三次修复各写了一遍 `2147483648.0`，
第四次不该再写。

**调用点**：`plateau_state` 四个计数器各判一次，消息
`plateau state records \{what}=\{value}`；`state.mbt` 与 `training_state.mbt` 两处
换成同一个谓词。

**负数保留原句**：`plateau state records a negative counter`（`IoError`）。第一版我把
负数也并进了新消息，`state_payload_sprint32_wbtest.mbt:206` 立刻红——它钉的是 0.1.32
起的行为。按规则改回两层：负数（被改过的文档）与原句，超出范围（会饱和的值）与新句。
两种坏形状分开，分诊时才有用。

## 五、用例

`optim/plateau_counters_sprint176_wbtest.mbt` 三条：四个计数器的 `1e999` 与 `3e9`
都被拒且消息点名；`2147483647` 仍合法（上界闭）；负数仍报原 `IoError` 句子。

## 六、教训

**同一个缺陷形状出现第三次，就该把判据抽出来。** 前两次各自写了个字面量
`2147483648.0`，第三次才发现这是同一个问题——`to_int()` 饱和而不报错，这件事此前
只在三处注释里各写一遍。抽出来之后，`core` 里那段文档注释成了唯一需要读的地方。

另一条：**改既有消息会撞既有测试，那是规格在说话。** 负数情形的错误类型（`IoError`
而非 `InvalidArgument`）不是随意选的——`IoError` 表示「文档内容不对」，`InvalidArgument`
表示「参数不合法」，这里确实是前者。并进新消息就丢了这层区分。

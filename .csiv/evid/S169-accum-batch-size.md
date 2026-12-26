# S169 证据：accum 一族缺 batch_size 判据，于是 micro_batch 顶罪

## 探针

```
train_epoch_accum(batch_size=0,  micro_batch=8)  -> micro_batch 8 exceeds batch_size 0
train_epoch_accum(batch_size=-5, micro_batch=8)  -> micro_batch 8 exceeds batch_size -5
train_epoch_accum(batch_size=0,  micro_batch=0)  -> micro_batch must be positive, got 0
train_epoch_accum(batch_size=4,  micro_batch=8)  -> micro_batch 8 exceeds batch_size 4
train_epoch_accum(batch_size=4,  micro_batch=2)  -> 正常跑完
```

## 判读

前两条：用户传的 `micro_batch` 是默认值 8，完全合法；越界的是 `batch_size`。
报错说的是另一个参数。**判据拒得对，方向指错**——与 0.1.317 的「conv2d 负 padding
报 kernel larger than padded input」是同一个形状。

第三条更糟：两个参数同时越界时报 `micro_batch`，仍然没提 `batch_size`。

## 为什么只有 accum 一族

grep `batch_size` 的判据：

| 文件 | `batch_size <= 0` 判据 |
| --- | --- |
| `train/batching.mbt:70` | 有（`epoch_batches`） |
| `train/batching.mbt:97` | 有（`batches_per_epoch`） |
| `train/confusion.mbt:158` | 有 |
| `train/evaluate.mbt:65` | 有 |
| `train/regress.mbt:166` | 有 |
| `train/accum.mbt:150` | **无** |
| `train/accum.mbt:428` | **无** |
| `train/accum_validated.mbt:30` | **无** |

三处 `accum` 入口都只判 `micro_batch`，然后直接调 `epoch_batches`——那里会拒，
但拒的消息是 `epoch_batches: batch_size must be positive`，既不是调用者的名字，
也来得太晚（`micro_batch > batch_size` 先命中）。

## 修复

三处都补上，并且**放在 `micro_batch` 判据之前**：

```moonbit
if batch_size <= 0 {
  raise @core.InvalidArgument("batch_size must be positive, got \{batch_size}")
}
if micro_batch <= 0 { ... }
if micro_batch > batch_size { ... }
```

顺序本身就承载信息：两个参数同时非法时，先被点名的应该是真正出错的那个。

## 测试

`train/accum_batch_size_sprint169_wbtest.mbt` 2 条：

- `train_epoch_accum`：`(0,8)` / `(-5,8)` 报 `batch_size must be positive`；
  `(0,0)` / `(-1,-2)` 两个都越界时先报 `batch_size`；`(4,0)` / `(4,8)` 仍是原来的
  `micro_batch` 两条消息（顺序改动没有打乱既有判据）；`(4,2)` 正常跑完且 `batches > 0`。
- `fit_validated_accum`：`batch_size = 0` 与 `-3` 报同一条消息。

## 踩坑

`train/accum_wbtest.mbt` 里 `let opt : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.5)`
能编，是因为那个文件在包内有 `extend`；wbtest 里直接写 `model.parameters()` 会报
`Sequential has no method parameters`，要写 `@nn.Module::parameters(model)`。
另外 `let msg = fn(...) -> String { ... }` 里调用会 raise 的函数会撞 4122，
lambda 要写 `-> String raise`。

## 门禁与发布

- `moon test --target all` 1258/1258（新增 2 条）
- `docs/errors.md` 新增 `batch_size must be positive, got` 一行，`check_errors --since=HEAD` rc=0
- `quality_gate -QualityOnly` 29/29
- `check_release_tags` `ok: true`
- `moon publish` `Server status: 200 OK`，tag `v0.1.325`，next 0.1.326

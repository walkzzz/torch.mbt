# S218 变异扫荡：十个文件，零 survivor

**任务 ID**：S218（第五轮扫描的延续，round 158）
**起止**：2026-12-27
**工具**：`变异.py`（skill 1.50.0），`--syntax-cmd "moon check --target native"`，基线绿（`moon test --target native -p …` 全绿才开跑）
**版本**：未发版（库侧零缺陷）

## 为什么扫这一批

S217 的教训是：`Conv2d` 的 `fan_out` 只在 `init~` 换成 xavier 时才进界限，而既有用例从没传过 `init~`，于是这一行出了错也没人发现。本轮按同一思路找「**藏在非默认参数 / 非默认形状后面的判据**」，挑了九个还有算术分支的文件，外加一个先验怀疑对象 `ops/solve.mbt`。

## 结果（`.csiv/变异.jsonl` 逐行可查）

| 文件 | seed | 候选 | 采样 | killed | survived | MS | 备注 |
|---|---|---|---|---|---|---|---|
| `nn/pool.mbt` | 71 | 2 | 2 | 2 | 0 | 1.00 | smallSample |
| `nn/linear.mbt` | 73 | 3 | 3 | 3 | 0 | 1.00 | smallSample |
| `nn/init.mbt` | 79 | 8 | 8 | 8 | 0 | 1.00 | 达标样本 |
| `nn/batchnorm1d.mbt` | 83 | 3 | 3 | 3 | 0 | 1.00 | smallSample |
| `nn/groupnorm.mbt` | 89 | 5 | 5 | 5 | 0 | 1.00 | 达标样本 |
| `nn/embedding.mbt` | 97 | 2 | 2 | 2 | 0 | 1.00 | smallSample |
| `train/early_stop.mbt` | 101 | 7 | 7 | 7 | 0 | 1.00 | 达标样本 |
| `train/history.mbt` | 103 | 12 | 8 | 8 | 0 | 1.00 | 采样上限截断 |
| `ops/einsum.mbt` | 107 | 33 | 8 | 8 | 0 | 1.00 | 采样上限截断 |
| `train/topk.mbt` | 113 | 9 | 8 | 8 | 0 | 1.00 | 采样上限截断 |
| `ops/solve.mbt` | 109 | 0 | 0 | — | — | — | `insufficient-data` 退 3：无可变异位置 |

合计 **54 个有效变异，54 killed，0 survived**。四个文件的采样被 `--max 8` 截断（候选 12/33/9），**这部分是没看完的面，不是清洁证明**——只能记「已看的都杀掉了」。

## 两个值得记的判定

**`nn/linear.mbt` 不是第二个 `conv.mbt`。** `Linear::new` 走的是 `Init::fans([out_features, in_features])`，两个 fan 数由同一个调用按形状算出，不是两行独立算术；`Init::fans` 本身在 `nn/init.mbt` 里是 8/8 killed。同一课不会以同一形状重复出现。

**`ops/solve.mbt` 零候选是文件形态，不是测试强。** 它退 3 并明说「没有找到可变异位置」，`MS` 不可测。把它记成 1.0 就是把「没测」当「测得好」——这正是 skill 规则里 `smallSample` / `insufficient-data` 要拦住的东西。

## 与 S217 的区别（为什么这轮不发版）

S217 是**判据缺失**：变异存活 + 定向破坏确认「错误代码能过全套」。本轮零 survivor，说明这一批的既有断言已经盯住了被采样到的算术分支，没有可补的判据，也就不该为了「有产出」去造用例。**不凑新特性、不把干净读成待办**是 skill 规则 13 的棘轮方向。

## 工具侧无缺陷

`变异.py` 本轮没有暴露新问题：`--write` 同时写 `变异.json` 并追加 `变异.jsonl`（22 行，跨 11 轮）；`insufficient-data` 的退出码 3 与 `smallSample` 标记都按设计工作；`scope.restricted=true` 每次都在提示「`--cmd` 只跑单包，`examples`/`gradcheck`/`train` 里的断言看不见」。

## 复现命令

```
python scripts\变异.py D:\forMoonbit\torch.mbt --files nn/init.mbt \
  --cmd "moon test --target native -p walkzzz/torch/nn" \
  --syntax-cmd "moon check --target native" --max 8 --seed 79 --timeout 150 --write
```

其余九个文件同形，只换 `--files` / `--cmd` 的包名 / `--seed`。

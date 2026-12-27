# S214 — MS 是趋势，可工具只留了最后一个点

日期：2026-12-27｜结果：库侧 0 缺陷，工具侧 1 缺陷（skill 1.50.0）

## 1. 本轮扫描：训练层没有漏测

| 文件 | 候选 | 采样 | killed | survived | invalid | MS | 命令 |
|---|---|---|---|---|---|---|---|
| `train/accum.mbt` | 38 | 8 | 8 | 0 | 0 | 1.0 | `python scripts\变异.py D:\forMoonbit\torch.mbt --files "train/accum.mbt" --cmd "moon test --target native -p walkzzz/torch/train" --syntax-cmd "moon check --target native" --max 8 --seed 41 --timeout 150` |
| `train/regress.mbt` | 24 | 8 | 8 | 0 | 0 | 1.0 | 同上，`--files "train/regress.mbt" --seed 43` |

两者 rc=0。没有 survivor，也就没有可定向破坏的判据——这一层不补用例，不凑数。

## 2. 发现的缺陷在工具身上：趋势留不住

`变异.py --write` 只覆盖 `.csiv/变异.json`。连续五轮（S209-S213）的实测：

| 轮 | 文件 | MS | 落盘后还在吗 |
|---|---|---|---|
| S209 | `ops/util.mbt` | 1.0 | 否 |
| S210 | `ops/pool.mbt` | 0.875 | 否 |
| S211 | `core/shape.mbt` | 0.875→1.0 | 否 |
| S212 | `tensor/view.mbt` | 0.875 / 0.625（双口径） | 否 |
| S213 | `optim/scheduler.mbt` | 0.75→0.875 | 是（最后一轮） |

而 SKILL.md 写的是「MS 只作趋势、分母小的时候 100% 没有意义」——要求趋势，却只保留一个点。这不是文档瑕疵，是判据与实现不一致：`smallSample` 告警、`0.75 → 0.875` 这个「补一条用例换来 0.125」的账，都需要上一轮的数字才能读。

## 3. 修法（skill 1.50.0）

`--write` 时同时：

- 覆盖写 `.csiv/变异.json`（当前值，巡检读它判定律 3）；
- **追加**一行到 `.csiv/变异.jsonl`（趋势）：`at` / `pattern` / `cmd` / `candidates` / `sampled` / `killed` / `survived` / `invalid` / `MS` / `status` / `package` / `restricted` / `survivorLines`。

不自动回填前五轮：手写旧数字进 jsonl 看着像趋势，实际是回忆录。

## 4. 证据（命令 + 退出码）

```
python scripts\变异.py --selftest
  → {"status": "ok", "cases": 8}                                    rc=0

负向：把 append_history 的 "a" 改成 "w"（覆盖写）
  → {"status": "fail", "cases": 8, "failures": ["变异.jsonl 期望 2 行，实得 1 行"]}   rc=3
  还原后 SHA256 一致 → 复跑 rc=0

真跑两次 --write（torch，--max 2）
  → .csiv\变异.jsonl 两行：
     train/regress.mbt candidates=24 sampled=2 killed=2 MS=1.0 survivorLines=[]
     train/accum.mbt   candidates=38 sampled=2 killed=2 MS=1.0 survivorLines=[]
```

口径提示照旧：`--cmd` 只跑 `walkzzz/torch/train` 自己的用例，该包还被 `examples` 引用，所以本轮两次小样本运行都带 `restricted: true`、`smallSample: true`——只作趋势，不当达标证据。

## 5. 未做的事

- 未发版：本轮没有库代码改动，`next`=0.1.369 不消费。
- 未补用例：`accum`/`regress` 的 8/8 全杀，没有可修的判据。

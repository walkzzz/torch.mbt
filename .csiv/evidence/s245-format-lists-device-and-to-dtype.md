# S245 / 0.1.399 —— 序列化两侧名单（G28 + G06-device）+ 设备搬运（G07）+ `to_dtype`（G29）

输入是外部对 **0.1.397 已发布产物** 的复核（`mtorch-缺口总清单-0.1.397.md`）第 10 节
顺序的前四项。G37（0.1.398 未发布）在上一轮已闭环：注册表 `latest=0.1.398`。

## 1. G28（P0）：`F64` 存得下、读不回

### RED

```text
t = Tensor::from_data([1.0, 2.5], [2], dtype=F64)
t.serialize()      -> {"dtype":"f64","device":"cpu","shape":[2],...}
deserialize(...)   -> InvalidArgument: unknown dtype 'f64'
```

### 根因与修法

`serialize` 写的是 `DType::to_str()` 的输出；`dtype_from_str` 是一张手写名单，缺 `f64`。
补 `"f64" => @core.F64` 一行，并把用例改成**枚举写侧能产出的全部 dtype**：名单漂移是
这条缺口唯一的成因，只钉 `f64` 会让下一个新 dtype 重犯。

| 用例 | 改前 | 改后 |
|---|---|---|
| f64 往返 | `unknown dtype 'f64'` | dtype 与两个值原样回来（`cast_value` 恒等） |
| 七种 dtype 全枚举 | — | 逐个 `serialize → deserialize` 后 dtype 相等 |
| 非法名 `f8` | 拒（原有） | 不变 |

## 2. G06（device 半边）：`cuda:0` 存得下、读不回

同一条缺口的两处口子：写侧 `Device::to_str` 会产出 `cuda:<i>` / `npu:<i>`，读侧只认
`cpu` / `wasm`。

| 用例 | 改前 | 改后 |
|---|---|---|
| `CUDA(0)` 往返 | `unknown device 'cuda:0'` | `device == CUDA(0)`，值不变 |
| `NPU(12)`（多位数） | 同上 | 往返相等 |
| `tpu:0` / `cuda:` / `cuda:-1` / `cuda:+0` / `cuda: 1` / `cuda:1x` | 拒 | 仍拒（消息不变） |
| `cuda:4294967296` | —（旧解析不认任何序数） | 拒：**在乘之前判界**，否则回绕成 `0` |

序数的界必须前置：`4294967296 mod 2^32 == 0`，"先乘后判符号"会让一个指名设备 A 的文件
装成设备 0。

## 3. G07：`to(CUDA(0))` 的假搬运

| 用例 | 改前 | 改后 |
|---|---|---|
| `t.to(CUDA(0))` / `to(NPU(1))` | 成功，`describe()` 显示 `cuda:0`，算术照旧在 CPU | `BackendUnsupported: device cuda:0 has no backend: only cpu and wasm execute; the label is metadata, not a kernel` |
| `t.to(CPU)` / `to(WASM)` | 成功 | 成功（值不变） |
| `from_data(device=CUDA(0))` | 成功 | **不变**：标签是元数据，设备不匹配检查与序列化都要它 |

## 4. G29：`Tensor::to_dtype`

`to` 换设备、`to_dtype` 换 dtype。此前只有一半，f64 张量喂 f32 层只能出图手写数组。

| 用例 | 判据 |
|---|---|
| `f64 → f16` | `data[0] == F16.cast_value(0.1)` 且 `!= 0.1`（转换点只有 `cast_value` 一个主人） |
| 反向 | `backward_with(ones)` 后源张量 `grad == [1, 1]`，梯度按**源** dtype 累加 |
| `no_grad` | 结果 `requires_grad == false` 且是叶子 |
| 设备 / 名字 | `to_dtype` 不动 device，`name` 跟随 |

## 5. 定向破坏（负向证明）

| 破坏 | 改动 | 变红 |
|---|---|---|
| D 读侧忘掉 `f64` | 删 `"f64" => @core.F64` | 2 条（f64 往返、全枚举） |
| E 读侧拒绝 cuda 序数 | `if s.has_prefix("cuda:")` → `if false` | 1 条（cuda 往返） |
| F `to()` 不查后端 | `if !device.is_host()` → `if false` | 1 条（假搬运被拒） |

三次破坏后 `git status` 只剩本轮预期改动，文件已按备份还原。

## 6. 门禁

- `moon test`：全仓 **1490/1490**（0.1.398 为 1478，本版 +12）。
- `moon check --target all --deny-warn`：无警告。
- `node scripts/check_errors.mjs`：`ok: true`（新增两条消息登记）。
- `node scripts/check_roadmap_versions.mjs`：`ok: true`。

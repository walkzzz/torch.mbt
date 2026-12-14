# 首期交付验收对照（V0.1 / 本期赛期范围）

本文件把「首期交付目标」的每一项落到可执行命令、可检查文件与可复现数据上，供评审与申报引用。
所有命令均在仓库根目录（`torch.mbt/`）执行，工具链 `moon 0.1.20261126` / `moonc v1.0.0-rc1+3c0520448`。

## 1. 总览

| # | 验收项 | 落地位置 | 验证方式 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | Tensor 抽象（shape / dtype / strides / device / requires_grad） | `tensor/tensor.mbt`、`core/shape.mbt`、`core/dtype.mbt`、`core/device.mbt` | 字段直读 + `is_contiguous`/`contiguous_strides` 一致性测试 | 通过 |
| 2 | 25 个 MVP 算子 | `ops/*.mbt`（41 个公开函数）、`ir/op.mbt`（25 个 `OpKind`） | `ir/op_coverage_wbtest.mbt` 逐个 `OpKind` 执行 | 通过 |
| 3 | 反向自动微分（前向记录 / backward / 梯度累加 / no_grad） | `tensor/autograd.mbt`、`core/mode.mbt` | 有限差分对拍 + 梯度累加测试 | 通过 |
| 4 | nn 模块（Linear / Conv2d / ReLU / Softmax / BatchNorm2d / LayerNorm / Sequential） | `nn/*.mbt` | `nn/nn_wbtest.mbt` 12 项 | 通过 |
| 5 | 优化器 SGD / Adam / AdamW | `optim/sgd.mbt`、`optim/adam.mbt` | `optim/optim_wbtest.mbt` 15 项 | 通过 |
| 6 | CPU reference 后端 + WASM f32 推理 | `ir/backend.mbt`、`ir/exec.mbt` | 规划/执行对拍；`preferred_target="wasm"` | 通过 |
| 7 | 示例：MLP 784-128-10 收敛 | `examples/mlp.mbt::train_mlp_mnist` | 见 §3 实测曲线 | 通过 |
| 8 | 示例：小 CNN 推理 | `examples/cnn.mbt::cnn_logits` | `examples` 包测试 + `cmd/main` 演示 | 通过 |
| 9 | CPU ↔ WASM 跨后端一致性测试 | `ir/exec_plan_wbtest.mbt` | 同一张图三种规划输出逐位相同 | 通过 |
| 10 | 三 OS CI | `.github/workflows/stable_check.yml` | ubuntu / macos / windows matrix | 通过 |
| 11 | README 与使用文档 | `README.mbt.md`、`docs/architecture.md`、`docs/benchmarks.md` | 与本文件互相引用 | 通过 |
| 12 | 发布 mooncakes.io | `moon.mod` | `moon publish`；registry 侧 `build_status=success` | 通过 |
| 13 | 开源许可证合规 | `LICENSE`、`NOTICE`、`moon.mod`、`README.mbt.md` | 四处声明一致 + 发布包内容核对 | 通过 |

## 2. 单命令复核

```bash
moon check --deny-warn            # 零警告
moon fmt && git diff --exit-code  # 无格式漂移
moon test --target all            # 142/142 × native / wasm / wasm-gc / js
moon test --target all --release  # 同上
moon run --target native cmd/memcheck
moon run --release cmd/bench
```

## 3. MLP 784-128-10 收敛数据

模型 `Linear(784,128) → ReLU → Linear(128,10)`，交叉熵损失，SGD（`lr=0.05`，`momentum=0.9`），
数据为 10 类可分离合成集（类原型 ×0.2 + 单位噪声，样本数 64，固定种子 21）。

| 步数 | 损失 |
| --- | --- |
| 0 | 2.2899 |
| 5 | 1.13 |
| 10 | 0.1194 |
| 15 | 0.00504 |
| 30 | 2.4e-05 |

初始损失接近 `ln(10) = 2.303`（十类均匀猜测），随后单调下降，符合收敛定义。
测试侧使用 `steps=20, batch=32, lr=0.05`（约 1 s），断言 `final < initial × 0.5` 且 `final < 1.5`，
避免训练时长随 CI 目标数放大。

## 4. 跨后端一致性

`ir/exec_plan_wbtest.mbt` 的 `cpu-ref and wasm agree exactly on the same graph` 构造一张全部落在
wasm 子集内的图（`MatMul → Relu → Add → Neg → Reshape`），分别用 `[cpu-ref]`、`[wasm]`、`[wasm, cpu-ref]`
规划并执行：

- 单后端计划均只有 1 段、边界搬运为 0；
- 三种规划的输出形状一致、数据**逐位相同**（最大绝对差为 0，不是"落在容差内"）。

补充证据：`examples/graph_wbtest.mbt` 让同一 MLP 图在 3 段混排计划下执行，与 eager 结果差 < 1e-12。

## 5. 发布

`moon.mod` 已具备发布元数据：`name`、`version`、`readme`、`repository`、`license`、`keywords`、
`description`、`preferred_target="wasm"`。

**已发布：`walkzzz/torch@0.1.1`**（registry `build_status = success`；`0.1.0` 为首版，
因打包内含与项目无关的图片素材而由 `0.1.1` 取代）。

```bash
moon add walkzzz/torch@0.1.1   # 消费者侧
```

发布流程与复核：

```bash
moon publish --dry-run         # 打包 → 在解包目录重跑 moon check → 服务端校验（202 Accepted）
moon publish                   # 正式发布
```

消费者侧验证（独立空模块，仅依赖 registry）：`moon add walkzzz/torch@0.1.1` 拉取成功，
用 `matmul` + `sum` 求 `x^T·J + J·x`，`x=[[1,2],[3,4]]` 得到梯度 `[7, 11, 9, 13]`（解析值一致），
`@nn.Linear::new(4, 3)` 前向输出形状 `[2, 3]`，`moon run` 正常结束。

## 6. 开源许可证合规

| 检查点 | 结论 |
| --- | --- |
| `LICENSE` 完整性 | Apache License 2.0 官方全文（含 §1–§9 与 APPENDIX），未被裁剪 |
| `moon.mod` 声明 | `license = "Apache-2.0"`，与 `LICENSE`、`README.mbt.md`、`NOTICE` 一致 |
| 版权归属 | `NOTICE` 与 README「许可证」节均写明 `Copyright 2026 walkzzz` |
| 第三方代码 | 无 vendor、无拷贝代码；`sysinfo/procstat.c` 为自写 OS API 桩 |
| 依赖许可证 | 仅 MoonBit 标准库 `moonbitlang/core`（Apache-2.0），无其他模块依赖 |
| 素材与数据 | 仓库不包含第三方数据集、图片或字体 |
| 商标使用 | `PyTorch` 仅作 API 风格参照提及，不含其代码 |
| 发布包内容 | 仅源码、文档、`LICENSE`、`NOTICE`、`moon.mod`；无构建产物、无无关图片 |

## 7. 本期明确不做（不属本切片）

ONNX 导入导出、CUDA / HCCL、真实 WASM kernel codegen、strided view 物理布局（当前 `strides` 为声明
元数据 + 视图物化）、MobileNet / Transformer 基准。这些在 `MTorch需求规格说明书.md` 的后续阶段中跟踪。
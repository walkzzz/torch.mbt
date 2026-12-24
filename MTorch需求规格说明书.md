# MTorch 需求规格说明书

> 项目名称：MTorch  
> 项目定位：面向 MoonBit 生态的张量计算、自动微分与多后端 AI 框架  
> 文档类型：正式需求文档  
> 文档版本：V1.0  
> 文档状态：评审稿  
> 适用对象：框架研发、编译器研发、后端研发、算法迁移、平台架构、项目管理人员

---

## 1. 修订记录

| 版本 | 日期 | 修订人 | 修订说明 |
|---|---|---|---|
| V0.1 | 2026-12-13 | MTorch 项目组 | 初步提出 PyTorch / Torch 能力向 MoonBit 迁移设想 |
| V0.5 | 2026-12-13 | MTorch 项目组 | 补充 IR、多后端架构、MoonBit 多后端关系 |
| V0.8 | 2026-12-13 | MTorch 项目组 | 增加 CANN / 昇腾 NPU 后端设计 |
| V1.0 | 2026-12-13 | MTorch 项目组 | 形成全面正式需求规格说明书 |

---

## 2. 引言

### 2.1 编写目的

本文档用于定义 MTorch 的目标、范围、功能需求、非功能需求、系统架构、IR 设计、多后端设计、CNN/GPU/NPU 等后端接入规范、开发路线、验收标准、风险与依赖。

本文档是 MTorch 项目研发、评审、迭代计划和验收的共同基线。任何后续设计、接口和实现不得以“临时兼容”为由绕过本文档定义的架构边界。

### 2.2 项目背景

PyTorch 已成为深度学习建模和科研实验的主流框架，但其核心实现、张量运行时、自动微分、算子体系及硬件后端主要围绕 Python/C++ 生态构建。MoonBit 作为一门面向工业应用、具备多后端编译能力和强类型系统的语言，需要建立原生 AI 计算栈，以支持：

1. 在 MoonBit 中定义模型、张量、自动微分和优化器。
2. 将同一套模型语义部署到不同执行环境。
3. 通过统一 IR 对接 CPU、WASM、LLVM、libtorch、ONNX Runtime、CUDA、CANN 等后端。
4. 面向国产硬件，尤其是昇腾 NPU / CANN 软件栈，建立可持续演进的适配路径。
5. 支撑端侧、云端、浏览器、嵌入式和 NPU 推理等多种场景。

MTorch 并非简单将 PyTorch 源码移植到 MoonBit，也不是将 Torch 源码逐行翻译为 MoonBit。MTorch 应抽象出与 PyTorch 相似的使用体验，并围绕 MoonBit 语言能力、多后端编译和异构硬件执行重新实现。

### 2.3 项目范围

MTorch V1.0 需求范围包括：

- MoonBit 原生张量对象与张量 API。
- 计算图 / IR 表达。
- Shape、dtype、device、layout 推导。
- 基础算子库。
- 自动微分。
- 优化器。
- 多后端抽象。
- CPU reference 后端。
- libtorch native 后端。
- WASM 后端。
- ONNX 导出与 ONNX Runtime 后端。
- CUDA 后端规划。
- CANN / 昇腾 NPU 后端。
- 模型加载、序列化与部署。
- 图优化、子图切分与后端选择。
- 可观测性、测试、基准与验收体系。

MTorch V1.0 不要求：

- 完全兼容 PyTorch 所有 API。
- 完整复现 PyTorch 的 C++ 扩展生态。
- 第一阶段即支持全部训练场景。
- 第一阶段即支持所有 CANN 动态 shape 或自定义算子能力。
- 第一阶段即完成 GPU / NPU 全算子自研 kernel。

### 2.4 术语与缩略语

| 术语 | 全称 | 释义 |
|---|---|---|
| MTorch | MoonBit Torch | 面向 MoonBit 的张量计算与 AI 框架 |
| Tensor | 张量 | 多维数组抽象，包含 shape、dtype、device、layout 等信息 |
| IR | Intermediate Representation | 中间表示 |
| MTensor IR | MTorch Tensor IR | MTorch 的张量语义中间表示 |
| Graph IR | Graph Intermediate Representation | 计算图层面的 IR |
| Exec IR | Execution IR | 绑定后端后的执行计划 IR |
| Autograd | Automatic Differentiation | 自动微分 |
| Backend | 后端 | 负责执行或编译 IR 的目标环境 |
| CPU reference | CPU 参考后端 | 纯 MoonBit 或 C fallback 实现，用于正确性基线 |
| WASM | WebAssembly | Web / 沙箱部署目标 |
| ONNX | Open Neural Network Exchange | 模型交换格式 |
| LLVM | Low Level Virtual Machine | 编译器基础设施 |
| CUDA | Compute Unified Device Architecture | NVIDIA GPU 计算平台 |
| cuBLAS / cuDNN | NVIDIA 计算库 | GPU 矩阵与深度神经网络库 |
| CANN | Compute Architecture for Neural Networks | 昇腾异构计算架构 |
| NPU | Neural Processing Unit | 神经网络处理器 |
| AscendCL / ACL | Ascend Computing Language | 昇腾运行时编程接口 |
| GE | Graph Engine | CANN 图引擎 |
| ATC | Ascend Tensor Compiler | 昇腾模型转换工具 |
| OM | Offline Model | 昇腾离线模型 |
| aclnn | Ascend CL NN | CANN 神经网络单算子接口 |
| Ascend C | Ascend C | 昇腾自定义算子开发语言 |
| HCCL | Huawei Collective Communication Library | 昇腾集合通信库 |

---

## 3. 总体目标

### 3.1 产品目标

MTorch 应成为 MoonBit 生态中的基础 AI 计算框架，提供类似 PyTorch 的张量建模体验，同时支持从桌面、浏览器、服务端到 NPU 的统一部署。

### 3.2 核心目标

1. **统一 API**  
   提供 MoonBit 原生张量、算子、神经网络模块、自动微分和优化器 API。

2. **统一 IR**  
   定义与后端无关的 MTensor IR，避免上层 API 与硬件后端强耦合。

3. **多后端执行**  
   同一模型可以通过不同后端执行，包括 CPU reference、libtorch、WASM、ONNX Runtime、CUDA、CANN。

4. **图优化能力**  
   支持 shape 推导、常量折叠、公共子表达式消除、算子融合、死代码消除、子图切分与后端分配。

5. **CANN 一等支持**  
   面向昇腾 NPU 建立图模式、单算子模式、OM 离线模式、Ascend C 自定义算子和 HCCL 分布式能力。

6. **MoonBit 原生融合**  
   适配 MoonBit 多后端编译体系，支持 native、WASM、JS、LLVM 或 C 等目标。

7. **可测试与可验证**  
   建立跨后端数值一致性、shape 一致性、性能回归、模型端到端和硬件兼容性测试。

### 3.3 非目标

1. 不追求与 PyTorch 源码级兼容。
2. 不在 V1.0 中完整支持动态 shape 图编译。
3. 不在 V1.0 中承诺所有后端支持训练。
4. 不将厂商后端细节暴露给用户 API。
5. 不在核心 IR 中出现 `cuda_*`、`cann_*`、`wasm_*` 等后端私有算子。

---

## 4. 用户画像与使用场景

### 4.1 用户画像

| 用户类型 | 核心诉求 |
|---|---|
| MoonBit 应用开发者 | 用 MoonBit 直接构建和调用 AI 模型 |
| 编译器 / AI 框架研发者 | 基于 MTensor IR 接入新硬件或新运行时 |
| 算法工程师 | 使用 PyTorch 风格 API 开发模型并迁移到多后端 |
| 端侧 / 浏览器开发者 | 将小模型部署到 WASM / JS 环境 |
| 昇腾平台开发者 | 将模型部署到 CANN / NPU |
| 高性能计算研发者 | 通过 LLVM / CUDA / CANN 优化关键算子 |
| 项目负责人 | 通过稳定架构降低跨硬件开发和维护成本 |

### 4.2 典型场景

#### 场景一：MoonBit 原生训练小模型

用户用 MTorch 定义 MLP 或 CNN，在 CPU reference 或 libtorch native 后端上训练，验证算法正确性。

#### 场景二：浏览器端推理

用户训练得到模型后导出为 MTorch 模型包或 ONNX，通过 WASM 后端在浏览器中执行推理。

#### 场景三：服务端高性能推理

用户在服务端通过 libtorch、LLVM native 或 ONNX Runtime 后端执行推理。

#### 场景四：昇腾 NPU 推理

用户将模型子图 lowering 到 Ascend Graph 或 OM，通过 AscendCL 在昇腾 NPU 上执行。

#### 场景五：异构多后端执行

大型模型一部分控制流在 CPU，主计算子图在 NPU/GPU，采样或后处理在 CPU/WASM 端执行。

---

## 5. 总体架构需求

### 5.1 分层架构

MTorch 分为七层：

```text
1. 用户 API 层
   Tensor / nn / optim / autograd / data / model

2. 图与自动微分层
   Graph IR / Autograd / Shape & Dtype 推导

3. MTensor IR 层
   后端无关的张量语义 IR

4. 优化与规划层
   常量折叠 / CSE / Fusion / Backend Planner / Subgraph Partition

5. Backend Lowering 层
   将 MTensor IR 转换为后端执行计划

6. Runtime 层
   内存管理 / Stream / Event / Device / Allocator / Copy

7. Backend 层
   CPU / libtorch / WASM / ONNX / CUDA / CANN / LLVM
```

### 5.2 核心架构原则

1. **语义与执行分离**  
   IR 表达数学语义，后端决定执行方式。

2. **API 与后端分离**  
   用户 API 不直接调用 CUDA、CANN 或 WASM 私有接口。

3. **自动微分与后端分离**  
   Autograd 在图 IR 或 MTensor IR 高层完成，不在每个后端重复实现。

4. **后端能力声明化**  
   每个后端必须声明支持的 op、dtype、device、layout、shape 限制和成本模型。

5. **渐进式 lowering**  
   不要求一次从高层图降到硬件代码，应允许多阶段降级。

6. **可回退执行**  
   当高性能后端不支持某些算子时，可 fallback 到 CPU reference 或 libtorch。

7. **可观测性优先**  
   每阶段 IR、后端分配、图切分、内存和耗时均应可 dump、可追踪。

---

## 6. 功能需求

## 6.1 Tensor 与基础类型

### 6.1.1 功能描述

MTorch 应提供 Tensor 抽象，至少包含以下元数据：

- shape
- dtype
- device
- layout
- strides
- requires_grad
- name
- backend_hint
- memory handle
- tensor id

### 6.1.2 需求项

| 编号 | 需求 | 优先级 |
|---|---|---|
| T-001 | 支持 `Tensor` 抽象，不暴露后端私有对象给用户 | P0 |
| T-002 | 支持 shape 静态推导和运行时校验 | P0 |
| T-003 | 支持 dtype：F32、F16、BF16、I32、I64、BOOL | P0 |
| T-004 | 支持设备：CPU、WASM、CUDA、NPU | P0 |
| T-005 | 支持 requires_grad 与 grad 字段 | P0 |
| T-006 | 支持 view、reshape、transpose、contiguous 语义 | P0 |
| T-007 | 支持Tensor序列化与反序列化 | P1 |
| T-008 | 支持外部内存句柄，如 libtorch tensor、ACL device memory、CUDA memory | P1 |

---

## 6.2 张量算子

### 6.2.1 MVP 算子

MVP 必须支持：

- zeros
- ones
- full
- arange
- add
- sub
- mul
- div
- neg
- matmul
- transpose
- reshape
- reduce_sum
- reduce_mean
- reduce_max
- softmax
- relu
- sigmoid
- tanh
- conv2d
- max_pool2d
- batch_norm
- layer_norm
- linear
- cross_entropy

### 6.2.2 扩展算子

后续应支持：

- embedding
- dropout
- attention
- scaled_dot_product_attention
- layernorm fusion
- gelu
- silu
- adamw
- topk
- argmax
- gather
- scatter
- slice
- concat
- pad
- einsum
- lstm / gru，视后端能力而定

---

## 6.3 神经网络模块

MTorch 应提供类似 PyTorch 的模块体系。

### 6.3.1 必须支持

- Module
- Linear
- Conv2d
- ReLU
- Sigmoid
- Tanh
- Softmax
- BatchNorm2d
- LayerNorm
- Sequential
- Dropout
- Embedding

### 6.3.2 第二阶段支持

- MultiheadAttention
- TransformerEncoder
- TransformerDecoder
- LSTM
- GRU
- U-Net 组件
- CNN backbone 组件

---

## 6.4 自动微分

### 6.4.1 功能要求

1. 支持前向图记录。
2. 支持反向图生成。
3. 支持梯度累加。
4. 支持叶子节点参数管理。
5. 支持 `no_grad` 或等价机制。
6. 支持自定义 Op 的反向规则注册。
7. 自动微分不得依赖具体后端实现。

### 6.4.2 设计约束

Autograd 应该作用于 Graph IR 或高层 MTensor IR。  
如果后端支持原生 autograd，例如 libtorch，可以作为执行优化，但不能成为 MTorch autograd 的唯一实现。

---

## 6.5 优化器

MVP 必须支持：

- SGD
- Adam
- AdamW

第二阶段支持：

- RMSprop
- Adagrad
- LambdaLR
- StepLR
- CosineAnnealingLR

优化器应支持：

1. 参数驻留 device。
2. 参数更新可在 CPU、NPU 或 GPU 上执行。
3. 支持混合精度下的 master weight 策略。
4. 支持梯度裁剪。

---

## 7. IR 需求

## 7.1 IR 分层

MTorch 至少需要三层 IR。

### 7.1.1 Graph IR

职责：

- 记录用户模型计算。
- 保留高层语义。
- 用于 autograd。
- 用于 shape/dtype 推导。
- 用于图优化。

示例：

```text
linear_out = linear(input, weight, bias)
relu_out = relu(linear_out)
```

### 7.1.2 MTensor IR

职责：

- 后端无关的张量语义。
- 描述 matmul、conv、softmax、reduce 等基础或复合 op。
- 不出现 CUDA、CANN、WASM 等后端特有 op。

示例：

```text
%tmp = tensor.matmul %x, %w
%out = tensor.relu %tmp
```

### 7.1.3 Exec IR

职责：

- 绑定后端。
- 绑定内存计划。
- 绑定流、事件、设备。
- 绑定 kernel 或 runtime 调用。

示例：

```text
%tmp = call @cann.graph.matmul(%x_npu, %w_npu)
%out = call @cann.graph.relu(%tmp)
```

## 7.2 IR 基本属性

每个 IR Value 至少包含：

- value id
- tensor type
- shape
- dtype
- device
- layout
- memory hint
- producer node
- consumer nodes

每个 IR Op 至少包含：

- op kind
- op attrs
- inputs
- outputs
- source location
- shape function
- dtype function
- backend annotations

## 7.3 IR 约束

1. 核心 IR 不得包含厂商私有算子。
2. 核心 IR 不得直接引用 C/C++ 指针类型。
3. 核心 IR 不得假设同步执行。
4. 核心 IR 不得假设 tensor 连续。
5. 核心 IR 不得假设 shape 完全静态。
6. 后端可通过 annotation 扩展 IR，但不能破坏核心语义。

---

## 8. 多后端需求

## 8.1 后端总体要求

每个后端必须实现：

```moonbit
trait Backend {
  name(Self) -> String
  supports_op(Self, op : Op) -> Bool
  estimate_cost(Self, op : Op, ctx : CostContext) -> f64
  lower(Self, graph : Graph) -> ExecPlan
}
```

可选择性实现：

```moonbit
trait DeviceBackend {
  alloc(Self, desc : TensorDesc) -> TensorHandle
  free(Self, handle : TensorHandle) -> Unit
  copy_host_to_device(Self, src, dst) -> Unit
  copy_device_to_host(Self, src, dst) -> Unit
  create_stream(Self) -> Stream
  synchronize(Self, stream : Stream) -> Unit
}
```

## 8.2 Backend Planner

Backend Planner 必须：

1. 遍历图中每个 op。
2. 查询所有候选后端是否支持。
3. 根据成本模型选择后端。
4. 将连续相同后端的 op 聚类为 subgraph。
5. 在子图边界插入 copy 和 layout conversion。
6. 生成多后端 Exec IR。

## 8.3 后端清单

| 后端 | 定位 | MVP 要求 | 扩展要求 |
|---|---|---|---|
| CPU reference | 正确性基线、fallback | 必须 | 支持全部 MVP op |
| libtorch native | 高性能 CPU / CUDA 基础后端 | 必须 | 训练、ATen op |
| WASM | 浏览器 / 沙箱推理 | 必须 | SIMD、小模型推理 |
| ONNX | 模型交换与推理 | 必须 | ONNX Runtime 后端 |
| LLVM / C | 原生 kernel codegen | 可选 | 自定义 kernel 编译 |
| CUDA | NVIDIA GPU | 规划 | cuBLAS/cuDNN、自定义 kernel |
| CANN | 昇腾 NPU | 必须 | Graph、OM、Ascend C、HCCL |

---

## 9. MoonBit 编译与运行需求

## 9.1 与 MoonBit 多后端关系

MoonBit 编译器已有从 Core IR 到 MCore IR、CLambda IR，再进入 WASM、JS、C、LLVM 等后端的分层思想。MTorch 应在 MoonBit 多后端之上建立 AI 张量 IR，不直接依赖 MoonBit 编译器内部 IR。

MTorch 与 MoonBit 的关系：

```text
MoonBit 用户代码
  ↓
MTorch API
  ↓
MTorch Graph IR / MTensor IR
  ↓
MoonBit native/wasm/js 编译
  ↓
AI Backend Runtime
```

## 9.2 MoonBit Native

要求：

1. 通过 FFI 调用 libtorch、ONNX Runtime、ACL、CUDA 等 C ABI。
2. 支持静态或动态链接。
3. 支持构建脚本管理外部依赖。
4. 支持错误从 C ABI 边界安全返回 MoonBit。

## 9.3 WASM

要求：

1. 支持 f32 MVP。
2. 支持线性内存上的 Tensor storage。
3. 支持 `tensor.matmul`、`relu`、`softmax`、`reduce_sum`。
4. 第一阶段不要求训练。
5. 后续支持 WASM SIMD。

## 9.4 JS

JS 后端不是 MVP 性能重点。  
可通过模型加载、数据预处理、调用 ONNX Runtime Web 或 WASM 后端实现。

---

## 10. CANN / 昇腾 NPU 后端需求

## 10.1 目标

CANN 后端应使 MTorch 能够在昇腾 NPU 上执行 MTensor IR，并支持单算子执行、图执行、离线 OM 执行、自定义算子和分布式通信。

## 10.2 总体定位

CANN 应作为一类综合后端，而不是 CUDA 的简单替代：

```text
CANN Backend
  ├── ACL Runtime
  ├── aclnn 单算子
  ├── Ascend Graph / GE
  ├── ATC / OM
  ├── Ascend C 自定义算子
  └── HCCL 分布式通信
```

## 10.3 CANN 执行模式

### 10.3.1 aclnn 单算子模式

用途：

- MVP 打通。
- Eager 执行。
- 动态 shape 初版。
- 单算子精度验证。

需求：

1. 支持 aclInit / aclFinalize。
2. 支持 device、context、stream、event。
3. 支持 device memory 分配与释放。
4. 支持 host-device copy。
5. 支持 `aclnn` workspace 查询和执行。
6. 支持 stream synchronize。
7. 支持算子级 dump 和 profiling。

### 10.3.2 Ascend Graph / GE 图模式

用途：

- 高性能推理。
- 子图整体下沉。
- 利用 CANN 图优化和融合。

需求：

1. MTensor IR 可转换为 Ascend Graph。
2. 支持 Data、Const、NetOutput。
3. 支持 MVP op 到 Ascend Graph op 的映射。
4. 支持 BuildGraph。
5. 支持 RunGraph 或 RunGraphWithStreamAsync。
6. 支持 graph cache。
7. 支持 shape 固定后的图复用。
8. 支持图编译失败时 fallback 到 aclnn 或 CPU。

### 10.3.3 OM 离线模式

用途：

- 固定 shape 推理部署。
- 端侧 / 边缘部署。
- 减少运行时编译开销。

需求：

1. 支持由 MTensor IR 生成 ATC 可用输入。
2. 支持生成 `.om`。
3. 支持加载 `.om`。
4. 支持模型输入输出描述。
5. 支持模型执行。
6. 支持 SoC 版本、batch size、dtype、layout 等编译参数记录。
7. OM 产物必须视为与 CANN 版本、SoC 和 shape 绑定的制品。

## 10.4 CANN Tensor 与 Layout 需求

CANN 后端必须支持：

- FP32、FP16、BF16、INT32、INT64、BOOL，具体取决于硬件和 CANN 版本。
- NCHW、NHWC 与 NPU 运行时建议格式之间的转换。
- 权重离线预处理和缓存。
- device resident tensor。
- 非连续 tensor 的物化或 layout conversion。

## 10.5 CANN Op 支持

MVP NPU 推理至少支持：

- MatMul / Linear
- Conv2D
- BatchNorm
- ReLU
- MaxPool / AvgPool
- Softmax
- ReduceSum / ReduceMean
- Reshape
- Transpose
- Concat
- Gather，视版本支持
- LayerNorm，视版本支持

训练扩展需要：

- 反向 matmul
- 反向 conv
- batch norm backward
- optimizer update
- loss scaling
- gradient all-reduce

## 10.6 自定义算子

需求：

1. 当 MTensor op 不被 CANN 内置算子支持时，允许 fallback。
2. 对高频缺失算子，应支持 Ascend C 或 TBE 自定义算子。
3. 自定义算子必须声明：
   - op type
   - 输入 / 输出 dtype
   - shape infer
   - attrs
   - format
   - shape 范围
   - dynamic shape 策略
4. 自定义算子必须纳入 MTorch op registry。
5. 自定义算子不得破坏 MTensor IR 的后端无关性。

## 10.7 HCCL 分布式需求

第二阶段支持：

- AllReduce
- Broadcast
- AllGather
- ReduceScatter
- 多 NPU device 管理
- gradient all-reduce
- data parallel training

## 10.8 CANN 切图规则

CANN 切图必须遵循：

1. 尽量扩大 NPU 子图，减少 host-device copy。
2. 控制流、采样、文件 IO 等可保留在 CPU。
3. 小算子链如果 copy 成本高于执行收益，应不选中 NPU。
4. layout conversion 尽量前移到权重准备或输入预处理。
5. graph/OM 应缓存，避免重复编译。
6. 每个子图边界必须显式记录 copy、format、dtype 和 shape。

---

## 11. 内存与设备管理

## 11.1 Tensor Storage

Tensor storage 应抽象为：

```text
Storage {
  device
  memory_handle
  offset
  size
  owner
}
```

## 11.2 Allocator

需求：

1. CPU allocator。
2. WASM linear memory allocator。
3. CUDA device allocator。
4. ACL device allocator。
5. 支持 memory pool。
6. 支持 tensor lifetime 分析。
7. 支持 inplace 优化，但必须可关闭。
8. 支持 memory dump 与 leak check。

## 11.3 Device Residency

要求：

- Tensor 可以长期驻留 NPU/GPU。
- model parameter 可一次性拷贝后复用。
- optimizer state 可在 device 上维护。
- 用户输入可选择是否同步返回 host。

---

## 12. 模型格式与序列化

## 12.1 MTorch Model Package

应定义 `.mtm` 或等价模型包格式，包含：

- IR graph
- parameters
- shape 信息
- dtype 信息
- metadata
- backend hints
- version
- checksum

## 12.2 外部模型

需支持：

1. ONNX 导入或转换。
2. PyTorch 模型通过 ONNX 进入 MTorch。
3. CANN OM 作为部署产物管理。
4. 权重格式可支持 safetensors 或等价安全格式。

---

## 13. 性能需求

## 13.1 通用性能目标

1. CPU reference 用于正确性，不以极致性能为目标。
2. libtorch backend 应接近相同硬件上 libtorch 原生执行。
3. WASM 后端应支持小模型低延迟推理。
4. CUDA 后端关键算子应调用 cuBLAS/cuDNN 或自研 kernel。
5. CANN 后端应尽量使用 graph mode 或 OM，减少单算子 launch 开销。
6. NPU/GPU 后端必须避免不必要的 host-device copy。

## 13.2 基准模型

第一阶段基准：

- MLP：784-128-10
- CNN：CIFAR 小模型
- MobileNet 级别模型，作为扩展目标
- Transformer block，作为扩展目标

## 13.3 性能指标

需记录：

- 端到端延迟
- 吞吐
- P50/P95/P99
- 内存峰值
- device memory
- 图编译时间
- 首次推理耗时
- 稳态推理耗时
- 数据拷贝时间
- 算子耗时分布

## 13.4 实现侧的性能承诺

§13.1–13.3 规定的是「应当记录哪些性能量」，不是承诺值。实现侧对外承诺的是五条**可判定的门槛**：
PC-1 复杂度增长比、PC-2 跨后端比、PC-3 参考机回归预算、PC-4 内存上限、PC-5 基准完备性。
每条绑定一条命令与一道会失败的 CI 门禁（`node scripts/check_perf_commit.mjs`，`perf-commit@1`），
未过即 CI 红、不发版：

- 承诺书（一页纸，可单独提交）：`docs/perf-commitment-letter.md`
- 约定全文、逐轮观测与违约处置：`docs/perf-commitment.md`
- 机器可读基线与机器指纹：`docs/perf-baseline.json`

PC-2 的判定域由基线清单 `cross_backend_items` 固定（15 项），不由每轮测量的结果反向决定：
否则同一台机器复跑时某项跨过 0.5 ms 分辨率，参与项数就会变，承诺里写死的项数随之失效。
清单内某项本轮快到接近计时器分辨率时，记「分辨率不足」不判违约但逐项列出，且一轮超过 3 项即判红。

不承诺跨机器的绝对毫秒；GPU / CUDA / CANN / ONNX 后端尚未落地，按 §13.1 第 4–6 条在落地时再补
对应承诺（没有可测对象就不给数字）。

---

## 14. 精度需求

## 14.1 数值一致性

跨后端比较应定义容差：

| dtype | rtol | atol |
|---|---:|---:|
| F32 | 1e-4 | 1e-5 |
| F16 | 1e-2 | 1e-3 |
| BF16 | 5e-2 | 5e-3 |

特殊算子，如 softmax、layernorm、conv、matmul，可根据硬件累积精度调整，但必须在测试报告中披露。

## 14.2 精度模式

支持：

- strict fp32
- mixed fp16
- bf16
- deterministic mode，尽量保证确定性

CANN 和 CUDA 的混合精度策略必须显式配置，不得隐式改变用户语义。

---

## 15. 可观测性与调试需求

## 15.1 IR Dump

必须支持 dump：

- Graph IR
- MTensor IR
- Backend assignment
- Subgraph partition
- Exec IR
- CANN Graph / OM 编译输入
- layout conversion 决策

## 15.2 Profiling

支持：

- 每个 op 耗时
- host-device copy 耗时
- kernel 耗时
- graph compile 时间
- memory alloc / free
- CANN profiling
- CUDA profiling
- WASM runtime 耗时

## 15.3 错误报告

错误必须包含：

- 错误类别
- op 名称
- shape / dtype / device
- source location
- backend
- 建议修复方式

---

## 16. 安全与稳定性需求

1. FFI 调用不得越界。
2. 外部 handle 必须具备生命周期管理。
3. shape 乘积必须防止整数溢出。
4. `reshape` / `slice` / `gather` 必须检查边界。
5. 模型文件加载必须校验版本和 checksum。
6. 后端不支持 op 时不得静默错误执行。
7. CANN/CUDA 错误必须转换为 MoonBit 可处理错误。
8. 图编译缓存必须带版本键，避免使用过期产物。

---

## 17. 接口需求

## 17.1 用户 API 示例

```moonbit
let x = Tensor.randn([1, 3, 224, 224], dtype=F32, device=NPU(0))
let model = Sequential[
  Conv2d(3, 16, 3, padding=1),
  ReLU(),
  MaxPool2d(2),
  Flatten(),
  Linear(16 * 112 * 112, 10)
]

let y = model.forward(x)
```

## 17.2 Backend 选择

```moonbit
let ctx = Context::new()
ctx.backend_planner.add_backend(CannBackend::new())
ctx.backend_planner.add_backend(LibTorchBackend::new())
ctx.backend_planner.add_backend(WasmBackend::new())

let y = ctx.run(model, x)
```

## 17.3 强制设备

```moonbit
ctx.set_default_device(NPU(0))
```

## 17.4 图模式

```moonbit
ctx.set_mode(GraphMode::CannGraph)
```

---

## 18. 测试需求

## 18.1 单元测试

覆盖：

- Tensor 创建
- shape infer
- dtype infer
- 每个 op 前向
- 每个 op 反向
- serialization
- backend registry
- planner
- graph partition

## 18.2 跨后端一致性测试

同一模型在：

- CPU reference
- libtorch CPU
- WASM
- ONNX Runtime
- CUDA
- CANN

之间比较输出和梯度。

## 18.3 CANN 专项测试

1. 单算子 aclnn 测试。
2. Ascend Graph 编译测试。
3. OM 编译与加载测试。
4. FP16/BF16 精度测试。
5. 静态 shape 回归。
6. 多 batch bucket 测试。
7. NPU 与 CPU 输出误差分析。
8. Host-device copy 开销分析。
9. graph cache 测试。
10. 自定义算子测试。
11. HCCL 多卡测试。

## 18.4 性能测试

每个版本必须提供：

- benchmark 表
- 环境信息
- CANN / 驱动 / SoC 版本
- 编译器版本
- shape
- dtype
- 输入分布
- 冷启动 / 稳态耗时

---

## 19. 开发路线图

## Phase 0：需求与架构冻结

周期：2 周

交付：

- IR schema
- Backend trait
- Tensor ABI
- 版本策略
- 测试规范

## Phase 1：MVP CPU + libtorch

周期：6-8 周

交付：

- Tensor
- Graph IR
- Autograd
- 基础 op
- CPU reference
- libtorch native
- MLP / CNN 示例

## Phase 2：WASM + ONNX

周期：6-8 周

交付：

- WASM f32 推理
- ONNX export
- ONNX Runtime backend
- 模型包格式

## Phase 3：CANN NPU 推理

周期：8-12 周

交付：

- ACL runtime
- aclnn 单算子
- Ascend Graph
- OM 导出
- 静态 shape 推理
- 精度测试

## Phase 4：CUDA 推理

周期：6-10 周

交付：

- CUDA runtime
- cuBLAS / cuDNN op
- memory pool
- multi-stream
- accuracy test

## Phase 5：训练与分布式

周期：12 周以上

交付：

- NPU/GPU autograd 全链路
- optimizer device residency
- HCCL / NCCL
- mixed precision
- data parallel training

## Phase 6：自定义算子与自动优化

周期：持续

交付：

- Ascend C op registry
- CUDA kernel registry
- fusion planner
- autotune
- layout transform optimizer

---

## 20. 里程碑验收标准

## M1：MVP 可运行

- Tensor / Autograd / Linear / ReLU / Softmax 可用。
- CPU reference 和 libtorch backend 通过测试。
- MLP 可训练和推理。

## M2：部署可用

- WASM 推理可运行。
- ONNX export 可运行。
- 模型包可加载。

## M3：CANN 可用

- 至少 MatMul、Conv2D、ReLU、Softmax 可在 NPU 上运行。
- 至少一种 CNN 或 MLP 完成端到端推理。
- NPU 与 CPU 输出误差满足精度阈值。
- Ascend Graph 或 OM 路径至少一条打通。

## M4：高性能推理

- graph cache 可用。
- layout conversion 可追踪。
- host-device copy 可观测。
- 稳态性能达到项目设定目标。

## M5：训练与分布式

- 至少 MLP 或 CNN 可在 NPU/GPU 训练。
- optimizer state 可驻留 device。
- 多卡 all-reduce 可用。

---

## 21. 风险与应对

| 风险 | 影响 | 应对策略 |
|---|---|---|
| PyTorch API 兼容范围过大 | 项目失控 | 只做 PyTorch 风格，不做全兼容 |
| 过早实现 autograd | 架构返工 | 先固定 Graph IR 和反向规则接口 |
| 每后端单独做 autograd | 维护爆炸 | Autograd 放在 IR 高层 |
| CANN 动态 shape 复杂 | 工期不可控 | 从静态 shape 和图模式开始 |
| NPU copy 开销吞掉收益 | 性能不佳 | 子图切分、权重常驻、graph cache |
| layout 转换隐藏错误 | 精度问题 | layout conversion 显式进 IR |
| WASM 生态能力不足 | 模型覆盖有限 | MVP 只支持 f32 小模型推理 |
| 自定义算子过多 | 长期维护成本高 | 优先内置算子和融合，审慎新增 |
| 后端版本差异 | 兼容性问题 | 版本矩阵和 CI 硬件池 |
| IR 过早绑定厂商 | 架构污染 | 核心 IR 禁止厂商算子 |

---

## 22. 依赖条件

## 22.1 软件依赖

- MoonBit 工具链
- LLVM，可选
- libtorch
- ONNX / ONNX Runtime
- CUDA / cuBLAS / cuDNN，可选
- CANN Toolkit
- AscendCL
- aclnn
- GE / ATC
- HCCL，训练阶段使用

## 22.2 硬件依赖

- x86_64 / ARM64 CPU
- NVIDIA GPU，CUDA 阶段
- 昇腾 NPU，CANN 阶段
- WASM 运行时，如浏览器、Node.js、Wasmtime

## 22.3 组织依赖

- AI 框架团队
- 编译器团队
- 后端 / 硬件团队
- 算法验证团队
- 测试 / CI 团队

---

## 23. 开放问题

1. MTorch 模型包名最终采用 `.mtm` 还是其他后缀。
2. 是否第一阶段支持 BF16，取决于目标硬件和 MoonBit FFI 支持。
3. WASM 后端是否接入 WASI NN，还是直接实现本地 kernel。
4. CANN 静态图入口优先 Ascend Graph 还是 ATC/OM。
5. 训练阶段是否需要完整 Torch 风格 `nn.Module` 状态字典。
6. ONNX 作为导中间格式还是仅为外部互通格式。
7. LLVM/C backend 是否作为统一 kernel codegen 层。
8. 是否定义稳定 C ABI，供所有 backend runtime 复用。
9. 是否支持多后端同时执行单一模型，还是仅支持整体选择。
10. 是否支持量化，如 INT8，及其在 NPU/WASM 上的路径。

---

## 24. 结论

MTorch 的正式建设方向应为：

1. 以 MoonBit 原生 API 建立 PyTorch 风格开发体验。
2. 以 Graph IR 和 MTensor IR 作为统一语义核心。
3. 以后端能力声明、成本模型和子图切分实现多后端。
4. 以 CPU reference 和 libtorch 建立正确性基线。
5. 以 WASM 和 ONNX 建立部署能力。
6. 以 CANN 作为国产 NPU 一等后端，覆盖 aclnn、Ascend Graph、OM、Ascend C 和 HCCL。
7. 以可观测、可测试、可回退的工程体系保证长期演进。

MTorch 的核心不是“移植 PyTorch 源码”，而是“在 MoonBit 上重建张量语义、自动微分、IR 系统、多后端 lowering 和异构运行时”。只要坚持这一原则，MTorch 就可以同时覆盖 MoonBit 原生、WASM、服务端、GPU 和昇腾 NPU 等不同目标。

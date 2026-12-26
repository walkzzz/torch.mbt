// Learn more about moon.mod configuration:
// https://docs.moonbitlang.com/en/latest/toolchain/moon/module.html
//
// To add a dependency, run this command in your terminal:
//   moon add moonbitlang/x
//
// Or manually declare it in `import`, for example:
// import {
//   "moonbitlang/x@0.4.6",
// }

name = "walkzzz/torch"

version = "0.1.342"

readme = "README.mbt.md"

repository = "https://github.com/walkzzz/torch.mbt"

license = "Apache-2.0"

keywords = [
  "torch",
  "tensor",
  "autograd",
  "deep-learning",
  "ai",
  "wasm",
  "inference",
]

preferred_target = "wasm"

description = "面向 MoonBit 的张量计算、自动微分与多后端 AI 框架 — PyTorch 风格 Tensor/nn/optim API + 分层 IR + CPU/WASM 多后端（长期：ONNX / 昇腾 CANN）"

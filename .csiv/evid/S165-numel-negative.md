# S165 证据：三份 numel 是三份不同的规矩

## 探针（改前）
```
numel_of([-1, 4])  -> no error        （返回 -4）
numel_of([4, -3])  -> no error
@core.numel([-1, 4]) -> "negative dimension in shape"
```

## 判读
前两轮（0.1.316 / 0.1.320）我把三份实现当成「同一算法的三个副本」，只对齐了上限、0 轴、文案。
`@core.numel` 有第四格判据——负轴——手写的两份没有。

危害路径：`numel_of([-1,4])` 返回 -4 → 调用方 `Array::make(-4)` → `PanicError`，
测试进程退出，调用方的 `try` 救不了（PanicError 不是 TorchError）。

## 修复
两份手写实现都改成入口：
```
pub fn numel_of(shape : Array[Int32]) -> Int32 raise @core.TorchError {
  @core.numel(shape)
}
```
判据只剩 `core/shape.mbt` 一处，将来改上限口径只改那里。

## 测试
ops/numel_negative_axis_sprint165_wbtest.mbt 2 条：
- 负轴拒（首位 / 末位 / 与 core 逐字相同）
- 上限、0 轴、常规、空形状行为不变

四目标 1249/1249。ops/pkg.generated.mbti 只有实现变，签名不变。

## 副产品
`nn/` 的覆盖率是 100%（50 个文件里 30+ 是 wbtest）——我原本以为「nn 一层没进过闭环」，
`moon coverage analyze` 直接否掉了这个判断。选目标不能凭印象。

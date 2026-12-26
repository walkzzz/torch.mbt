# S160 证据：numel_of 静默回绕

## 现象
`ops/util.mbt::numel_of`：
```
pub fn numel_of(shape : Array[Int32]) -> Int32 {
  let mut n = 1
  for d in shape { n = n * d }
  n
}
```
Int32 累乘，超限静默回绕。而 `core/shape.mbt::numel` 是 Int64 累乘 + 判 numel_cap + 抛错。同一件事两份判据。

## 探针（改前）
`numel_of([65536, 65536])` → 0（真实乘积 2^32）。
调用方 `Array::make(0)` 拿到的是一块合法空缓冲，坐标却按 2^32 个位置展开。
`elementwise` / `gather` / `index` / `pad` / `reduce` / `select` 全部走这一份。

实际后果：越限时不是「在哪里算错就在哪里报」，而是等 `tracked_output` 里的
`@core.numel(out_shape)` 在下游拒，报错地点离出错加法隔了好几层。

## 修复
```
pub fn numel_of(shape) -> Int32 raise @core.TorchError {
  let cap = @core.numel_cap()
  if shape.any(fn(d) { d == 0 }) { return 0 }        // 0 轴先短路
  let mut n : Int64 = 1L
  for d in shape {
    n = n * d.to_int64()
    if n > cap { raise ...("shape [dims] needs N elements, above the {cap} limit") }
  }
  n.to_int()
}
```
`broadcast_index_map` 跟着加 raise。

## 判据顺序的缺陷（本轮第二个真缺陷）
按轴累乘时，`[2^30, 2, 0]` 会在 `2^30 * 2` 这步超限 —— 但它的实际元素数是 0（有 0 轴）。
初版实现就误报了。加 0 轴短路后正确。

## 消息格式
`\{shape}` 会把 Array 的方括号再套一层（`[[65536, 65536]]`），必须手拼 `shape.map(...).join(", ")`。

## 测试
ops/numel_of_judge_sprint160_wbtest.mbt 3 条：
- 越限拒绝（2^32 / 逐步停在第二步 / 2^31 刚越 1）
- 0 轴与合法形状不变（含 `[2^30, 2, 0]`、空形状）
- broadcast_index_map 同判据

四目标 1242/1242。

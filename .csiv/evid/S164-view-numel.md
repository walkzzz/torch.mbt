# S164 证据：view.mbt 第三份 numel_of

## 现状（改前）
```
fn numel_of(shape : Array[Int32]) -> Int32 {
  let mut n = 1
  for d in shape { n = n * d }
  n
}
```
私有，两处调用：
- view.mbt:73 `reshape` 的长度校验：`if numel_of(target) != self.numel() { raise ...cannot reshape }`
- view.mbt:278 `cat` 的缓冲分配

## 缺陷链
`zeros([0]).reshape([65536, 65536])`：
1. `numel_of([65536, 65536])` 在 Int32 里回绕成 0
2. `self.numel()` 也是 0
3. `0 != 0` 为假 → **校验通过**，一个空张量被承认可以变成 2^32 个元素
4. 直到下游 `tracked_output` 里的 `@core.numel` 才拒

S155（0.1.311）曾把这条链钉成「下游会拒」——那是对现状的容忍，不是对判据的要求。

## 修复
与 `@core.numel` / `ops/util.mbt` 同一判据：0 轴短路 → Int64 逐步累乘 → 超 cap 抛
`shape [dims] needs N elements, above the {cap} limit`。
现在 `reshape` 自己就拒。

## 顺带：permute_data 不重算
它交换两轴后调 `numel_of(shape)` 求元素数，而交换轴根本不改变元素个数 —— 答案是 `data.length()`。
直接加 `raise` 会传染到 backward 闭包 `fn(g) { acc_grad(self, permute_data(...)) }`（闭包类型不接受 raise），
而正确答案本来就不需要算，所以改用 `data.length()`，签名保持不 raise。

## 测试
tensor/view_numel_judge_sprint164_wbtest.mbt 3 条：
- reshape 越限自拒（空输入 / 非空输入 / 逐步停报 2147483648）
- 0 轴与合法路径不变（`[2^30, 2, 0]` 合法、`[6] -> [2,3]`、长度不符仍报 cannot reshape）
- transpose 不再重算元素数（`[2,3,4] -> [4,3,2]`，numel 24）

四目标 1247/1247。errors 门首次报「新增消息未登记 tensor/view.mbt」，补登记后 rc=0。

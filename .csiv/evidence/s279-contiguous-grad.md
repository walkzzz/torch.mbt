# S279 / 0.1.434：`Tensor::contiguous()` 接回自动微分链路（issue #6 / N-G12）

## 1. 起点（issue #6 复现）

`w = from_data(..., [3,4], requires_grad=true)`、`x = from_data(..., [2,4])`：

- `matmul(w, x.t()).requires_grad == true`
- 再 `.transpose(0,1).requires_grad == true`
- 再 `.contiguous().requires_grad == false`（断图）

根因：`contiguous()` 原先直接 `Tensor::from_data(self.data.copy(), ...)`，没有把 `self`
登记为 parent，也没有设置 `grad_fn`；与 0.1.219 修过的 `copy()` 是同一个缺口，只因为它
一直被认为是「用来脱链的克隆」而保留下来。下游 tied lm_head 的 `matmul(embed, xᵀ)` 每轮前向
都要物化连续副本，于是整条训练链在 `contiguous` 处断掉。

## 2. 改动

`tensor/tensor.mbt::Tensor::contiguous` 改为：

```moonbit
pub fn Tensor::contiguous(self : Tensor) -> Tensor raise @core.TorchError {
  self.copy()
}
```

`copy()` 的既有语义即为所需：独立缓冲、保留 `requires_grad`（`no_grad` 下不记录）、
登记 `self` 为 parent、`grad_fn` 把上游梯度原样 `acc_grad` 回源张量、保留 `name`。
`detach()` 仍是共享缓冲且断链的入口，`detach().copy()` 可得到独立缓冲的断链副本。

## 3. 判据（`ops/contiguous_grad_sprint279_wbtest.mbt`，4 条）

1. **issue #6 五行探针 + 闭式梯度**：`[3,4]` 的 `w` 乘 `[2,4]` 的 `x.t()` → `transpose(0,1)`
   → `contiguous()`；断言 `w/x/y/yt/z` 的 `requires_grad`（`w/y/yt/z` 真，`x` 假）、
   `z.graph_size() == 5`、`sum(z).backward()` 后 `w.grad` 为 `[6,8,10,12]×3`。把 `contiguous`
   改回裸 `from_data` 时 `z.requires_grad` 与梯度断言即红。
2. **非 1 梯度转置视图**：`[2,3]` 的 `x` 转置后 `contiguous()` 与 `[3,2]` 权重逐元素相乘再
   反向，`x.grad` 逐元素等于 `[10,30,50,20,40,60]`；丢 parent 或转错轴即红。
3. **`no_grad` 不记录**：`@core.no_grad(() => x.contiguous())` 的 `requires_grad` 为假、
   `graph_size == 1`。
4. **独立缓冲**：修改 `x.contiguous()` 的结果不回写 `x`。

## 4. 测试与门禁

- `moon test --target native -p ops`：487/487（新增 4 条，原 483）。
- 全仓 native 测试 1700 条；质量门禁 37/37。
- 文档：`docs/limits.md` 副本与链路行、`docs/roadmap.md` Phase 84、`CHANGELOG.md`。

## 5. 教训

`copy` / `to` / `contiguous` 三个「复制数据」入口各自手写过一遍 `from_data + data.copy`，
0.1.219 只修了 `copy`，`to` 恰好写了链路，`contiguous` 被文档写成「用于脱链」因而漏掉。
这次不再保留第二套实现，`contiguous` 直接委托 `copy`，以后链路口径只有一处。
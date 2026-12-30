# S272 / 0.1.427 证据：dtype 是存贮位宽，不是内核位宽

- 收件箱条目：`i-3` / GitHub issue #3 `[N-G11]`（`route: clarify`，issue 建议的修法即「文档层面先写明」）。
- 代码事实：`Tensor.data : Array[Double]`；`tracked_output`（`tensor/autograd.mbt`）把整块输出缓冲按
  `dtype.cast_value` 舍入一次；`backward` 的 `acc_grad` 原样拷贝 f64 缓冲，不按父 dtype 舍入。
- 新用例：`ops/dtype_storage_width_sprint272_wbtest.mbt` 3 条（存贮舍入、f64 累加探针、f32 = cast(f64) + 梯度 f64）。
- 结果：`moon test --target native -p ops` 458/458；根 `moon test --target native` 1668/1668。
- 定向破坏：`DType::cast_value` 的 `F32` 臂改成 `value` → 新用例 1 在 `cast_value did not run` 处红、
  用例 2 的探针红；恢复后全绿。
- 边界：SIMD / 真 32 位内核属 issue #2（N-G7），本版不声称提速。

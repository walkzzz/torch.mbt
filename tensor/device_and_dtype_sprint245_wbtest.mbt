///|
/// S245 / G07：`to(CUDA(0))` 曾经静默成功，张量标着 `cuda:0`，每一步算术仍在本进程
/// 里跑。用户以为在用 GPU，拿到的是更慢的 CPU 数字，而且没有任何提示。
///
/// 现在 `to` 在目标设备没有后端时抛 `BackendUnsupported`。`CUDA(i)` / `NPU(i)` 作为
/// 标签仍然合法（设备不匹配的检查、序列化都要它），所以 `from_data(device=...)` 不动，
/// 被拦的是"用户要求的一次搬运"。
///
/// S245 / G29：`to` 换设备、`to_dtype` 换 dtype，两者都是"同一份值换一个坐标"。此前
/// 只有 `to`，于是 f64 张量喂 f32 层只能出图手写数组，梯度断在调用点。

///|
test "s245 moving to a backend that does not exist is refused, not faked" {
  let t = Tensor::from_data([1.0, 2.0], [2])
  for dev in [@core.CUDA(0), @core.NPU(1)] {
    let err = try {
      ignore(t.to(dev))
      ""
    } catch {
      @core.BackendUnsupported(m) => m
      other => "unexpected: \{other.to_string()}"
    }
    assert_true(err.contains("has no backend"))
    assert_true(err.contains("only cpu and wasm execute"))
  }
}

///|
test "s245 the two host devices still move" {
  for dev in [@core.CPU, @core.WASM] {
    let t = Tensor::from_data([1.0, 2.0], [2], requires_grad=true).to(dev)
    assert_true(t.device == dev)
    assert_eq(t.data[0], 1.0)
  }
}

///|
test "s245 to_dtype casts values and records the dtype" {
  let t = Tensor::from_data([0.1, 1.0 / 3.0], [2], dtype=@core.F64)
  let half = t.to_dtype(@core.F16)
  assert_true(half.dtype == @core.F16)
  // The cast is `DType::cast_value`, the single place that defines storage
  // precision -- not a re-derivation here.
  assert_eq(half.data[0], @core.F16.cast_value(0.1))
  assert_true(half.data[0] != 0.1)
  // And back: f16 -> f64 is exact, the way a widening cast must be.
  let wide = half.to_dtype(@core.F64)
  assert_eq(wide.data[1], half.data[1])
}

///|
test "s245 to_dtype stays on the tape with an identity backward" {
  let x = Tensor::from_data([2.0, 3.0], [2], requires_grad=true)
  let y = x.to_dtype(@core.F64)
  assert_true(y.requires_grad)
  // d(sum(cast(x)))/dx = 1 per element, accumulated into the source; the seed
  // is the same ones a scalar `sum` would have produced.
  y.backward_with(Tensor::from_data([1.0, 1.0], [2], dtype=@core.F64))
  assert_eq(x.grad.unwrap()[0], 1.0)
  assert_eq(x.grad.unwrap()[1], 1.0)
}

///|
test "s245 to_dtype inside no_grad records nothing" {
  let x = Tensor::from_data([1.0], [1], requires_grad=true)
  let y = @core.no_grad(() => x.to_dtype(@core.F32))
  assert_true(!y.requires_grad)
  assert_true(y.is_leaf())
}

///|
test "s245 to_dtype keeps the device and the name" {
  let x = Tensor::from_data([1.0], [1], dtype=@core.F32).set_name("weight")
  let y = x.to_dtype(@core.F64)
  assert_true(y.device == @core.CPU)
  assert_eq(y.name, "weight")
}

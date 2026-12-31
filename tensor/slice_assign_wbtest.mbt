///|
/// N-G14 / issue #8 的 tensor 层契约：就地写不变量（位置、同对象、版本计数、
/// dtype 取整、拒绝越界/形状漂移/梯度张量，且拒绝时不留半截写入）。
/// 与 `concat` 的逐位对齐在 `ops/slice_assign_wbtest.mbt`（那里才有 concat/narrow）。

///|
test "slice assign writes the addressed block in place and returns dst" {
  // [2, 3, 5, 4]，沿 dim=2 在 offset=1 写入 [2, 3, 2, 4]
  let dst = zeros([2, 3, 5, 4])
  let src_data : Array[Double] = []
  for i in 0..<(2 * 3 * 2 * 4) {
    src_data.push((i + 1).to_double())
  }
  let src = Tensor::from_data(src_data, [2, 3, 2, 4])
  let written = dst.slice_assign(src, 2, 1)
  // 就地写：同一个张量（id 相同），形状不变
  assert_eq(written.id, dst.id)
  assert_true(written.shape == [2, 3, 5, 4])
  // 逐元素核对映身：dst[b, h, 1 + t, d] == src[b, h, t, d]
  for b in 0..<2 {
    for h in 0..<3 {
      for t in 0..<2 {
        for d in 0..<4 {
          let got = dst.at([b, h, 1 + t, d])
          assert_eq(got, src.at([b, h, t, d]))
        }
      }
    }
  }
  // offset 之外（t=0 与 t=3、t=4）仍是 0
  assert_eq(dst.at([0, 0, 0, 0]), 0.0)
  assert_eq(dst.at([0, 0, 3, 0]), 0.0)
  assert_eq(dst.at([1, 2, 4, 3]), 0.0)
}

///|
test "slice assign honours negative dim and dtype rounding" {
  let dst = zeros([4, 6], dtype=@core.F32)
  let src = Tensor::from_data([1.0, 2.0, 3.0, 4.0], [4, 1])
  let _ = dst.slice_assign(src, -1, 2)
  for row in 0..<4 {
    assert_eq(dst.data[row * 6 + 2], (row + 1).to_double())
  }
  assert_eq(dst.data[0], 0.0)
  assert_eq(dst.data[5], 0.0)
  // f32 缓冲：写 0.1 得到的是 f32 的那一份，不是 f64 的 0.1
  let f32_dst = zeros([2], dtype=@core.F32)
  let _ = f32_dst.slice_assign(Tensor::from_data([0.1], [1]), 0, 1)
  assert_eq(f32_dst.data[1], @core.F32.cast_value(0.1))
  assert_true(f32_dst.data[1] != 0.1)
  // 上面那条走的是「同 dtype 纯拷贝」分支：`from_data` 默认就是 F32，源里的 0.1 早已是
  // f32 的那一份。跨 dtype 的分支要另一条用例，否则「拷贝时忘记取整」不会被任何断言看见
  // （本版定向破坏 M4 就存活在这里）。
  let cross = zeros([2], dtype=@core.F32)
  let _ = cross.slice_assign(
    Tensor::from_data([0.1], [1], dtype=@core.F64),
    0,
    0,
  )
  assert_eq(cross.data[0], @core.F32.cast_value(0.1))
  assert_true(cross.data[0] != 0.1)
}

///|
test "slice assign refuses out of range writes and shape drift" {
  let dst = zeros([2, 4, 8, 4])
  let ok = zeros([2, 4, 3, 4])
  let cases : Array[String] = []
  // 越界：offset 6 + 3 > 8
  let _ = try {
    let _ = dst.slice_assign(ok, 2, 6)
  } catch {
    @core.IndexOutOfBounds(m) => cases.push(m)
    other => fail("unexpected: \{other.to_string()}")
  }
  // 负 offset
  let _ = try {
    let _ = dst.slice_assign(ok, 2, -1)
  } catch {
    @core.IndexOutOfBounds(m) => cases.push(m)
    other => fail("unexpected: \{other.to_string()}")
  }
  // 秩不同
  let _ = try {
    let _ = dst.slice_assign(zeros([2, 4, 3]), 2, 0)
  } catch {
    @core.ShapeMismatch(m) => cases.push(m)
    other => fail("unexpected: \{other.to_string()}")
  }
  // 非 dim 维不一致
  let _ = try {
    let _ = dst.slice_assign(zeros([2, 3, 3, 4]), 2, 0)
  } catch {
    @core.ShapeMismatch(m) => cases.push(m)
    other => fail("unexpected: \{other.to_string()}")
  }
  // src 在 dim 上比 dst 还长
  let _ = try {
    let _ = dst.slice_assign(zeros([2, 4, 9, 4]), 2, 0)
  } catch {
    @core.ShapeMismatch(m) => cases.push(m)
    other => fail("unexpected: \{other.to_string()}")
  }
  // dim 越界
  let _ = try {
    let _ = dst.slice_assign(ok, 4, 0)
  } catch {
    @core.IndexOutOfBounds(m) => cases.push(m)
    other => fail("unexpected: \{other.to_string()}")
  }
  // `offset + len` 在 Int32 里回绕：`2^31 - 1 + 3` 变负数，`> shape[d]` 为假。
  // 用 Int64 判之后必须在写入前拒掉（此前会带着回绕后的下标进拷贝循环）。
  let _ = try {
    let _ = dst.slice_assign(ok, 2, 2147483647)
  } catch {
    @core.IndexOutOfBounds(m) => cases.push(m)
    other => fail("unexpected: \{other.to_string()}")
  }
  assert_eq(cases.length(), 7)
  // 拒绝发生在任何写入之前：dst 仍是全 0
  let mut i = 0
  while i < dst.numel() {
    assert_eq(dst.data[i], 0.0)
    i = i + 1
  }
}

///|
test "slice assign refuses grad tensors instead of cutting the graph" {
  let dst = zeros([2, 4, 8, 4])
  let with_grad = Tensor::from_data(
    Array::make(2 * 4 * 1 * 4, 0.5),
    [2, 4, 1, 4],
    requires_grad=true,
  )
  let mut saw_src = false
  let _ = try {
    let _ = dst.slice_assign(with_grad, 2, 0)
  } catch {
    @core.InvalidArgument(m) => saw_src = m.contains("no autograd edge")
    other => fail("unexpected: \{other.to_string()}")
  }
  assert_true(saw_src)
  let grad_dst = zeros([2, 4, 8, 4], requires_grad=true)
  let mut saw_dst = false
  let _ = try {
    let _ = grad_dst.slice_assign(zeros([2, 4, 1, 4]), 2, 0)
  } catch {
    @core.InvalidArgument(m) => saw_dst = m.contains("no autograd edge")
    other => fail("unexpected: \{other.to_string()}")
  }
  assert_true(saw_dst)
}

///|
test "slice assign bumps the version counter on every write" {
  let dst = zeros([2, 2, 4, 2])
  let before = dst.version_count()
  let _ = dst.slice_assign(ones([2, 2, 1, 2]), 2, 0)
  let _ = dst.slice_assign(ones([2, 2, 1, 2]), 2, 1)
  assert_eq(dst.version_count(), before + 2)
}

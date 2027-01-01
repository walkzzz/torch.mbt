///|
/// `matmul` 在 prefill 形状上的耗时：`k = n = 768`（FFN 的 `[768, 768]`），`m` 从 2 到 64。
///
/// 这一轮的改动是 `matvec_pair_into`：两行输入共享一遍权重读。判据只看同一轮内的
/// 绝对微秒与有效算力（`2·m·k·n / t`），因为这台机器的绝对值在几分钟内会漂。

///|
fn mm_filled(n : Int32) -> Array[Double] {
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = ((i * 7 % 13).to_double() - 6.0) * 0.125
  }
  data
}

///|
fn mm_time_us(iters : Int32, body : () -> Unit) -> Double {
  let start = @mbench.monotonic_clock_start()
  for _ in 0..<iters {
    body()
  }
  @mbench.monotonic_clock_end(start) / iters.to_double()
}

///|
fn main {
  let k = 768
  let n = 768
  let b = @tensor.Tensor::from_data_unchecked(mm_filled(k * n), [k, n])
  println(
    "k=\{k} n=\{n}，每次 matmul 的微秒与有效算力（10 次取最快，5 轮取最小）：",
  )
  for m in [2, 4, 8, 16, 32, 64] {
    let a = @tensor.Tensor::from_data_unchecked(mm_filled(m * k), [m, k])
    let mut best = 1.0e18
    for _ in 0..<5 {
      let us = mm_time_us(10, () => ignore(@ops.matmul(a, b)) catch { _ => () })
      if us < best {
        best = us
      }
    }
    let gflops = 2.0 *
      m.to_double() *
      k.to_double() *
      n.to_double() /
      (best / 1.0e6) /
      1.0e9
    println("  m=\{m}  \{best} us  \{gflops} GFLOP/s")
  }
}

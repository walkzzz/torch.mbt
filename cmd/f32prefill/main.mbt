///|
/// f32 权重在 **prefill** 形状下还赢不赢 f64。
///
/// 0.1.475 只在 decode（rows = 1）上量过：同参数量 down 块 f64 1589 µs →
/// f32 569 µs。但 `linear_transposed_f32` 对所有 rows 都用同一个
/// `linear_row_f32_into`（八个输出行一组、内层沿 `p` 扫一遍权重），
/// 也就是**每多一行输入就要把整块权重再扫一遍**；而 f64 侧 rows ≥ 65 走的是
/// `matmul_kernel_into` 的分块路，权重块能喂给多行复用。
///
/// 所以这里按 rows ∈ {1, 8, 32, 64, 128, 512} 把三条路并排量一遍，
/// 看 f32 的优势在 prefill 里剩下多少、从哪一行开始掉。
///
/// 计时口径同 `cmd/decodestep`：同进程、每档 5 轮取最小。

///|
fn pf_fill(n : Int32, shape : Array[Int32], seed : Int32) -> @tensor.Tensor {
  let data = Array::makei(n, i => ((i * seed % 23).to_double() - 11.0) * 0.01)
  @tensor.Tensor::from_data_unchecked(data, shape)
}

///|
fn pf_best_us(iters : Int32, rounds : Int32, body : () -> Unit) -> Double {
  let mut best = 1.0e18
  for _ in 0..<rounds {
    let start = @mbench.monotonic_clock_start()
    for _ in 0..<iters {
      body()
    }
    let us = @mbench.monotonic_clock_end(start) / iters.to_double()
    if us < best {
      best = us
    }
  }
  best
}

///|
fn main {
  let k = 768
  let n = 2048
  // `[out, in]` 布局：`linear_transposed` / `linear_transposed_f32` 都吃这一种。
  let w = pf_fill(n * k, [n, k], 5)
  let w_f32 = @ops.F32Weight::from_tensor(w)
  // 单次 `weight.t()` 的拷贝成本：f64 那条 `matmul(x, w.t())` 路每块都要付一次。
  let t_copy = pf_best_us(20, 5, () => ignore(w.copy()) catch { _ => () })
  let t_make = pf_best_us(20, 5, () => {
    let _z = Array::make(n * k, 0.0)
    ignore(_z)
  })
  let flat = w.data
  let t_from_data = pf_best_us(20, 5, () => {
    ignore(@tensor.Tensor::from_data(flat, [n, k], dtype=@core.F64)) catch {
      _ => ()
    }
  })
  let t_transpose = pf_best_us(20, 5, () => {
    ignore(w.transpose(0, 1)) catch {
      _ => ()
    }
  })
  println(
    "权重 [\{n},\{k}]（\{n * k} 个 double = \{(n * k * 8) / 1048576} MiB）：copy \{t_copy} us / Array::make 填零 \{t_make} us / from_data \{t_from_data} us / transpose \{t_transpose} us",
  )
  println("")
  println(
    "  rows | matmul(x, w.t()) | linear_transposed | f32 | f32 相对 matmul | f32 相对 linear_transposed",
  )
  for rows in [1, 8, 32, 64, 128, 512] {
    let x = pf_fill(rows * k, [rows, k], 3)
    let iters = if rows <= 8 { 40 } else if rows <= 64 { 12 } else { 4 }
    let t_mm = pf_best_us(iters, 5, () => {
      ignore(@ops.matmul(x, w.transpose(0, 1))) catch {
        _ => ()
      }
    })
    let t_lt = pf_best_us(iters, 5, () => {
      ignore(@ops.linear_transposed(x, w, None)) catch {
        _ => ()
      }
    })
    let t_f32 = pf_best_us(iters, 5, () => {
      ignore(@ops.linear_transposed_f32(x, w_f32, None)) catch {
        _ => ()
      }
    })
    println(
      "  \{rows} | \{t_mm} | \{t_lt} | \{t_f32} | \{t_mm / t_f32}x | \{t_lt / t_f32}x",
    )
  }
}

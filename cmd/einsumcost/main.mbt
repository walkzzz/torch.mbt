///|
/// `einsum` 每次调用的固定开销分解：把「一次 decode 稳态的 scores 调用」（97.6 µs）
/// 拆成能被单独测量的几段，先看钱花在哪，再决定动哪一处。
///
/// 全部走公开 API，不碰内部实现——分解出来的数字才是下游能复现的。

///|
fn cost_filled(n : Int32, shape : Array[Int32]) -> @tensor.Tensor {
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = (i * 7 % 13).to_double() * 0.125
  }
  @tensor.Tensor::from_data_unchecked(data, shape)
}

///|
fn cost_best_us(iters : Int32, rounds : Int32, body : () -> Unit) -> Double {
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
  let b = 1
  let n_kv = 4
  let n_rep = 2
  let hd = 96
  let s = 22
  let t = 1
  let q = cost_filled(b * n_kv * n_rep * t * hd, [b, n_kv, n_rep, t, hd])
  let k = cost_filled(b * n_kv * s * hd, [b, n_kv, s, hd])
  // ① 最小形状：一次 `einsum` 的全部固定成本（scan / plan / 分配 1 个元素 / track）。
  let tiny_a = cost_filled(1, [1])
  let tiny_b = cost_filled(1, [1])
  let tiny = cost_best_us(200, 5, () => {
    ignore(@ops.einsum("i,i->", tiny_a, tiny_b)) catch {
      _ => ()
    }
  })
  // ② 真实形状。
  let scores = cost_best_us(20, 5, () => {
    ignore(@ops.einsum("bgrtd,bgsd->bgrts", q, k)) catch {
      _ => ()
    }
  })
  // ③ `contiguous()`：`einsum` 内部对**两个**操作数各调一次，而它无条件 `copy()`。
  let ca = cost_best_us(200, 5, () => ignore(q.contiguous()) catch { _ => () })
  let cb = cost_best_us(200, 5, () => ignore(k.contiguous()) catch { _ => () })
  // ④ 输出分配本身（176 个元素）与 `from_data_unchecked` 的基线。
  let alloc_out = cost_best_us(200, 5, () => {
    let buf = Array::make(b * n_kv * n_rep * t * s, 0.0)
    buf[0] = 1.0
  })
  let alloc_b = cost_best_us(200, 5, () => {
    let data = Array::make(b * n_kv * s * hd, 0.0)
    data[0] = 1.0
  })
  println("分解（单次微秒）：")
  println("  ① 最小形状 einsum            \{tiny}")
  println("  ② scores 形状 einsum         \{scores}")
  println("  ③ q.contiguous()  (768 元素) \{ca}")
  println("  ③ k.contiguous()  (8448 元素)\{cb}")
  println("  ④ 输出缓冲分配    (176 元素) \{alloc_out}")
  println("  ④ 操作数缓冲分配  (8448 元素)\{alloc_b}")
  println("")
  let fixed = tiny
  let arithmetic = scores - tiny
  let copies = ca + cb
  println(
    "  折算：固定 \{fixed} us + 算术 \{arithmetic} us = \{scores} us",
  )
  println(
    "  其中无条件拷贝占 \{copies} us（\{copies / scores * 100.0}%），是 3 次全量 memcpy",
  )
  println(
    "  纯算术 16.9k MAC 的理论时间（按 5.4 GFLOP/s）：0.006 us",
  )
}

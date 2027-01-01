///|
/// `linear_transposed` 的 `rows <= 32` 分支：**逐行**还是**两行**扫权重，同进程交替量。
///
/// 为什么要这个程序：`cmd/f32prefill` 里 `linear_transposed` 一列在 rows = 8 上
/// 先后录到 5027 / 9364 / 12942 / 7440 µs，跨进程的绝对值完全没有可比性
/// （S318 的老教训）。所以两份内核实现放在同一个进程、同一份权重上交替跑，
/// 每档各 5 轮取最小——能证伪，不能证成，但至少方向可信。
///
/// 两份实现是从 `ops/matmul.mbt` 抄下来的（`linear_row_into` /
/// `linear_row_pair_into`），因为它们是包内私有。抄写本身是风险：两份实现一旦
/// 与产品代码漂移，这里量到的就不算数，所以只用于「要不要保留两行版」这一个判断。

///|
fn ltb_row_into(
  wd : Array[Double],
  w_off : Int32,
  k : Int32,
  n : Int32,
  xd : Array[Double],
  x_off : Int32,
  out : Array[Double],
  o_off : Int32,
) -> Unit {
  let mut j = 0
  while j + 8 <= n {
    let w0 = w_off + j * k
    let w1 = w0 + k
    let w2 = w1 + k
    let w3 = w2 + k
    let w4 = w3 + k
    let w5 = w4 + k
    let w6 = w5 + k
    let w7 = w6 + k
    let mut a0 = 0.0
    let mut a1 = 0.0
    let mut a2 = 0.0
    let mut a3 = 0.0
    let mut a4 = 0.0
    let mut a5 = 0.0
    let mut a6 = 0.0
    let mut a7 = 0.0
    let mut p = 0
    while p < k {
      let xp = xd.unsafe_get(x_off + p)
      a0 = a0 + xp * wd.unsafe_get(w0 + p)
      a1 = a1 + xp * wd.unsafe_get(w1 + p)
      a2 = a2 + xp * wd.unsafe_get(w2 + p)
      a3 = a3 + xp * wd.unsafe_get(w3 + p)
      a4 = a4 + xp * wd.unsafe_get(w4 + p)
      a5 = a5 + xp * wd.unsafe_get(w5 + p)
      a6 = a6 + xp * wd.unsafe_get(w6 + p)
      a7 = a7 + xp * wd.unsafe_get(w7 + p)
      p = p + 1
    }
    out.unsafe_set(o_off + j, a0)
    out.unsafe_set(o_off + j + 1, a1)
    out.unsafe_set(o_off + j + 2, a2)
    out.unsafe_set(o_off + j + 3, a3)
    out.unsafe_set(o_off + j + 4, a4)
    out.unsafe_set(o_off + j + 5, a5)
    out.unsafe_set(o_off + j + 6, a6)
    out.unsafe_set(o_off + j + 7, a7)
    j = j + 8
  }
  while j < n {
    let base = w_off + j * k
    let mut acc = 0.0
    let mut p = 0
    while p < k {
      acc = acc + xd.unsafe_get(x_off + p) * wd.unsafe_get(base + p)
      p = p + 1
    }
    out.unsafe_set(o_off + j, acc)
    j = j + 1
  }
}

///|
fn ltb_pair_into(
  wd : Array[Double],
  w_off : Int32,
  k : Int32,
  n : Int32,
  xd : Array[Double],
  x_off : Int32,
  out : Array[Double],
  o_off : Int32,
) -> Unit {
  let x1 = x_off + k
  let o1 = o_off + n
  let mut j = 0
  while j + 8 <= n {
    let w0 = w_off + j * k
    let w1 = w0 + k
    let w2 = w1 + k
    let w3 = w2 + k
    let w4 = w3 + k
    let w5 = w4 + k
    let w6 = w5 + k
    let w7 = w6 + k
    let mut b0 = 0.0
    let mut b1 = 0.0
    let mut b2 = 0.0
    let mut b3 = 0.0
    let mut b4 = 0.0
    let mut b5 = 0.0
    let mut b6 = 0.0
    let mut b7 = 0.0
    let mut c0 = 0.0
    let mut c1 = 0.0
    let mut c2 = 0.0
    let mut c3 = 0.0
    let mut c4 = 0.0
    let mut c5 = 0.0
    let mut c6 = 0.0
    let mut c7 = 0.0
    let mut p = 0
    while p < k {
      let va = xd.unsafe_get(x_off + p)
      let vb = xd.unsafe_get(x1 + p)
      b0 = b0 + va * wd.unsafe_get(w0 + p)
      b1 = b1 + va * wd.unsafe_get(w1 + p)
      b2 = b2 + va * wd.unsafe_get(w2 + p)
      b3 = b3 + va * wd.unsafe_get(w3 + p)
      b4 = b4 + va * wd.unsafe_get(w4 + p)
      b5 = b5 + va * wd.unsafe_get(w5 + p)
      b6 = b6 + va * wd.unsafe_get(w6 + p)
      b7 = b7 + va * wd.unsafe_get(w7 + p)
      c0 = c0 + vb * wd.unsafe_get(w0 + p)
      c1 = c1 + vb * wd.unsafe_get(w1 + p)
      c2 = c2 + vb * wd.unsafe_get(w2 + p)
      c3 = c3 + vb * wd.unsafe_get(w3 + p)
      c4 = c4 + vb * wd.unsafe_get(w4 + p)
      c5 = c5 + vb * wd.unsafe_get(w5 + p)
      c6 = c6 + vb * wd.unsafe_get(w6 + p)
      c7 = c7 + vb * wd.unsafe_get(w7 + p)
      p = p + 1
    }
    out.unsafe_set(o_off + j, b0)
    out.unsafe_set(o_off + j + 1, b1)
    out.unsafe_set(o_off + j + 2, b2)
    out.unsafe_set(o_off + j + 3, b3)
    out.unsafe_set(o_off + j + 4, b4)
    out.unsafe_set(o_off + j + 5, b5)
    out.unsafe_set(o_off + j + 6, b6)
    out.unsafe_set(o_off + j + 7, b7)
    out.unsafe_set(o1 + j, c0)
    out.unsafe_set(o1 + j + 1, c1)
    out.unsafe_set(o1 + j + 2, c2)
    out.unsafe_set(o1 + j + 3, c3)
    out.unsafe_set(o1 + j + 4, c4)
    out.unsafe_set(o1 + j + 5, c5)
    out.unsafe_set(o1 + j + 6, c6)
    out.unsafe_set(o1 + j + 7, c7)
    j = j + 8
  }
  while j < n {
    let base = w_off + j * k
    let mut s0 = 0.0
    let mut s1 = 0.0
    let mut p = 0
    while p < k {
      let wv = wd.unsafe_get(base + p)
      s0 = s0 + xd.unsafe_get(x_off + p) * wv
      s1 = s1 + xd.unsafe_get(x1 + p) * wv
      p = p + 1
    }
    out.unsafe_set(o_off + j, s0)
    out.unsafe_set(o1 + j, s1)
    j = j + 1
  }
}

///|
fn ltb_single_pass(
  wd : Array[Double],
  k : Int32,
  n : Int32,
  xd : Array[Double],
  rows : Int32,
  out : Array[Double],
) -> Unit {
  let mut r = 0
  while r < rows {
    ltb_row_into(wd, 0, k, n, xd, r * k, out, r * n)
    r = r + 1
  }
}

///|
fn ltb_pair_pass(
  wd : Array[Double],
  k : Int32,
  n : Int32,
  xd : Array[Double],
  rows : Int32,
  out : Array[Double],
) -> Unit {
  let mut r = 0
  while r + 2 <= rows {
    ltb_pair_into(wd, 0, k, n, xd, r * k, out, r * n)
    r = r + 2
  }
  if r < rows {
    ltb_row_into(wd, 0, k, n, xd, r * k, out, r * n)
  }
}

///|
/// 四行输入 × 四行输出一块：16 个累加器，每步读 4 个权重（32 字节）和 4 个输入，
/// 做 16 次乘加。权重被四行输入复用，理论上把「输入行数倍扫权重」的流量压成四分之一。
/// 累加仍是每个输出各自的 `p` 升序链、每步 `x * w` 左加，所以与逐行版逐位相同。
fn ltb_quad_into(
  wd : Array[Double],
  w_off : Int32,
  k : Int32,
  n : Int32,
  xd : Array[Double],
  x_off : Int32,
  out : Array[Double],
  o_off : Int32,
) -> Unit {
  let mut j = 0
  while j + 4 <= n {
    let w0 = w_off + j * k
    let w1 = w0 + k
    let w2 = w1 + k
    let w3 = w2 + k
    let mut a00 = 0.0
    let mut a01 = 0.0
    let mut a02 = 0.0
    let mut a03 = 0.0
    let mut a10 = 0.0
    let mut a11 = 0.0
    let mut a12 = 0.0
    let mut a13 = 0.0
    let mut a20 = 0.0
    let mut a21 = 0.0
    let mut a22 = 0.0
    let mut a23 = 0.0
    let mut a30 = 0.0
    let mut a31 = 0.0
    let mut a32 = 0.0
    let mut a33 = 0.0
    let mut p = 0
    while p < k {
      let v0 = xd.unsafe_get(x_off + p)
      let v1 = xd.unsafe_get(x_off + k + p)
      let v2 = xd.unsafe_get(x_off + 2 * k + p)
      let v3 = xd.unsafe_get(x_off + 3 * k + p)
      let c0 = wd.unsafe_get(w0 + p)
      let c1 = wd.unsafe_get(w1 + p)
      let c2 = wd.unsafe_get(w2 + p)
      let c3 = wd.unsafe_get(w3 + p)
      a00 = a00 + v0 * c0
      a01 = a01 + v0 * c1
      a02 = a02 + v0 * c2
      a03 = a03 + v0 * c3
      a10 = a10 + v1 * c0
      a11 = a11 + v1 * c1
      a12 = a12 + v1 * c2
      a13 = a13 + v1 * c3
      a20 = a20 + v2 * c0
      a21 = a21 + v2 * c1
      a22 = a22 + v2 * c2
      a23 = a23 + v2 * c3
      a30 = a30 + v3 * c0
      a31 = a31 + v3 * c1
      a32 = a32 + v3 * c2
      a33 = a33 + v3 * c3
      p = p + 1
    }
    out.unsafe_set(o_off + j, a00)
    out.unsafe_set(o_off + j + 1, a01)
    out.unsafe_set(o_off + j + 2, a02)
    out.unsafe_set(o_off + j + 3, a03)
    out.unsafe_set(o_off + n + j, a10)
    out.unsafe_set(o_off + n + j + 1, a11)
    out.unsafe_set(o_off + n + j + 2, a12)
    out.unsafe_set(o_off + n + j + 3, a13)
    out.unsafe_set(o_off + 2 * n + j, a20)
    out.unsafe_set(o_off + 2 * n + j + 1, a21)
    out.unsafe_set(o_off + 2 * n + j + 2, a22)
    out.unsafe_set(o_off + 2 * n + j + 3, a23)
    out.unsafe_set(o_off + 3 * n + j, a30)
    out.unsafe_set(o_off + 3 * n + j + 1, a31)
    out.unsafe_set(o_off + 3 * n + j + 2, a32)
    out.unsafe_set(o_off + 3 * n + j + 3, a33)
    j = j + 4
  }
  // 尾部（`n` 不是 4 的倍数时）留给逐行版的尾部：这里只处理整块，剩下的列由调用者补。
  while j < n {
    let mut r = 0
    while r < 4 {
      let base = w_off + j * k
      let mut acc = 0.0
      let mut p = 0
      while p < k {
        acc = acc + xd.unsafe_get(x_off + r * k + p) * wd.unsafe_get(base + p)
        p = p + 1
      }
      out.unsafe_set(o_off + r * n + j, acc)
      r = r + 1
    }
    j = j + 1
  }
}

///|
fn ltb_quad_pass(
  wd : Array[Double],
  k : Int32,
  n : Int32,
  xd : Array[Double],
  rows : Int32,
  out : Array[Double],
) -> Unit {
  let mut r = 0
  while r + 4 <= rows {
    ltb_quad_into(wd, 0, k, n, xd, r * k, out, r * n)
    r = r + 4
  }
  while r < rows {
    ltb_row_into(wd, 0, k, n, xd, r * k, out, r * n)
    r = r + 1
  }
}

///|
fn ltb_best_us(iters : Int32, rounds : Int32, body : () -> Unit) -> Double {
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
  let wd = Array::makei(n * k, i => ((i * 5 % 19).to_double() - 9.0) * 0.01)
  println(
    "  rows | 逐行 us | 两行 us | 四行 us | 两行 / 逐行 | 四行 / 逐行 | 四行 GB/s",
  )
  for rows in [1, 2, 4, 8, 16, 32] {
    let xd = Array::makei(rows * k, i => ((i * 3 % 13).to_double() - 6.0) * 0.01)
    let out = Array::make(rows * n, 0.0)
    let iters = if rows <= 4 { 20 } else if rows <= 16 { 8 } else { 4 }
    let t_s = ltb_best_us(iters, 5, () => {
      ltb_single_pass(wd, k, n, xd, rows, out)
    })
    let t_p = ltb_best_us(iters, 5, () => ltb_pair_pass(wd, k, n, xd, rows, out))
    let t_q = ltb_best_us(iters, 5, () => ltb_quad_pass(wd, k, n, xd, rows, out))
    // 流量按「输入行数 × 权重字节」算，`Double` 是 8 字节。
    let bytes = rows.to_double() * n.to_double() * k.to_double() * 8.0
    println(
      "  \{rows} | \{t_s} | \{t_p} | \{t_q} | \{t_p / t_s}x | \{t_q / t_s}x | \{bytes / t_q / 1000.0}",
    )
  }
}

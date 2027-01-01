///|
/// `matvec` 在宽 `n` 上的读带宽：同一份权重块，按 4 / 8 / 16 行一组遍历，
/// 看哪种分块最接近这台机器的流带宽。
///
/// 背景：`cmd/decodestep` 量出 decode 一层里 MLP 三块占 84%，`gate [1,768]×[768,2048]`
/// 只跑到 8.4 GB/s，而 `matvec_into` 的注释记的是 24.1 GB/s——那个数字是在
/// `n = 768`（权重 4.7 MB，能驻 L3）上测的。本程序把 `n` 与分块行数分开扫。
///
/// 三种分块都保持「`p` 升序、左结合」，所以选择哪一个都不改数值（逐位相同）：
/// `out[j] + v0*b0 + v1*b1 + ...` 的求值顺序与逐行 `out[j] += v*b` 完全一致。

///|
fn mvb_filled(n : Int32, seed : Int32) -> Array[Double] {
  Array::makei(n, i => ((i * seed % 17).to_double() - 8.0) * 0.01)
}

///|
fn mvb_best_us(iters : Int32, rounds : Int32, body : () -> Unit) -> Double {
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
fn mvb_clear(out : Array[Double], n : Int32) -> Unit {
  for j in 0..<n {
    out[j] = 0.0
  }
}

///|
fn mvb_rows4(
  bd : Array[Double],
  kk : Int32,
  n : Int32,
  x : Array[Double],
  out : Array[Double],
) -> Unit {
  mvb_clear(out, n)
  let mut p = 0
  while p + 4 <= kk {
    let v0 = x[p]
    let v1 = x[p + 1]
    let v2 = x[p + 2]
    let v3 = x[p + 3]
    let b0 = p * n
    let b1 = b0 + n
    let b2 = b1 + n
    let b3 = b2 + n
    let mut j = 0
    while j < n {
      out.unsafe_set(
        j,
        out.unsafe_get(j) +
        v0 * bd.unsafe_get(b0 + j) +
        v1 * bd.unsafe_get(b1 + j) +
        v2 * bd.unsafe_get(b2 + j) +
        v3 * bd.unsafe_get(b3 + j),
      )
      j = j + 1
    }
    p = p + 4
  }
  while p < kk {
    let v = x[p]
    let base = p * n
    let mut j = 0
    while j < n {
      out.unsafe_set(j, out.unsafe_get(j) + v * bd.unsafe_get(base + j))
      j = j + 1
    }
    p = p + 1
  }
}

///|
fn mvb_rows8(
  bd : Array[Double],
  kk : Int32,
  n : Int32,
  x : Array[Double],
  out : Array[Double],
) -> Unit {
  mvb_clear(out, n)
  let mut p = 0
  while p + 8 <= kk {
    let v0 = x[p]
    let v1 = x[p + 1]
    let v2 = x[p + 2]
    let v3 = x[p + 3]
    let v4 = x[p + 4]
    let v5 = x[p + 5]
    let v6 = x[p + 6]
    let v7 = x[p + 7]
    let b0 = p * n
    let b1 = b0 + n
    let b2 = b1 + n
    let b3 = b2 + n
    let b4 = b3 + n
    let b5 = b4 + n
    let b6 = b5 + n
    let b7 = b6 + n
    let mut j = 0
    while j < n {
      out.unsafe_set(
        j,
        out.unsafe_get(j) +
        v0 * bd.unsafe_get(b0 + j) +
        v1 * bd.unsafe_get(b1 + j) +
        v2 * bd.unsafe_get(b2 + j) +
        v3 * bd.unsafe_get(b3 + j) +
        v4 * bd.unsafe_get(b4 + j) +
        v5 * bd.unsafe_get(b5 + j) +
        v6 * bd.unsafe_get(b6 + j) +
        v7 * bd.unsafe_get(b7 + j),
      )
      j = j + 1
    }
    p = p + 8
  }
  while p < kk {
    let v = x[p]
    let base = p * n
    let mut j = 0
    while j < n {
      out.unsafe_set(j, out.unsafe_get(j) + v * bd.unsafe_get(base + j))
      j = j + 1
    }
    p = p + 1
  }
}

///|
fn mvb_rows16(
  bd : Array[Double],
  kk : Int32,
  n : Int32,
  x : Array[Double],
  out : Array[Double],
) -> Unit {
  mvb_clear(out, n)
  let mut p = 0
  while p + 16 <= kk {
    let v0 = x[p]
    let v1 = x[p + 1]
    let v2 = x[p + 2]
    let v3 = x[p + 3]
    let v4 = x[p + 4]
    let v5 = x[p + 5]
    let v6 = x[p + 6]
    let v7 = x[p + 7]
    let v8 = x[p + 8]
    let v9 = x[p + 9]
    let v10 = x[p + 10]
    let v11 = x[p + 11]
    let v12 = x[p + 12]
    let v13 = x[p + 13]
    let v14 = x[p + 14]
    let v15 = x[p + 15]
    let b_base = p * n
    let mut j = 0
    while j < n {
      let mut acc = out.unsafe_get(j)
      acc = acc + v0 * bd.unsafe_get(b_base + j)
      acc = acc + v1 * bd.unsafe_get(b_base + n + j)
      acc = acc + v2 * bd.unsafe_get(b_base + 2 * n + j)
      acc = acc + v3 * bd.unsafe_get(b_base + 3 * n + j)
      acc = acc + v4 * bd.unsafe_get(b_base + 4 * n + j)
      acc = acc + v5 * bd.unsafe_get(b_base + 5 * n + j)
      acc = acc + v6 * bd.unsafe_get(b_base + 6 * n + j)
      acc = acc + v7 * bd.unsafe_get(b_base + 7 * n + j)
      acc = acc + v8 * bd.unsafe_get(b_base + 8 * n + j)
      acc = acc + v9 * bd.unsafe_get(b_base + 9 * n + j)
      acc = acc + v10 * bd.unsafe_get(b_base + 10 * n + j)
      acc = acc + v11 * bd.unsafe_get(b_base + 11 * n + j)
      acc = acc + v12 * bd.unsafe_get(b_base + 12 * n + j)
      acc = acc + v13 * bd.unsafe_get(b_base + 13 * n + j)
      acc = acc + v14 * bd.unsafe_get(b_base + 14 * n + j)
      acc = acc + v15 * bd.unsafe_get(b_base + 15 * n + j)
      out.unsafe_set(j, acc)
      j = j + 1
    }
    p = p + 16
  }
  while p < kk {
    let v = x[p]
    let base = p * n
    let mut j = 0
    while j < n {
      out.unsafe_set(j, out.unsafe_get(j) + v * bd.unsafe_get(base + j))
      j = j + 1
    }
    p = p + 1
  }
}

///|
fn main {
  let kk = 768
  for n in [768, 1024, 2048] {
    let bytes = (kk * n).to_double() * 8.0
    let x = mvb_filled(kk, 7)
    let bd = mvb_filled(kk * n, 3)
    let out = Array::make(n, 0.0)
    let t4 = mvb_best_us(20, 5, () => mvb_rows4(bd, kk, n, x, out))
    let t8 = mvb_best_us(20, 5, () => mvb_rows8(bd, kk, n, x, out))
    let t16 = mvb_best_us(20, 5, () => mvb_rows16(bd, kk, n, x, out))
    println("k = \{kk}, n = \{n}（权重 \{bytes / 1048576.0} MB）")
    println(
      "  4 行一组 \{t4} us → \{bytes / t4 / 1000.0} GB/s；8 行 \{t8} us → \{bytes / t8 / 1000.0} GB/s；16 行 \{t16} us → \{bytes / t16 / 1000.0} GB/s",
    )
    let best = if t4 < t8 && t4 < t16 { 4 } else if t8 < t16 { 8 } else { 16 }
    println("  最优分块：\{best} 行")
  }
  // 纯读带宽基线：同样的字节数只做顺序读 + 一次累加，不给 8 条并发流。
  let n2 = 2048
  let bd2 = mvb_filled(kk * n2, 3)
  let stream = mvb_best_us(20, 5, () => {
    let mut acc = 0.0
    for i in 0..<(kk * n2) {
      acc = acc + bd2.unsafe_get(i)
    }
    bd2.unsafe_set(0, acc * 0.0)
  })
  let bytes2 = (kk * n2).to_double() * 8.0
  println("")
  println(
    "单流顺序读基线（\{bytes2 / 1048576.0} MB）：\{stream} us → \{bytes2 / stream / 1000.0} GB/s",
  )
}

///|
/// 快路径 vs 参考实现的单次代价：形状取 minimind-3 解码稳态（B=1、n_kv=4、n_rep=2、
/// hd=96、S=22、t=1），也就是 moonmind `cmd/prof` 里 `scores` 与 `attn@v` 两个桶的形状。

///|
fn filled(n : Int32, shape : Array[Int32]) -> @tensor.Tensor {
  let data = Array::make(n, 0.0)
  for i in 0..<n {
    data[i] = (i * 7 % 13).to_double() * 0.125
  }
  @tensor.Tensor::from_data_unchecked(data, shape)
}

///|
fn best_us(iters : Int32, rounds : Int32, body : () -> Unit) -> Double {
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
  let q = filled(b * n_kv * n_rep * t * hd, [b, n_kv, n_rep, t, hd])
  let k = filled(b * n_kv * s * hd, [b, n_kv, s, hd])
  let v = filled(b * n_kv * s * hd, [b, n_kv, s, hd])
  let p = filled(b * n_kv * n_rep * t * s, [b, n_kv, n_rep, t, s])
  let fast_scores = best_us(20, 5, () => {
    ignore(@ops.einsum("bgrtd,bgsd->bgrts", q, k)) catch {
      _ => ()
    }
  })
  let ref_scores = best_us(20, 5, () => {
    ignore(@ops.einsum_impl("bgrtd,bgsd->bgrts", q, k, reference=true)) catch {
      _ => ()
    }
  })
  let fast_attn = best_us(20, 5, () => {
    ignore(@ops.einsum("bgrts,bgsd->bgrtd", p, v)) catch {
      _ => ()
    }
  })
  let ref_attn = best_us(20, 5, () => {
    ignore(@ops.einsum_impl("bgrts,bgsd->bgrtd", p, v, reference=true)) catch {
      _ => ()
    }
  })
  println("形状 [1,4,2,1,96]×[1,4,22,96]（scores），单次微秒：")
  println(
    "  参考实现 \{ref_scores} us / 快路径 \{fast_scores} us → \{ref_scores / fast_scores}x",
  )
  println("形状 [1,4,2,1,22]×[1,4,22,96]（attn@v），单次微秒：")
  println(
    "  参考实现 \{ref_attn} us / 快路径 \{fast_attn} us → \{ref_attn / fast_attn}x",
  )
  println("")
  let layers = 8.0
  let old = (ref_scores + ref_attn) * layers / 1000.0
  let neo = (fast_scores + fast_attn) * layers / 1000.0
  println(
    "按 8 层、每层各一次折算：scores+attn@v 桶 \{old} → \{neo} ms/token",
  )
}

///|
/// 一层 decode 的时间都花在哪：按 minimind-3 的形状把一层拆成 8 段分别计时，
/// 目的是找出**下一个**真正的瓶颈，而不是继续抠已经降到微秒级的那两桶。
///
/// 形状取 hidden = 768、heads = 4 × n_rep = 2、head_dim = 96、KV 长度 22、
/// FFN 宽度 2048（minimind-3 的量级）。全部 `requires_grad = false`，
/// 也就是推理路径——0.1.474 的收益正是在这条路上拿到的。

///|
fn step_filled(n : Int32, shape : Array[Int32], seed : Int32) -> @tensor.Tensor {
  let data = Array::makei(n, i => ((i * seed % 17).to_double() - 8.0) * 0.01)
  @tensor.Tensor::from_data_unchecked(data, shape)
}

///|
fn step_best_us(iters : Int32, rounds : Int32, body : () -> Unit) -> Double {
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
  let hidden = 768
  let heads = 8
  let kv_heads = 4
  let hd = 96
  let s = 22
  let ff = 2048
  // 一层里会用到的张量与权重（形状对，值无所谓）。
  let x = step_filled(hidden, [1, hidden], 7)
  let wq = step_filled(hidden * hidden, [hidden, hidden], 3)
  let wk = step_filled(hidden * kv_heads * hd, [hidden, kv_heads * hd], 5)
  let wv = step_filled(hidden * kv_heads * hd, [hidden, kv_heads * hd], 11)
  let wo = step_filled(hidden * hidden, [hidden, hidden], 13)
  let w_gate = step_filled(hidden * ff, [hidden, ff], 17)
  let w_up = step_filled(hidden * ff, [hidden, ff], 19)
  let w_down = step_filled(ff * hidden, [ff, hidden], 23)
  let q = step_filled(heads * hd, [heads, 1, hd], 29)
  let k = step_filled(kv_heads * s * hd, [kv_heads, s, hd], 31)
  let v = step_filled(kv_heads * s * hd, [kv_heads, s, hd], 37)
  let gamma = step_filled(hidden, [hidden], 41)
  // ① rms_norm（1 × 768）
  let t_norm = step_best_us(50, 5, () => {
    ignore(@ops.rms_norm(x, gamma)) catch {
      _ => ()
    }
  })
  // ② q 投影：[1,768] × [768,768]
  let t_q = step_best_us(50, 5, () => {
    ignore(@ops.matmul(x, wq)) catch {
      _ => ()
    }
  })
  // ③ k / v 投影：[1,768] × [768,384]
  let t_kv = step_best_us(50, 5, () => {
    ignore(@ops.matmul(x, wk)) catch {
      _ => ()
    }
    ignore(@ops.matmul(x, wv)) catch {
      _ => ()
    }
  })
  // ④ decode 注意力：[8,1,96] × [4,22,96]
  let t_attn = step_best_us(50, 5, () => {
    ignore(@ops.scaled_dot_product_attention_4d(q, k, v, causal=true)) catch {
      _ => ()
    }
  })
  // ⑤ o 投影
  let t_o = step_best_us(50, 5, () => {
    ignore(@ops.matmul(x, wo)) catch {
      _ => ()
    }
  })
  // ⑥ MLP：gate / up [1,768]×[768,2048]，down [1,2048]×[2048,768]
  let mid = step_filled(ff, [1, ff], 43)
  let t_gate = step_best_us(50, 5, () => {
    ignore(@ops.matmul(x, w_gate)) catch {
      _ => ()
    }
  })
  let t_up = step_best_us(50, 5, () => {
    ignore(@ops.matmul(x, w_up)) catch {
      _ => ()
    }
  })
  let t_down = step_best_us(50, 5, () => {
    ignore(@ops.matmul(mid, w_down)) catch {
      _ => ()
    }
  })
  let t_silu = step_best_us(50, 5, () => {
    ignore(@ops.silu(mid)) catch {
      _ => ()
    }
  })
  // ⑦ 同一块 MLP 权重换成 f32 存贮（0.1.469 / 0.1.472 的通路）：读的字节数减半。
  // 这是 decode 唯一能动到「读权重」这条硬约束的开关，所以单独量一次。
  // `linear_transposed_f32` 吃的是 `[out, in]` 布局（`F32Linear` 也按这个建），
  // 所以拿 `w_down`（`[2048, 768]`，与 gate 同参数量）而不是 `w_gate`（`[768, 2048]`）。
  let w_down_f32 = @ops.F32Weight::from_tensor(w_down)
  let t_down_f32 = step_best_us(50, 5, () => {
    ignore(@ops.linear_transposed_f32(x, w_down_f32, None)) catch {
      _ => ()
    }
  })
  // ⑧ 同样是 f64 权重、同参数量、同输入输出形状，只换**布局与入口**：
  // `matmul(x, w_gate[768, 2048])` 吃 `[in, out]`，每个输出元素要被读改写 `k / 8` 次；
  // `linear_transposed(x, w_down[2048, 768])` 吃 `[out, in]`，八行一组、累加在寄存器、
  // 每个输出只写一次。两者逐位相同（`linear_row_into` 的注释钉了这条），
  // 所以这一路和上面那路 f32 的差别只剩「布局 + 免读改写」，再往下才是字节数减半。
  // 注意别拿 `linear(x, w)` 做这个对照：它内部就是 `matmul(x, w)`，同一条路。
  let t_down_linear = step_best_us(50, 5, () => {
    ignore(@ops.linear_transposed(x, w_down, None)) catch {
      _ => ()
    }
  })
  println(
    "一层 decode 的分段耗时（单次微秒，hidden=768 / hd=96 / S=22 / ff=2048）：",
  )
  println("  rms_norm              \{t_norm}")
  println("  q 投影 [1,768]x[768,768]   \{t_q}")
  println("  k+v 投影                  \{t_kv}")
  println("  decode 注意力 (8 头 / 4 KV)\{t_attn}")
  println("  o 投影 [1,768]x[768,768]   \{t_o}")
  println("  mlp gate [1,768]x[768,2048]\{t_gate}")
  println("     同形状 [out,in] 布局   \{t_down_linear}")
  println("     同上但权重存 f32       \{t_down_f32}")
  println("  mlp up                    \{t_up}")
  println("  mlp down [1,2048]x[2048,768]\{t_down}")
  println("  silu                      \{t_silu}")
  let total = t_norm +
    t_q +
    t_kv +
    t_attn +
    t_o +
    t_gate +
    t_up +
    t_down +
    t_silu
  println("")
  println(
    "  一层合计 \{total} us → 8 层 \{total * 8.0 / 1000.0} ms/token",
  )
  println(
    "  其中 o 投影 + q 投影 两块 [1,768]x[768,768] 占 \{((t_q + t_o) / total * 100.0)}%",
  )
  println(
    "  mlp 三块占 \{((t_gate + t_up + t_down) / total * 100.0)}%，注意力占 \{(t_attn / total * 100.0)}%",
  )
  println(
    "  gate 块（同参数量、同输入输出）三路：matmul [in,out] \{t_gate} us / linear_transposed [out,in] \{t_down_linear} us / f32 \{t_down_f32} us",
  )
  println(
    "  换布局+免读改写 \{t_gate / t_down_linear}x，再减半字节 \{t_down_linear / t_down_f32}x",
  )
}

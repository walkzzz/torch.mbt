///|
/// N-G14 / issue #8 的定量证据：同一份「增量解码 KV 追加」负载，
/// 现状（每步 `concat` 整块历史）vs 新入口（预分配 + `slice_assign` 只写新行）。
///
/// 两组形状都按 minimind-3 的真实解码稳态取：B=1、n_kv=4、hd=96、8 层、k/v 各一份
/// → 16 次追加/步，S=22（moonmind `cmd/prof` 12 步里的中位长度）。
/// 另测一组小形状（hd=64、S=12），防「只在一个尺寸上成立」。
/// 素材全部在计时区外造好；数值内容不影响拷贝代价，所以用常量填。
/// 报告取 best of rounds，与本仓其它 bench 同口径。

///|
fn time_it(body : () -> Unit) -> Double {
  let start = @mbench.monotonic_clock_start()
  body()
  @mbench.monotonic_clock_end(start)
}

///|
fn filled(n : Int32, v : Double, shape : Array[Int32]) -> @tensor.Tensor {
  @tensor.Tensor::from_data_unchecked(Array::make(n, v), shape)
}

///|
/// 一组「层 × k/v」槽位的稳态追加：`concat` 与 `slice_assign` 各跑一次，
/// 返回 `(concat_ms_per_step, slice_ms_per_step)`。
fn measure(
  slots : Int32,
  heads : Int32,
  hd : Int32,
  seq : Int32,
  steps : Int32,
  rounds : Int32,
) -> (Double, Double) {
  let mut concat_best = 1.0e18
  let mut slice_best = 1.0e18
  let row = heads * hd
  for _ in 0..<rounds {
    // 计时区外的素材：每步每槽一份 [1, heads, 1, hd]
    let freshes : Array[@tensor.Tensor] = []
    for i in 0..<(slots * steps) {
      freshes.push(filled(row, (i % 7).to_double(), [1, heads, 1, hd]))
    }
    // 现状：历史已经攒到 seq，每步把 [1, heads, seq, hd] 整块 concat 一遍
    let caches : Array[@tensor.Tensor] = []
    for i in 0..<slots {
      caches.push(filled(row * seq, (i % 5).to_double(), [1, heads, seq, hd]))
    }
    let concat_us = time_it(() => {
      for step in 0..<steps {
        for i in 0..<slots {
          caches[i] = @ops.concat(caches[i], freshes[step * slots + i], dim=2) catch {
            _ => caches[i]
          }
        }
      }
    })
    // 新入口：预分配 [1, heads, seq + steps, hd]，游标只往前走，每步只写新行
    let bufs : Array[@tensor.Tensor] = []
    for _ in 0..<slots {
      bufs.push(filled(row * (seq + steps), 0.0, [1, heads, seq + steps, hd]))
    }
    let slice_us = time_it(() => {
      for step in 0..<steps {
        for i in 0..<slots {
          ignore(bufs[i].slice_assign(freshes[step * slots + i], 2, seq + step)) catch {
            _ => ()
          }
        }
      }
    })
    if concat_us < concat_best {
      concat_best = concat_us
    }
    if slice_us < slice_best {
      slice_best = slice_us
    }
  }
  (
    concat_best / 1000.0 / steps.to_double(),
    slice_best / 1000.0 / steps.to_double(),
  )
}

///|
fn main {
  let (c1, s1) = measure(16, 4, 96, 22, 8, 5)
  println("minimind-3 稳态（B=1, n_kv=4, hd=96, S=22, 16 次/步）")
  println("  concat       : \{c1} ms/step")
  println("  slice_assign : \{s1} ms/step")
  println("  speedup      : \{c1 / s1}x")
  println("")
  let (c2, s2) = measure(16, 4, 64, 12, 8, 5)
  println("小形状（B=1, n_kv=4, hd=64, S=12, 16 次/步）")
  println("  concat       : \{c2} ms/step")
  println("  slice_assign : \{s2} ms/step")
  println("  speedup      : \{c2 / s2}x")
  println("")
  println(
    "每次 concat 拷贝 = 1×4×(S+1)×hd×8B；每次 slice_assign 只写 1×4×1×hd×8B = \{4 * 96 * 8} B",
  )
}

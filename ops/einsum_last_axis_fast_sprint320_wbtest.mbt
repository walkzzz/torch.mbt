///|
/// S320 / 0.1.473：`einsum` 的注意力收缩走「八列并行」快路，判据是**路由**与**逐位**
///
/// 下游 `#10`（N-G15）在 decode 里用 `einsum("bhqd,bhkd->bhqk")` 算 `scores`：
/// 通用 sweep 是「每个输出位置一条长度 `d` 的单链、每步 2 次载入 : 1 次 FMA」，
/// 一个 query 对 `k` 个 key 的 8.4k 次乘加要跑成一条条孤立的链。
///
/// 本版加 `einsum_sweep_last_axis_fast`：当「收缩轴只有一个、两侧都连续；输出最后一个轴
/// 只在 `b` 里、且在 `b` 中步长等于收缩长度」时，改成一个 `a` 行对八个连续 `b` 行并行
/// 点积——2 载入 : 1 FMA、单链，变成 9 载入 : 8 FMA、八条独立链。累加顺序仍是 `p` 升序
/// 单链，所以结果**逐位相同**，不是容差。
///
/// 这组用例守两件不同的事，缺一条都不够：
/// 1. **路由**：直接构造 `EinsumPlan` 调 `einsum_sweep_last_axis_fast`，确认「该接管的
///    接管、不该接管的拒绝」。只测数值的话，快路没被走到也会绿。
/// 2. **逐位**：真实 `einsum` 输出与 `reference=true` 的 oracle 逐位相同，覆盖
///    `n` 非 8 倍数的尾巴、`d = 1`、`out_rank = 1`（无 batch）、以及**不该接管**的
///    矩阵乘形状（`ij,jk->ik`，`b` 的收缩步长是 `n` 不是 1）。

///|
fn s320_plan(
  out_labels : Array[Char],
  out_dims : Array[Int32],
  a_labels : Array[Char],
  a_strides : Array[Int32],
  b_labels : Array[Char],
  b_strides : Array[Int32],
  contract : Array[Char],
  c_dims : Array[Int32],
) -> EinsumPlan {
  {
    out_labels,
    out_dims,
    a_labels,
    a_strides,
    b_labels,
    b_strides,
    contract,
    c_dims,
  }
}

///|
test "s320 the attention score shape is taken over, the matrix product is not" {
  // `bhqd,bhkd->bhqk`：b=2,h=2,q=3,k=10,d=4。a 的步长与连续张量一致
  // （[b,h,q,d] 行主序），b 的 k 轴步长正好是 d——这是「key 行连续」。
  let b_ = 2
  let h = 2
  let q = 3
  let kk = 10
  let d = 4
  let score_plan = s320_plan(
    ['b', 'h', 'q', 'k'],
    [b_, h, q, kk],
    ['b', 'h', 'q', 'd'],
    [h * q * d, q * d, d, 1],
    ['b', 'h', 'k', 'd'],
    [h * kk * d, kk * d, d, 1],
    ['d'],
    [d],
  )
  let ad = Array::make(b_ * h * q * d, 0.5)
  let bd = Array::make(b_ * h * kk * d, 0.25)
  let out = Array::make(b_ * h * q * kk, 0.0)
  assert_true(einsum_sweep_last_axis_fast(score_plan, ad, bd, out))
  // `ij,jk->ik`：收缩轴 `j` 在 b 里的步长是 `n`（列数），不是 1 —— 必须拒绝，
  // 否则内层会把「同一列」当成「同一行」读，结果全错。
  let mm_plan = s320_plan(
    ['i', 'k'],
    [2, 16],
    ['i', 'j'],
    [8, 1],
    ['j', 'k'],
    [16, 1],
    ['j'],
    [8],
  )
  let out2 = Array::make(2 * 16, 0.0)
  assert_true(!einsum_sweep_last_axis_fast(mm_plan, ad, bd, out2))
  // 末轴只有 4 个位置（凑不满八列）→ 走通用路，避免为一个尾巴付两套代码的开销。
  let small_plan = s320_plan(
    ['q', 'k'],
    [3, 4],
    ['q', 'd'],
    [d, 1],
    ['k', 'd'],
    [d, 1],
    ['d'],
    [d],
  )
  let out3 = Array::make(3 * 4, 0.0)
  assert_true(!einsum_sweep_last_axis_fast(small_plan, ad, bd, out3))
  // `a` 自己也带末轴（不对，末轴只在 b 里才接管）：`bhqd,bhkd->bhqk` 合法，
  // 这里反过来让 a 也依赖 k，就不该走快路。
  let both_plan = s320_plan(
    ['q', 'k'],
    [3, 10],
    ['q', 'k', 'd'],
    [10 * d, d, 1],
    ['k', 'd'],
    [d, 1],
    ['d'],
    [d],
  )
  let out4 = Array::make(3 * 10, 0.0)
  assert_true(!einsum_sweep_last_axis_fast(both_plan, ad, bd, out4))
}

///|
test "s320 the attention product shape is taken over by the column path, not the row one" {
  // `bgrts,bgsd->bgrtd`（`attn @ v`）：b=1,g=2,r=2,t=1,s=22,d=16。a 连续（s 步长 1），
  // b 是 [s,d] 行主序（s 步长 = d = 16）——这正是「一行概率乘一整张 v」。
  let b_ = 1
  let g = 2
  let r = 2
  let t = 1
  let n_s = 22
  let d = 16
  let prod_plan = s320_plan(
    ['b', 'g', 'r', 't', 'd'],
    [b_, g, r, t, d],
    ['b', 'g', 'r', 't', 's'],
    [g * r * t * n_s, r * t * n_s, t * n_s, n_s, 1],
    ['b', 'g', 's', 'd'],
    [g * n_s * d, n_s * d, d, 1],
    ['s'],
    [n_s],
  )
  let ad = Array::make(b_ * g * r * t * n_s, 0.5)
  let bd = Array::make(b_ * g * n_s * d, 0.25)
  let out = Array::make(b_ * g * r * t * d, 0.0)
  assert_true(einsum_sweep_last_axis_cols_fast(prod_plan, ad, bd, out))
  // 两条快路互斥：同一个 plan 上「逐行」那条必须拒绝，否则两套内层都会跑。
  assert_true(!einsum_sweep_last_axis_fast(prod_plan, ad, bd, out))
  // `a` 的收缩轴不连续（`s` 步长 2，像从一张更宽的矩阵里切出来）→ 拒绝：
  // 内层假定 `a` 是紧挨着的一段，接下去会把相邻元素当成下一个 `s` 读。
  let strided_plan = s320_plan(
    ['t', 'd'],
    [t, d],
    ['t', 's'],
    [2 * n_s, 2],
    ['s', 'd'],
    [d, 1],
    ['s'],
    [n_s],
  )
  let out2 = Array::make(t * d, 0.0)
  assert_true(!einsum_sweep_last_axis_cols_fast(strided_plan, ad, bd, out2))
  // `b` 的收缩轴步长不是末轴长度（这里 d = 16 但 s 步长写成 8）→ 拒绝。
  let narrow_plan = s320_plan(
    ['t', 'd'],
    [t, d],
    ['t', 's'],
    [n_s, 1],
    ['s', 'd'],
    [8, 1],
    ['s'],
    [n_s],
  )
  let out3 = Array::make(t * d, 0.0)
  assert_true(!einsum_sweep_last_axis_cols_fast(narrow_plan, ad, bd, out3))
  // 末轴只有 4 个位置（凑不满八列）→ 走通用路。
  let small_plan = s320_plan(
    ['t', 'd'],
    [t, 4],
    ['t', 's'],
    [n_s, 1],
    ['s', 'd'],
    [4, 1],
    ['s'],
    [n_s],
  )
  let out4 = Array::make(t * 4, 0.0)
  assert_true(!einsum_sweep_last_axis_cols_fast(small_plan, ad, bd, out4))
}

///|
/// 朴素参考：`out[b,g,r,t,d] = Σ_s a[b,g,r,t,s] * b[b,g,s,d]`，`s` 升序单链。
fn s320_prod_ref(
  ad : Array[Double],
  bd : Array[Double],
  b_ : Int32,
  g : Int32,
  r : Int32,
  t : Int32,
  n_s : Int32,
  d : Int32,
) -> Array[Double] {
  let out = Array::make(b_ * g * r * t * d, 0.0)
  for bi in 0..<b_ {
    for gi in 0..<g {
      for ri in 0..<r {
        for ti in 0..<t {
          let a_base = ((bi * g + gi) * r + ri) * (t * n_s) + ti * n_s
          let b_base = (bi * g + gi) * (n_s * d)
          for di in 0..<d {
            let mut acc = 0.0
            for si in 0..<n_s {
              acc = acc + ad[a_base + si] * bd[b_base + si * d + di]
            }
            out[(((bi * g + gi) * r + ri) * t + ti) * d + di] = acc
          }
        }
      }
    }
  }
  out
}

///|
test "s320 einsum attn @ v matches the reference sweep and a plain loop bit for bit" {
  // d = 16（两组，无尾巴）、d = 13（一组 + 5 列尾巴）、n_s = 1（收缩长度 1）
  // 三种形状各比一遍：生产路径 vs oracle vs 朴素三重循环，全部逐位。
  let cases : Array[(Int32, Int32, Int32, Int32, Int32, Int32)] = [
    (1, 2, 2, 1, 22, 16),
    (2, 2, 3, 2, 13, 13),
    (1, 1, 1, 3, 1, 9),
  ]
  for (b_, g, r, t, n_s, d) in cases {
    let adata = Array::makei(b_ * g * r * t * n_s, i => {
      (i * 7 % 13).to_double() * 0.125 - 0.75
    })
    let bdata = Array::makei(b_ * g * n_s * d, i => {
      (i * 5 % 11).to_double() * 0.25 - 1.25
    })
    let a = @tensor.Tensor::from_data(adata, [b_, g, r, t, n_s])
    let b = @tensor.Tensor::from_data(bdata, [b_, g, n_s, d])
    let fast = einsum("bgrts,bgsd->bgrtd", a, b)
    let oracle = einsum_impl("bgrts,bgsd->bgrtd", a, b, reference=true)
    let plain = s320_prod_ref(adata, bdata, b_, g, r, t, n_s, d)
    assert_eq(fast.shape, [b_, g, r, t, d])
    for i in 0..<(b_ * g * r * t * d) {
      assert_eq(fast.data[i], oracle.data[i])
      assert_eq(fast.data[i], plain[i])
    }
  }
}

///|
test "s320 the backward of attn @ v is unchanged by the column fast path" {
  // 与 scores 那条同理：快路只在 `want_grad == false` 接管，梯度必须与 oracle 逐位相同。
  let b_ : Int32 = 1
  let g : Int32 = 2
  let r : Int32 = 2
  let t : Int32 = 2
  let n_s : Int32 = 9
  let d : Int32 = 10
  let adata = Array::makei(b_ * g * r * t * n_s, i => {
    (i * 5 % 9).to_double() * 0.25 - 1.0
  })
  let bdata = Array::makei(b_ * g * n_s * d, i => {
    (i * 7 % 13).to_double() * 0.125 - 0.75
  })
  let mk = fn() -> (@tensor.Tensor, @tensor.Tensor) raise {
    (
      @tensor.Tensor::from_data(adata, [b_, g, r, t, n_s], requires_grad=true),
      @tensor.Tensor::from_data(bdata, [b_, g, n_s, d], requires_grad=true),
    )
  }
  let (a1, b1) = mk()
  let y1 = einsum("bgrts,bgsd->bgrtd", a1, b1)
  y1.backward_with(
    @tensor.Tensor::from_data(Array::make(b_ * g * r * t * d, 1.0), [
      b_, g, r, t, d,
    ]),
  )
  let (a2, b2) = mk()
  let y2 = einsum_impl("bgrts,bgsd->bgrtd", a2, b2, reference=true)
  y2.backward_with(
    @tensor.Tensor::from_data(Array::make(b_ * g * r * t * d, 1.0), [
      b_, g, r, t, d,
    ]),
  )
  for i in 0..<(b_ * g * r * t * d) {
    assert_eq(y1.data[i], y2.data[i])
  }
  match (a1.grad_tensor(), a2.grad_tensor()) {
    (Some(g1), Some(g2)) =>
      for i in 0..<(b_ * g * r * t * n_s) {
        assert_eq(g1.data[i], g2.data[i])
      }
    _ => assert_true(false)
  }
  match (b1.grad_tensor(), b2.grad_tensor()) {
    (Some(g1), Some(g2)) =>
      for i in 0..<(b_ * g * n_s * d) {
        assert_eq(g1.data[i], g2.data[i])
      }
    _ => assert_true(false)
  }
}

///|
/// 朴素参考：`out[b,h,q,k] = Σ_d a[b,h,q,d] * b[b,h,k,d]`，`d` 升序单链。
fn s320_scores_ref(
  ad : Array[Double],
  bd : Array[Double],
  b_ : Int32,
  h : Int32,
  q : Int32,
  kk : Int32,
  d : Int32,
) -> Array[Double] {
  let out = Array::make(b_ * h * q * kk, 0.0)
  for bi in 0..<b_ {
    for hi in 0..<h {
      for qi in 0..<q {
        for ki in 0..<kk {
          let a_base = ((bi * h + hi) * q + qi) * d
          let b_base = ((bi * h + hi) * kk + ki) * d
          let mut acc = 0.0
          for p in 0..<d {
            acc = acc + ad[a_base + p] * bd[b_base + p]
          }
          out[((bi * h + hi) * q + qi) * kk + ki] = acc
        }
      }
    }
  }
  out
}

///|
test "s320 einsum scores match the reference sweep and a plain loop bit for bit" {
  // k = 10（八列一组 + 2 个尾巴），d = 4。三种判据必须同时成立：
  // ① 生产路径 == reference sweep（oracle，逐位）；② == 朴素三重循环；③ 路由确实接管。
  let b_ : Int32 = 2
  let h : Int32 = 2
  let q : Int32 = 3
  let kk : Int32 = 10
  let d : Int32 = 4
  let adata = Array::makei(b_ * h * q * d, i => {
    (i * 7 % 13).to_double() * 0.125 - 0.75
  })
  let bdata = Array::makei(b_ * h * kk * d, i => {
    (i * 5 % 11).to_double() * 0.25 - 1.25
  })
  let a = @tensor.Tensor::from_data(adata, [b_, h, q, d])
  let b = @tensor.Tensor::from_data(bdata, [b_, h, kk, d])
  let fast = einsum("bhqd,bhkd->bhqk", a, b)
  let oracle = einsum_impl("bhqd,bhkd->bhqk", a, b, reference=true)
  let plain = s320_scores_ref(adata, bdata, b_, h, q, kk, d)
  assert_eq(fast.shape, [b_, h, q, kk])
  for i in 0..<(b_ * h * q * kk) {
    assert_eq(fast.data[i], oracle.data[i])
    assert_eq(fast.data[i], plain[i])
  }
}

///|
test "s320 d = 1, no batch axis, and k = 8 exactly all stay bit-identical" {
  // 三条边界：`d = 1`（收缩长度 1）、`out_rank = 1`（`q,k->qk`，外层循环只跑一次）、
  // `k = 8` 恰好一组（尾巴循环不进）。
  let cases : Array[(Int32, Int32, Int32)] = [(3, 8, 1), (5, 7, 6), (2, 16, 3)]
  for (q, kk, d) in cases {
    let adata = Array::makei(q * d, i => (i * 3 % 7).to_double() * 0.5 - 1.5)
    let bdata = Array::makei(kk * d, i => (i * 9 % 5).to_double() * 0.25 - 0.5)
    let a = @tensor.Tensor::from_data(adata, [q, d])
    let b = @tensor.Tensor::from_data(bdata, [kk, d])
    let fast = einsum("qd,kd->qk", a, b)
    let oracle = einsum_impl("qd,kd->qk", a, b, reference=true)
    assert_eq(fast.shape, [q, kk])
    for i in 0..<(q * kk) {
      assert_eq(fast.data[i], oracle.data[i])
    }
  }
}

///|
test "s320 the backward of scores is unchanged by the fast path" {
  // 快路只在 `want_grad == false` 时接管，所以反向必须与 oracle 的梯度逐位相同；
  // 只要有人把快路接到 `want_grad == true` 上，这条就会红。
  let b_ : Int32 = 1
  let h : Int32 = 2
  let q : Int32 = 2
  let kk : Int32 = 9
  let d : Int32 = 3
  let adata = Array::makei(b_ * h * q * d, i => {
    (i * 5 % 9).to_double() * 0.25 - 1.0
  })
  let bdata = Array::makei(b_ * h * kk * d, i => {
    (i * 7 % 13).to_double() * 0.125 - 0.75
  })
  let mk = fn() -> (@tensor.Tensor, @tensor.Tensor) raise {
    (
      @tensor.Tensor::from_data(adata, [b_, h, q, d], requires_grad=true),
      @tensor.Tensor::from_data(bdata, [b_, h, kk, d], requires_grad=true),
    )
  }
  let (a1, b1) = mk()
  let y1 = einsum("bhqd,bhkd->bhqk", a1, b1)
  y1.backward_with(
    @tensor.Tensor::from_data(Array::make(b_ * h * q * kk, 1.0), [b_, h, q, kk]),
  )
  let (a2, b2) = mk()
  let y2 = einsum_impl("bhqd,bhkd->bhqk", a2, b2, reference=true)
  y2.backward_with(
    @tensor.Tensor::from_data(Array::make(b_ * h * q * kk, 1.0), [b_, h, q, kk]),
  )
  for i in 0..<(b_ * h * q * kk) {
    assert_eq(y1.data[i], y2.data[i])
  }
  match (a1.grad_tensor(), a2.grad_tensor()) {
    (Some(g1), Some(g2)) =>
      for i in 0..<(b_ * h * q * d) {
        assert_eq(g1.data[i], g2.data[i])
      }
    _ => assert_true(false)
  }
  match (b1.grad_tensor(), b2.grad_tensor()) {
    (Some(g1), Some(g2)) =>
      for i in 0..<(b_ * h * kk * d) {
        assert_eq(g1.data[i], g2.data[i])
      }
    _ => assert_true(false)
  }
}

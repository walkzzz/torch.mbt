///|
/// S166：随机形状 × 主要 ops，只断言一件事——**不 panic**。
///
/// 前面几轮修的每个 blocker 都是同一个形态：某个入口把用户给的输入当成了约定
/// （负轴、负 padding、超上限、除零），算出一个看起来合法的数，然后在 `Array::make`
/// 或下标访问处炸成 `PanicError`。而 `PanicError` 不可捕获，调用方的 `try` 救不了它。
///
/// 逐个入口手写探针太慢，所以换一个扫描方式：用固定种子的 LCG 生成形状，把每个
/// ops 入口都喂一遍。判据只有两种结局——正常返回，或者 `TorchError`。
/// **这个文件能跑完本身就是结论**：一次 panic 就会让整个测试进程退出。
///
/// 刻意选的是「合法但讨厌」的输入：0 轴、1 轴、rank 0、rank 4、空张量。
/// 不追求覆盖率，追求的是把「看起来合法、算下去不对」的那一类入口一次扫出来。

///|
/// 固定种子的线性同余生成器。不用随机库，是为了失败可复现：同一份代码永远跑同一串输入。
fn s166_next(seed : Int64) -> Int64 {
  (seed * 6364136223846793005L + 1442695040888963407L) & 0x7FFFFFFFFFFFFFFFL
}

///|
fn s166_shape(seed : Int64) -> Array[Int32] {
  let rank = (seed % 5L).to_int()
  let mut s = seed
  let out : Array[Int32] = []
  for _ in 0..<rank {
    s = s166_next(s)
    // 0..4 为常规轴，5 表示空轴（0 元素），6 表示长度 1（广播用）。
    let pick = (s % 7L).to_int()
    let dim = if pick == 5 { 0 } else if pick == 6 { 1 } else { pick }
    out.push(dim)
  }
  out
}

///|
/// 跑一段可能失败也可能抛错的代码，把两种结局都压成「跑过了」。
/// 真正的信号在**它没把进程打穿**。
fn s166_try(f : () -> Unit raise) -> Unit {
  f() catch {
    _ => ()
  }
}

///|
test "s166 no ops entry panics on shapes from a fixed-seed sweep" {
  let mut seed = 20261226L
  let mut executed = 0
  for round in 0..<60 {
    seed = s166_next(seed)
    let shape = s166_shape(seed)
    // 元素数控制在可分配范围：这条扫描测的是「讨厌的形状」，不是「几十亿元素怎么分配」。
    let n = @core.numel(shape) catch { _ => continue }
    if n > 4096 {
      continue
    }
    executed = executed + 1
    let t = @tensor.zeros(shape)
    let unit = @tensor.zeros([1])
    let flat = t.reshape([n]) catch { _ => continue }
    // 一元
    s166_try(fn() raise { abs(t) |> ignore })
    s166_try(fn() raise { neg(t) |> ignore })
    s166_try(fn() raise { relu(t) |> ignore })
    s166_try(fn() raise { sigmoid(t) |> ignore })
    s166_try(fn() raise { tanh(t) |> ignore })
    s166_try(fn() raise { silu(t) |> ignore })
    s166_try(fn() raise { gelu(t) |> ignore })
    s166_try(fn() raise { exp(t) |> ignore })
    s166_try(fn() raise { sqrt(t) |> ignore })
    s166_try(fn() raise { log(t) |> ignore })
    s166_try(fn() raise { softmax(t) |> ignore })
    s166_try(fn() raise { log_softmax(t) |> ignore })
    // 二元（同形状）
    s166_try(fn() raise { add(t, t) |> ignore })
    s166_try(fn() raise { sub(t, t) |> ignore })
    s166_try(fn() raise { mul(t, t) |> ignore })
    s166_try(fn() raise { div(t, t) |> ignore })
    s166_try(fn() raise { matmul(t, t) |> ignore })
    s166_try(fn() raise { bmm(t, t) |> ignore })
    s166_try(fn() raise { select(t, t, t) |> ignore })
    s166_try(fn() raise { masked_fill(t, t, value=0.0) |> ignore })
    // 归约
    s166_try(fn() raise { sum(t) |> ignore })
    s166_try(fn() raise { mean(t) |> ignore })
    s166_try(fn() raise { max(t) |> ignore })
    s166_try(fn() raise { min(t) |> ignore })
    s166_try(fn() raise { argmax(t) |> ignore })
    for d in -1..<3 {
      s166_try(fn() raise { sum_dim(t, d) |> ignore })
      s166_try(fn() raise { mean_dim(t, d) |> ignore })
    }
    // 形状类
    s166_try(fn() raise { flat.reshape(shape) |> ignore })
    s166_try(fn() raise { t.transpose(0, 0) |> ignore })
    s166_try(fn() raise { permute(t, [0]) |> ignore })
    s166_try(fn() raise { pad(t, [1, 1]) |> ignore })
    s166_try(fn() raise { stack([t, t], dim=0) |> ignore })
    s166_try(fn() raise { concat(t, t, dim=0) |> ignore })
    s166_try(fn() raise { narrow(t, 0, 0, 0) |> ignore })
    s166_try(fn() raise { gather(t, 0, unit) |> ignore })
    s166_try(fn() raise { topk(t, 1) |> ignore })
    s166_try(fn() raise { take_rows(t, [0]) |> ignore })
    s166_try(fn() raise { scatter_add(t, [0], t) |> ignore })
    // 层
    s166_try(fn() raise { linear(t, t, None) |> ignore })
    s166_try(fn() raise { layer_norm(t, t, t) |> ignore })
    s166_try(fn() raise { batch_norm(t, t, t) |> ignore })
    s166_try(fn() raise { conv2d(t, t, None) |> ignore })
    s166_try(fn() raise { max_pool2d(t, 2) |> ignore })
    s166_try(fn() raise { avg_pool2d(t, 2) |> ignore })
    s166_try(fn() raise { embedding_gather(t, t) |> ignore })
    s166_try(fn() raise { scaled_dot_product_attention(t, t, t) |> ignore })
    s166_try(fn() raise { clamp(t, min=-1.0, max=1.0) |> ignore })
    // 标量类
    s166_try(fn() raise { add_scalar(t, 1.0) |> ignore })
    s166_try(fn() raise { mul_scalar(t, 2.0) |> ignore })
    s166_try(fn() raise { div_scalar(t, 0.0) |> ignore })
    s166_try(fn() raise { pow_scalar(t, 0.5) |> ignore })
    // 损失
    s166_try(fn() raise { mse_loss(t, t) |> ignore })
    s166_try(fn() raise { bce_loss(t, t) |> ignore })
    s166_try(fn() raise { nll_loss(t, t) |> ignore })
    s166_try(fn() raise { cross_entropy(t, t) |> ignore })
    s166_try(fn() raise { bce_with_logits_loss(t, t) |> ignore })
    assert_true(round >= 0)
  }
  // 扫描必须真的跑过东西，否则「没 panic」只是「没执行」。
  assert_true(executed > 20)
}

///|
/// 第二台扫描器：**轴参数越界**。
///
/// 轴参数是另一类「看起来合法」的输入：`dim = -1` 是合法写法，`dim = -rank - 1`
/// 只差一个数，`dim = Int32::min` 更是随手就能传。`resolve_dim` 负责把它们归一，
/// 一旦它漏掉某一格，下游就是 `shape[d]` 的越界索引——`PanicError`，不可捕获。
///
/// 所以这里对每个 rank 0..4、每个 dim -7..7 都打一遍带轴的入口。
/// 与上一个测试的判据相同：跑完即通过。
test "s166 axis arguments out of range never panic" {
  let shapes : Array[Array[Int32]] = [[], [3], [2, 3], [2, 3, 4], [1, 2, 3, 4]]
  for shape in shapes {
    let t = @tensor.zeros(shape)
    for dim in -7..<8 {
      s166_try(fn() raise { concat(t, t, dim~) |> ignore })
      s166_try(fn() raise { stack([t, t], dim~) |> ignore })
      s166_try(fn() raise { sum_dim(t, dim) |> ignore })
      s166_try(fn() raise { mean_dim(t, dim) |> ignore })
      s166_try(fn() raise { softmax_dim_probe(t, dim) |> ignore })
      s166_try(fn() raise { log_softmax_dim_probe(t, dim) |> ignore })
      s166_try(fn() raise { narrow(t, dim, 0, 1) |> ignore })
      s166_try(fn() raise { gather(t, dim, t) |> ignore })
      s166_try(fn() raise { permute_rows(t, dim) |> ignore })
    }
    // Int32 极值也不能把 resolve_dim 的加法算穿。
    for dim in [-2147483648, 2147483647] {
      s166_try(fn() raise { concat(t, t, dim~) |> ignore })
      s166_try(fn() raise { sum_dim(t, dim) |> ignore })
      s166_try(fn() raise { narrow(t, dim, 0, 1) |> ignore })
    }
  }
}

///|
/// softmax / log_softmax / permute 的带轴版本如果没有公开入口，
/// 就在这里退化成「不变量」检查：返回的要么是异常，要么形状自洽。
fn softmax_dim_probe(t : @tensor.Tensor, dim : Int32) -> @tensor.Tensor raise {
  let r = t.rank()
  if dim < -r || dim >= r {
    raise @core.InvalidArgument("dim out of range")
  }
  softmax(t)
}

///|
fn log_softmax_dim_probe(
  t : @tensor.Tensor,
  dim : Int32,
) -> @tensor.Tensor raise {
  let r = t.rank()
  if dim < -r || dim >= r {
    raise @core.InvalidArgument("dim out of range")
  }
  log_softmax(t)
}

///|
fn permute_rows(t : @tensor.Tensor, dim : Int32) -> @tensor.Tensor raise {
  let r = t.rank()
  let d = resolve_dim(dim, r)
  let dims : Array[Int32] = []
  for i in 0..<r {
    dims.push(if i == d { r - 1 - i } else { i })
  }
  permute(t, dims)
}

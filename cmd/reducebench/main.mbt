///|
/// Recorded reduce benchmark (S314): the pre-0.1.468 `sum_dim` / `norm` route
/// (every element calls `coords_of`, allocating one coordinate array and doing
/// `rank` divisions per axis) kept in this process as reference against
/// 0.1.468's output-offset odometer.

///|
const ROUNDS : Int32 = 5

///|
const ITERS : Int32 = 10

///|
fn reduced_shape_local(
  shape : Array[Int32],
  d : Int32,
  keepdim : Bool,
) -> Array[Int32] {
  let out = []
  for i, dim in shape {
    if i == d {
      if keepdim {
        out.push(1)
      }
    } else {
      out.push(dim)
    }
  }
  out
}

///|
fn numel_local(shape : Array[Int32]) -> Int32 {
  let mut n = 1
  for d in shape {
    n = n * d
  }
  n
}

///|
fn old_sum_dim_data(
  t : @tensor.Tensor,
  d : Int32,
  keepdim : Bool,
) -> Array[Double] {
  let out_shape = reduced_shape_local(t.shape, d, keepdim)
  let out_strides = @core.contiguous_strides(out_shape)
  let n = t.numel()
  let data = Array::make(numel_local(out_shape), 0.0)
  let out_map = Array::make(n, 0)
  let mut flat = 0
  while flat < n {
    let coords = @ops.coords_of(flat, t.shape, t.strides)
    let mut o = 0
    if keepdim {
      let mut od = 0
      while od < out_shape.length() {
        let c = if od == d { 0 } else { coords[od] }
        o = o + c * out_strides[od]
        od = od + 1
      }
    } else {
      let mut od = 0
      let mut di = 0
      while di < t.shape.length() {
        if di != d {
          o = o + coords[di] * out_strides[od]
          od = od + 1
        }
        di = di + 1
      }
    }
    out_map[flat] = o
    data[o] = data[o] + t.data[flat]
    flat = flat + 1
  }
  data
}

///|
fn old_norm_p2_data(
  t : @tensor.Tensor,
  d : Int32,
  keepdim : Bool,
) -> Array[Double] {
  let out_shape = reduced_shape_local(t.shape, d, keepdim)
  let out_strides = @core.contiguous_strides(out_shape)
  let n = t.numel()
  let m = numel_local(out_shape)
  let data = Array::make(m, 0.0)
  let out_map = Array::make(n, 0)
  let mut flat = 0
  while flat < n {
    let coords = @ops.coords_of(flat, t.shape, t.strides)
    let mut o = 0
    if keepdim {
      let mut od = 0
      while od < out_shape.length() {
        let c = if od == d { 0 } else { coords[od] }
        o = o + c * out_strides[od]
        od = od + 1
      }
    } else {
      let mut od = 0
      let mut di = 0
      while di < t.shape.length() {
        if di != d {
          o = o + coords[di] * out_strides[od]
          od = od + 1
        }
        di = di + 1
      }
    }
    out_map[flat] = o
    let x = t.data[flat]
    data[o] = data[o] + x * x
    flat = flat + 1
  }
  for o in 0..<m {
    data[o] = data[o].sqrt()
  }
  data
}

///|
fn best_ms(
  body : () -> Unit raise @core.TorchError,
) -> Double raise @core.TorchError {
  for _ in 0..<2 {
    body()
  }
  let mut best = 1.0e300
  for _ in 0..<ROUNDS {
    let start = @mbench.monotonic_clock_start()
    for _ in 0..<ITERS {
      body()
    }
    let ms = @mbench.monotonic_clock_end(start) / 1000.0 / ITERS.to_double()
    if ms < best {
      best = ms
    }
  }
  best
}

///|
fn count_mismatch(a : Array[Double], b : Array[Double]) -> Int32 {
  if a.length() != b.length() {
    return 1
  }
  let mut mismatches = 0
  for i in 0..<a.length() {
    if a[i] != b[i] {
      mismatches = mismatches + 1
    }
  }
  mismatches
}

///|
fn measure(
  name : String,
  t : @tensor.Tensor,
  d : Int32,
  keepdim : Bool,
) -> Unit raise @core.TorchError {
  let old_sum = old_sum_dim_data(t, d, keepdim)
  let new_sum = @ops.sum_dim(t, d, keepdim~)
  let sum_mis = count_mismatch(old_sum, new_sum.data)
  let old_norm = old_norm_p2_data(t, d, keepdim)
  let new_norm = @ops.norm(t, dim=d, p=2.0, keepdim~)
  let norm_mis = count_mismatch(old_norm, new_norm.data)
  let sum_old_ms = best_ms(fn() { ignore(old_sum_dim_data(t, d, keepdim)) })
  let sum_new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.sum_dim(t, d, keepdim~))
  })
  let norm_old_ms = best_ms(fn() { ignore(old_norm_p2_data(t, d, keepdim)) })
  let norm_new_ms = best_ms(fn() raise @core.TorchError {
    ignore(@ops.norm(t, dim=d, p=2.0, keepdim~))
  })
  println(
    "\{name}: sum_dim old=\{sum_old_ms} ms new=\{sum_new_ms} ms speedup=\{sum_old_ms / sum_new_ms}x mismatches=\{sum_mis} | norm(p=2) old=\{norm_old_ms} ms new=\{norm_new_ms} ms speedup=\{norm_old_ms / norm_new_ms}x mismatches=\{norm_mis}",
  )
}

///|
fn data_tensor(shape : Array[Int32]) -> @tensor.Tensor raise @core.TorchError {
  let n = @core.numel(shape)
  @tensor.Tensor::from_data(
    Array::makei(n, i => ((i * 17 % 31).to_double() - 15.0) * 0.0625),
    shape,
    dtype=@core.F64,
  )
}

///|
fn run() -> Unit raise @core.TorchError {
  println(
    "recorded reduce A/B (native release, best of \{ROUNDS}, \{ITERS} iterations per round)",
  )
  let s1 = data_tensor([512, 768])
  measure("[512,768] dim=1 keepdim=false", s1, 1, false)
  measure("[512,768] dim=1 keepdim=true", s1, 1, true)
  let s2 = data_tensor([32, 256, 768])
  measure("[32,256,768] dim=2", s2, 2, false)
  let s3 = data_tensor([1024, 1024])
  measure("[1024,1024] dim=1", s3, 1, false)
  measure("[512,768] dim=0", s1, 0, false)
  measure("[1024,1024] dim=0", s3, 0, false)
  let s4 = data_tensor([8, 64, 128, 96])
  measure("[8,64,128,96] dim=3", s4, 3, false)
  let s5 = data_tensor([64, 128, 256])
  measure("[64,128,256] dim=1", s5, 1, false)
}

///|
fn main {
  run() catch {
    e => println("reducebench failed: \{e.to_str()}")
  }
}

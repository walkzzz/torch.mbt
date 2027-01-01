///|
/// A dense n-dimensional array.
///
/// V0.1 keeps a row-major `data` buffer per tensor and materialises views, so
/// every kernel can assume contiguity. `strides` is kept as metadata and is
/// always the contiguous stride vector of `shape`.
///
/// Autograd is expressed with `grad_fn` closures: an output tensor records its
/// input tensors in `parents` and a closure that pushes gradients into them.
/// `backward` walks this DAG in reverse topological order.
pub struct Tensor {
  id : Int32
  shape : Array[Int32]
  strides : Array[Int32]
  data : Array[Double]
  dtype : @core.DType
  device : @core.Device
  mut requires_grad : Bool
  mut grad : Array[Double]?
  mut grad_fn : ((Array[Double]) -> Unit)?
  mut parents : Array[Tensor]
  mut parent_versions : Array[Int32]
  mut version : Int32
  mut name : String
}

///|
pub fn Tensor::from_data(
  data : Array[Double],
  shape : Array[Int32],
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
  requires_grad~ : Bool = false,
) -> Tensor raise @core.TorchError {
  let n = @core.numel(shape)
  if data.length() != n {
    raise @core.ShapeMismatch(
      "data length \{data.length()} does not match shape \{@core.shape_to_str(shape)} (= \{n})",
    )
  }
  let buf = Array::make(n, 0.0)
  for i, v in data {
    buf[i] = dtype.cast_value(v)
  }
  {
    id: @core.fresh_id(),
    shape: shape.copy(),
    strides: @core.contiguous_strides(shape),
    data: buf,
    dtype,
    device,
    requires_grad,
    grad: None,
    grad_fn: None,
    parents: [],
    parent_versions: [],
    version: 0,
    name: "",
  }
}

///|
/// `from_data` minus the length check — the one thing in it that can raise.
///
/// Why (缺口清单 `moonmind-开发进展与上游缺口-0.1.405.md` 第 ④ 条): `from_data`
/// raises, so every constant a caller builds carries `raise TorchError` up the
/// whole call chain — including reading a table of weights that is known to be
/// the right size because it was just sliced. This entry keeps the copy and the
/// `dtype` rounding, and drops the check.
///
/// 契约：调用方保证 `data.length() == @core.numel(shape)`。不满足时不做任何修补——
/// 缓冲区短了，后续读取按 MoonBit 的数组越界**panic**处理，不是 `TorchError`。
/// 「不校验」换来的是签名干净，不是把校验挪到看不见的地方。
pub fn Tensor::from_data_unchecked(
  data : Array[Double],
  shape : Array[Int32],
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
  requires_grad~ : Bool = false,
) -> Tensor {
  // The element count is computed here instead of via `@core.numel`, which is
  // the very check this entry point drops (`numel` raises on a bad shape).
  let mut n64 = 1L
  for d in shape {
    n64 = n64 * d.to_int64()
  }
  let n = n64.to_int()
  let buf = Array::make(n, 0.0)
  for i, v in data {
    if i >= n {
      break
    }
    buf[i] = dtype.cast_value(v)
  }
  {
    id: @core.fresh_id(),
    shape: shape.copy(),
    strides: @core.contiguous_strides(shape),
    data: buf,
    dtype,
    device,
    requires_grad,
    grad: None,
    grad_fn: None,
    parents: [],
    parent_versions: [],
    version: 0,
    name: "",
  }
}

///|
/// Build a tensor from a buffer the caller hands over, rounding it to `dtype`
/// precision in place instead of copying.
///
/// `from_data` copies because it cannot know whether the caller keeps the
/// buffer; the creation helpers and operator kernels always build a fresh
/// array, so they can transfer ownership and skip one full-size allocation
/// plus the copy that fills it.
pub fn Tensor::from_owned(
  data : Array[Double],
  shape : Array[Int32],
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
  requires_grad~ : Bool = false,
) -> Tensor raise @core.TorchError {
  let n = @core.numel(shape)
  if data.length() != n {
    raise @core.ShapeMismatch(
      "data length \{data.length()} does not match shape \{@core.shape_to_str(shape)} (= \{n})",
    )
  }
  for i in 0..<n {
    data[i] = dtype.cast_value(data[i])
  }
  Tensor::from_buffer(data, shape, dtype~, device~, requires_grad~)
}

///|
/// Build a tensor from an existing buffer without copying. The buffer is
/// assumed to already respect `dtype` precision.
pub fn Tensor::from_buffer(
  data : Array[Double],
  shape : Array[Int32],
  dtype~ : @core.DType = @core.F32,
  device~ : @core.Device = @core.CPU,
  requires_grad~ : Bool = false,
) -> Tensor raise @core.TorchError {
  let n = @core.numel(shape)
  if data.length() != n {
    raise @core.ShapeMismatch("buffer length \{data.length()} != numel \{n}")
  }
  {
    id: @core.fresh_id(),
    shape: shape.copy(),
    strides: @core.contiguous_strides(shape),
    data,
    dtype,
    device,
    requires_grad,
    grad: None,
    grad_fn: None,
    parents: [],
    parent_versions: [],
    version: 0,
    name: "",
  }
}

///|
pub fn Tensor::numel(self : Tensor) -> Int32 {
  let mut n = 1
  for d in self.shape {
    n = n * d
  }
  n
}

///|
pub fn Tensor::rank(self : Tensor) -> Int32 {
  self.shape.length()
}

///|
pub fn Tensor::is_contiguous(self : Tensor) -> Bool {
  self.strides == @core.contiguous_strides(self.shape)
}

///|
pub fn Tensor::set_name(self : Tensor, name : String) -> Tensor {
  self.name = name
  self
}

///|
pub fn Tensor::requires_grad_(self : Tensor, flag : Bool) -> Tensor {
  self.requires_grad = flag
  self
}

///|
/// Flat offset of a multi-index, honouring strides and bounds checking.
pub fn Tensor::flat_index(
  self : Tensor,
  index : Array[Int32],
) -> Int32 raise @core.TorchError {
  if index.length() != self.rank() {
    raise @core.IndexOutOfBounds(
      "expected \{self.rank()} indices, got \{index.length()}",
    )
  }
  let mut offset = 0
  let mut d = 0
  while d < index.length() {
    let i = index[d]
    if i < 0 || i >= self.shape[d] {
      raise @core.IndexOutOfBounds(
        "index \{i} out of range for dim \{d} of size \{self.shape[d]}",
      )
    }
    offset = offset + i * self.strides[d]
    d = d + 1
  }
  offset
}

///|
pub fn Tensor::at(
  self : Tensor,
  index : Array[Int32],
) -> Double raise @core.TorchError {
  self.data[self.flat_index(index)]
}

///|
pub fn Tensor::set_at(
  self : Tensor,
  index : Array[Int32],
  value : Double,
) -> Unit raise @core.TorchError {
  let offset = self.flat_index(index)
  self.data[offset] = self.dtype.cast_value(value)
  self.version = self.version + 1
}

///|
pub fn Tensor::get1(self : Tensor, i : Int32) -> Double raise @core.TorchError {
  self.at([i])
}

///|
pub fn Tensor::get2(
  self : Tensor,
  i : Int32,
  j : Int32,
) -> Double raise @core.TorchError {
  self.at([i, j])
}

///|
/// Largest element of the buffer.
///
/// A NaN wins outright instead of being compared: `NaN > m` is false, but
/// `NaN < m` is false too, so a comparison-only scan would keep the NaN when it
/// happens to sit at `data[0]` and silently skip it anywhere else -- the same
/// multiset in a different order would report a different maximum. `softmax`
/// already propagates NaN from any position (the NaN enters its `exp` and the
/// sum), so the scans here follow the same rule.
pub fn Tensor::max_value(self : Tensor) -> Double {
  let mut m = self.data[0]
  for v in self.data {
    if v != v {
      return v
    }
    if v > m {
      m = v
    }
  }
  m
}

///|
/// Smallest element of the buffer, with the same NaN rule as `max_value`.
pub fn Tensor::min_value(self : Tensor) -> Double {
  let mut m = self.data[0]
  for v in self.data {
    if v != v {
      return v
    }
    if v < m {
      m = v
    }
  }
  m
}

///|
pub fn Tensor::sum_all(self : Tensor) -> Double {
  let mut s = 0.0
  for v in self.data {
    s = s + v
  }
  s
}

///|
/// Total elementwise L2 distance to `other`, used by tests and benchmarks.
pub fn Tensor::l2_distance(
  self : Tensor,
  other : Tensor,
) -> Double raise @core.TorchError {
  if self.shape != other.shape {
    raise @core.ShapeMismatch("l2_distance requires equal shapes")
  }
  let mut acc = 0.0
  let mut i = 0
  while i < self.data.length() {
    let d = self.data[i] - other.data[i]
    acc = acc + d * d
    i = i + 1
  }
  acc.sqrt()
}

///|
/// Materialise a contiguous copy, staying on the autograd tape.
///
/// V0.1 tensors are always contiguous, so this is a plain clone used to detach
/// storage when needed. It is not a detach: the result keeps `requires_grad`
/// and registers `self` as its parent, forwarding the upstream gradient exactly
/// like `copy()` (inside `no_grad` nothing is recorded). Returning a fresh,
/// unlinked buffer here used to break `matmul(...).transpose(...).contiguous()`
/// chains while leaving `requires_grad = false` on the result. Use `detach()`
/// when a plain unlinked buffer is what you want.
pub fn Tensor::contiguous(self : Tensor) -> Tensor raise @core.TorchError {
  self.copy()
}

///|
/// Detach from the autograd graph, sharing the underlying buffer.
pub fn Tensor::detach(self : Tensor) -> Tensor {
  {
    id: @core.fresh_id(),
    shape: self.shape.copy(),
    strides: self.strides.copy(),
    data: self.data,
    dtype: self.dtype,
    device: self.device,
    requires_grad: false,
    grad: None,
    grad_fn: None,
    parents: [],
    parent_versions: [],
    version: 0,
    name: self.name,
  }
}

///|
/// Copy a tensor to another device, preserving values and autograd linkage.
///
/// Only the two host devices have kernels: `CPU` and `WASM` both run in this
/// process. `CUDA(i)` and `NPU(i)` are carried as labels for the IR and the
/// roadmap, and every arithmetic op would still execute on the host while the
/// tensor claimed `cuda:0` -- a caller who moved a model to "the GPU" would get
/// slower CPU numbers and no hint. `BackendUnsupported` names that instead of
/// letting the label win.
///
/// Tensors built with `device=@core.CUDA(0)` directly are still legal: the label
/// is metadata (it is what the device-mismatch checks compare), and the
/// serialiser round-trips it. This guard is about the move a user asks for.
pub fn Tensor::to(
  self : Tensor,
  device : @core.Device,
) -> Tensor raise @core.TorchError {
  if !device.is_host() {
    raise @core.BackendUnsupported(
      "device \{device.to_str()} has no backend: only cpu and wasm execute; the label is metadata, not a kernel",
    )
  }
  let out = Tensor::from_data(
    self.data.copy(),
    self.shape,
    dtype=self.dtype,
    device~,
    requires_grad=self.requires_grad && @core.is_grad_enabled(),
  )
  // Only link when the result actually requires grad. Inside `no_grad` the move
  // is a plain copy, and attaching a `grad_fn` there would leave a tensor that
  // says `requires_grad=false` while still pointing at its source -- a misleading
  // pair of fields, and a retained reference for the lifetime of the copy.
  if out.requires_grad {
    out.parents = [self]
    out.parent_versions = [self.version]
    out.grad_fn = Some(fn(g) { acc_grad(self, g) })
  }
  out
}

///|
/// Cast to another dtype, staying on the autograd tape.
///
/// `to` moves between devices and keeps the dtype; this moves between dtypes and
/// keeps the device. Both were missing their other half: a caller with an `f64`
/// tensor and an `f32` layer had no expression for "drop the extra bits", so
/// every mixed-precision path had to materialise through `Array[Double]` by
/// hand, outside the tape.
///
/// The gradient of a cast is a cast: every element is its own derivative, so the
/// backward pass accumulates the upstream gradient into the source unchanged
/// (no rounding on the way back -- a gradient is not stored at the *target*
/// precision, it is stored at the source's).
pub fn Tensor::to_dtype(
  self : Tensor,
  dtype : @core.DType,
) -> Tensor raise @core.TorchError {
  let out = Tensor::from_data(
    self.data.copy(),
    self.shape,
    dtype~,
    device=self.device,
    requires_grad=self.requires_grad && @core.is_grad_enabled(),
  )
  if out.requires_grad {
    out.parents = [self]
    out.parent_versions = [self.version]
    out.grad_fn = Some(fn(g) { acc_grad(self, g) })
  }
  out.name = self.name
  out
}

///|
/// Copy the values into a fresh buffer, staying on the autograd tape.
///
/// A copy is not a detach: the result is the identity of its source as far as
/// gradients are concerned, so `sum(x.copy()).backward()` fills `x.grad`. Losing
/// the link while keeping `requires_grad` is the one combination a caller cannot
/// detect -- the copy says it wants gradients, `backward()` accepts it, and the
/// source silently never learns anything.
///
/// Inside `no_grad` the copy records nothing (`to` settles it the same way); use
/// `detach` when the plain, unlinked buffer is what you want.
pub fn Tensor::copy(self : Tensor) -> Tensor raise @core.TorchError {
  // 这里刻意不走 `from_data`（S324）：`from_data` 会把传进去的数组再
  // `Array::make` 一份、再逐元素 `cast_value` 一遍，于是 `self.data.copy()`
  // 加上它就成了**两份缓冲区、两遍全量写**。12 MiB 的张量上这多出来的一整份
  // 拷贝是本机（`cmd/f32prefill` 探针：一次 12 MiB 分配 + 全量写 3.8–4.4 ms）
  // 最贵的一步。
  //
  // 直接构造为什么是逐位等价的：本仓每一条构造路径（`from_data` /
  // `from_data_unchecked`）都已经在写入时做过一次 `dtype.cast_value`，所以
  // `self.data` 里的值已经是 cast 之后的结果，`cast_value` 再作用一次是恒等。
  // 少掉的只有那份多余的缓冲，值不变。
  // 少掉了 `from_data` 那次「`data.length()` 必须等于 `numel(shape)`」的校验，
  // 就在这里补回来 —— 它同时是签名里 `raise @core.TorchError` 的唯一来源
  // （不补的话编译器会说这个 error type 从没被用过）。校验是 O(rank)，不碰缓冲区。
  let n = @core.numel(self.shape)
  if n != self.data.length() {
    raise @core.ShapeMismatch(
      "copy: shape \{@core.shape_to_str(self.shape)} (= \{n}) does not match data length \{self.data.length()}",
    )
  }
  let out = {
    id: @core.fresh_id(),
    shape: self.shape.copy(),
    strides: @core.contiguous_strides(self.shape),
    data: self.data.copy(),
    dtype: self.dtype,
    device: self.device,
    requires_grad: self.requires_grad && @core.is_grad_enabled(),
    grad: None,
    grad_fn: None,
    parents: [],
    parent_versions: [],
    version: 0,
    name: "",
  }
  if out.requires_grad {
    out.parents = [self]
    out.parent_versions = [self.version]
    out.grad_fn = Some(fn(g) { acc_grad(self, g) })
  }
  out.name = self.name
  out
}

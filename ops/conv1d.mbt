///|
/// 1-D convolution over `[N, C, L]` with `[O, C, K]` weights, differentiable end
/// to end.
///
/// This is G11 的最后一项。实现上没有第二套循环：`L` 轴先按 `padding` 常量补齐，
/// 再把 `[N, C, L']` 看成 `[N, C, 1, L']`、`[O, C, K]` 看成 `[O, C, 1, K]` 交给
/// `conv2d`（`padding = 0`，因为补齐已经做完）。于是三件事不必重写：
/// ① 通道判据与 `stride` 判据；② 输出元素数的 `Int64` 越限守卫；③ 反向。
///
/// 两处细节写在这里，免得下一个人把它「简化」回直接传 `padding`：
/// - `conv2d` 的 `padding` 是对 `H` 与 `W` **同时**生效的对称值；`[N, C, 1, L]`
///   上它会把唯一的行也撑开（`H: 1 -> 1 + 2p`），`out_h` 变成 `2p + 1`。所以补齐
///   必须在 `L` 轴上单独做。
/// - `pad` 只补边不补零通道，它的反向是纯裁剪，与卷积的反向叠起来正好是「被补
///   的那些位置没有梯度」——这正是 1-D 卷积的语义。
///
/// `dilation` / `groups` 不支持：`conv2d` 也没有，补一个 `conv1d` 专用的版本会
/// 让两个卷积在同一份文档里回答不同的问题。
pub fn conv1d(
  input : @tensor.Tensor,
  weight : @tensor.Tensor,
  bias : @tensor.Tensor?,
  stride~ : Int32 = 1,
  padding~ : Int32 = 0,
) -> @tensor.Tensor raise @core.TorchError {
  if input.rank() != 3 || weight.rank() != 3 {
    raise @core.InvalidArgument("conv1d expects 3-D input and weight")
  }
  if stride <= 0 {
    raise @core.InvalidArgument("conv1d stride must be positive")
  }
  if padding < 0 {
    raise @core.InvalidArgument("conv1d padding must not be negative")
  }
  let n = input.shape[0]
  let c = input.shape[1]
  let l = input.shape[2]
  let o = weight.shape[0]
  let c2 = weight.shape[1]
  let k = weight.shape[2]
  if c != c2 {
    raise @core.ShapeMismatch("conv1d channel mismatch: \{c} vs \{c2}")
  }
  // Same arithmetic order as `conv2d`: the kernel check happens in `Int64`
  // *before* the division, so a kernel that overhangs by less than `stride`
  // cannot truncate to one output and read past the padded input.
  let padded = l.to_int64() + 2L * padding.to_int64()
  if k.to_int64() > padded {
    raise @core.InvalidArgument("conv1d kernel larger than padded input")
  }
  let padded_input = if padding == 0 {
    input
  } else {
    // `pad` takes pairs from the last axis backwards, so one pair pads `L`.
    pad(input, [padding, padding])
  }
  let x4 = padded_input.reshape([n, c, 1, padded_input.shape[2]])
  let w4 = weight.reshape([o, c, 1, k])
  let y4 = conv2d(x4, w4, bias, stride~, padding=0)
  y4.reshape([n, o, y4.shape[3]])
}

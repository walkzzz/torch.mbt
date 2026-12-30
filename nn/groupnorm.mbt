///|
/// Group normalization over `[N, C, H, W]` (`torch.nn.GroupNorm`).
///
/// Channels are split into `groups` contiguous slabs; each sample/slab pair is
/// normalised over all of its channels and spatial positions, then scaled and
/// shifted per channel. Unlike batch norm there is no running statistic, so
/// training and inference behave the same.
pub struct GroupNorm {
  groups : Int32
  channels : Int32
  gamma : @tensor.Tensor
  beta : @tensor.Tensor
  eps : Double
}

///|
pub fn GroupNorm::new(
  groups : Int32,
  channels : Int32,
  eps~ : Double = 1.0e-5,
) -> GroupNorm raise @core.TorchError {
  if groups < 1 {
    raise @core.InvalidArgument("GroupNorm needs at least one group")
  }
  if channels < 1 || channels % groups != 0 {
    raise @core.InvalidArgument(
      "GroupNorm needs channels \{channels} divisible by groups \{groups}",
    )
  }
  // 与 `LayerNorm` 同一条：`eps` 进 `sqrt(variance + eps)`，负值与 NaN 都把整层
  // 输出写成 NaN，`+inf` 则把整层除成 0（输出有限、看着正常）。正向写法
  // `!(eps >= 0.0 && eps < inf)` 才三档一起挡；`eps = 0.0` 仍合法。
  if !(eps >= 0.0 && eps < 1.0 / 0.0) {
    raise @core.InvalidArgument(
      "GroupNorm epsilon must be finite and non-negative, got \{eps}",
    )
  }
  {
    groups,
    channels,
    gamma: @tensor.ones([channels], requires_grad=true),
    beta: @tensor.zeros([channels], requires_grad=true),
    eps,
  }
}

///|
pub fn GroupNorm::apply(
  self : GroupNorm,
  x : @tensor.Tensor,
) -> @tensor.Tensor raise @core.TorchError {
  if x.rank() != 4 {
    raise @core.InvalidArgument(
      "GroupNorm expects an [N, C, H, W] input, got \{@core.shape_to_str(x.shape)}",
    )
  }
  if x.shape[1] != self.channels {
    raise @core.ShapeMismatch(
      "GroupNorm was built for \{self.channels} channels, got \{x.shape[1]}",
    )
  }
  let batch = x.shape[0]
  let height = x.shape[2]
  let width = x.shape[3]
  let per_group = self.channels / self.groups
  let slab = per_group * height * width
  // [N, C, H, W] -> [N, G, per_group * H * W]
  let flat = x.reshape([batch, self.groups, slab])
  let mean = @ops.mean_dim(flat, 2, keepdim=true)
  let centered = @ops.sub(flat, mean)
  let variance = @ops.mean_dim(@ops.mul(centered, centered), 2, keepdim=true)
  let denom = @ops.sqrt(@ops.add_scalar(variance, self.eps))
  let normalized = @ops.div(centered, denom)
  let restored = normalized.reshape([batch, self.channels, height, width])
  let scale = self.gamma.reshape([1, self.channels, 1, 1])
  let shift = self.beta.reshape([1, self.channels, 1, 1])
  @ops.add(@ops.mul(restored, scale), shift)
}

///|
pub impl Module for GroupNorm with fn forward(self, x) {
  self.apply(x)
}

///|
pub impl Module for GroupNorm with fn parameters(self) {
  [self.gamma, self.beta]
}

///|
pub impl Module for GroupNorm with fn set_training(self, flag) {
  ignore(self)
  ignore(flag)
}

///|
pub impl Module for GroupNorm with fn name(self) {
  "GroupNorm(g=\{self.groups}, c=\{self.channels})"
}

///|
pub impl Module for GroupNorm with fn parameter_names(self) {
  ignore(self)
  ["weight", "bias"]
}

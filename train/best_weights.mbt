///|
/// Keeps the parameter values that achieved the best loss so far.
///
/// Stopping early is only half the job: the loop usually ends on a *worse* epoch
/// than the best one it saw, so a run that stops and keeps its last weights hands
/// back a model it already knows is inferior. `BestWeights` snapshots the
/// parameters whenever the loss improves and can put them back, which is the
/// piece that makes early stopping actually recover the best model.
///
/// The snapshot is a flat copy of the tensor data, taken on the caller's side of
/// the step boundary. Restoring checks the parameter shapes first, because a
/// snapshot taken from a different model would otherwise be written into
/// whatever memory happens to line up; the count of values is not enough to say
/// the same thing, since `[2, 3]` and `[3, 2]` hold the same six. The values go
/// back through `DType::cast_value`, so a snapshot may cross dtypes (`f32` in,
/// `f16` out) without leaving a number in a buffer that cannot represent it.
pub struct BestWeights {
  mut best_loss : Double
  mut best_epoch : Int32
  mut seen : Int32
  mut have_best : Bool
  mut values : Array[Double]
  mut shapes : Array[Array[Int32]]
}

///|
/// Whether two shapes are the same list of dimensions, element by element.
fn same_dims(a : Array[Int32], b : Array[Int32]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i in 0..<a.length() {
    if a[i] != b[i] {
      return false
    }
  }
  true
}

///|
/// A private copy of a shape, so a snapshot does not share an array the caller
/// could still mutate through `Tensor::shape`.
fn copy_shape(shape : Array[Int32]) -> Array[Int32] {
  let out : Array[Int32] = []
  for d in shape {
    out.push(d)
  }
  out
}

///|
pub fn BestWeights::new() -> BestWeights {
  {
    best_loss: 0.0,
    best_epoch: -1,
    seen: 0,
    have_best: false,
    values: [],
    shapes: [],
  }
}

///|
/// Offers one epoch's loss together with the parameters it belongs to, and
/// reports whether this epoch became the new best.
pub fn BestWeights::update(
  self : BestWeights,
  loss : Double,
  params : Array[@tensor.Tensor],
) -> Bool {
  self.seen = self.seen + 1
  if self.have_best && loss >= self.best_loss {
    return false
  }
  let values : Array[Double] = []
  let shapes : Array[Array[Int32]] = []
  for p in params {
    shapes.push(copy_shape(p.shape))
    for v in p.data {
      values.push(v)
    }
  }
  self.best_loss = loss
  self.best_epoch = self.seen - 1
  self.have_best = true
  self.values = values
  self.shapes = shapes
  true
}

///|
/// Writes the best snapshot back into the live parameters.
///
/// Refuses unless the parameters have exactly the shapes the snapshot was taken
/// from; a snapshot taken from a `[2, 3]` weight is not a `[3, 2]` weight with
/// the values in another order, it is a different model. Values are cast to each
/// parameter's own dtype on the way in.
pub fn BestWeights::restore(
  self : BestWeights,
  params : Array[@tensor.Tensor],
) -> Unit raise @core.TorchError {
  if !self.have_best {
    raise @core.InvalidArgument(
      "BestWeights::restore called before any loss was recorded",
    )
  }
  if params.length() != self.shapes.length() {
    raise @core.InvalidArgument(
      "best snapshot covers \{self.shapes.length()} tensors but \{params.length()} were given",
    )
  }
  for i, p in params {
    if !same_dims(p.shape, self.shapes[i]) {
      raise @core.InvalidArgument(
        "best snapshot tensor \{i} is \{@core.shape_to_str(self.shapes[i])} but the parameter is \{@core.shape_to_str(p.shape)}",
      )
    }
  }
  let mut at = 0
  for p in params {
    for j in 0..<p.numel() {
      p.data[j] = p.dtype.cast_value(self.values[at])
      at = at + 1
    }
  }
}

///|
pub fn BestWeights::best_loss(self : BestWeights) -> Double {
  self.best_loss
}

///|
/// Zero-based index of the epoch that produced the best loss, or `-1` before the
/// first update.
pub fn BestWeights::best_epoch(self : BestWeights) -> Int32 {
  self.best_epoch
}

///|
pub fn BestWeights::seen(self : BestWeights) -> Int32 {
  self.seen
}

///|
pub fn BestWeights::have_best(self : BestWeights) -> Bool {
  self.have_best
}

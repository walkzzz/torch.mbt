///|
/// Vendor-neutral operator set understood by every backend.
///
/// The IR deliberately contains no vendor-private operator: backends translate
/// these primitives into their own kernels during lowering.
///
/// `Stack` is binary on purpose: an n-way stack lowers to a tree of two-input
/// nodes, which keeps `arity` a constant and every backend's operand handling
/// uniform.
#derive(Eq)
pub(all) enum OpKind {
  Add
  Sub
  Mul
  Div
  Neg
  MatMul
  Relu
  Sigmoid
  Tanh
  Softmax
  Sum
  Max
  Min
  ArgMax
  DimMean
  DimSum
  Reshape
  Transpose
  Conv2d
  MaxPool2d
  LayerNorm
  BatchNorm
  Linear
  CrossEntropy
  Embedding
  Clamp
  Permute
  Narrow
  Stack
  AvgPool2d
  Silu
  Pad
  Concat
  TopK
  Select
  Sdpa
  TopKIndex
  Einsum
  Gather
  TakeRows
  Exp
  Log
  Abs
  Sqrt
  MaskedFill
  Repeat
  Gelu
  LeakyRelu
  LogSoftmax
  Tril
  IndexAdd
  IndexSelect
  Sort
  Argsort
  EqualMask
  Less
  Greater
  LessEqual
  GreaterEqual
  Cumsum
  OneHot
}

///|
pub fn OpKind::to_str(self : OpKind) -> String {
  match self {
    Add => "add"
    Sub => "sub"
    Mul => "mul"
    Div => "div"
    Neg => "neg"
    MatMul => "matmul"
    Relu => "relu"
    Sigmoid => "sigmoid"
    Tanh => "tanh"
    Softmax => "softmax"
    Sum => "reduce_sum"
    Max => "reduce_max"
    Min => "reduce_min"
    ArgMax => "argmax"
    DimMean => "reduce_mean"
    DimSum => "reduce_sum_dim"
    Reshape => "reshape"
    Transpose => "transpose"
    Conv2d => "conv2d"
    MaxPool2d => "max_pool2d"
    LayerNorm => "layer_norm"
    BatchNorm => "batch_norm"
    Linear => "linear"
    CrossEntropy => "cross_entropy"
    Embedding => "embedding"
    Clamp => "clamp"
    Permute => "permute"
    Narrow => "narrow"
    Stack => "stack"
    AvgPool2d => "avg_pool2d"
    Silu => "silu"
    Concat => "concat"
    Pad => "pad"
    TopK => "topk"
    Select => "select"
    Sdpa => "scaled_dot_product_attention"
    TopKIndex => "topk_indices"
    Einsum => "einsum"
    Gather => "gather"
    TakeRows => "take_rows"
    Exp => "exp"
    Log => "log"
    Abs => "abs"
    Sqrt => "sqrt"
    MaskedFill => "masked_fill"
    Repeat => "repeat"
    Gelu => "gelu"
    LeakyRelu => "leaky_relu"
    LogSoftmax => "log_softmax"
    Tril => "tril"
    IndexAdd => "index_add"
    IndexSelect => "index_select"
    Sort => "sort"
    Argsort => "argsort"
    EqualMask => "equal_mask"
    Less => "less"
    Greater => "greater"
    LessEqual => "less_equal"
    GreaterEqual => "greater_equal"
    Cumsum => "cumsum"
    OneHot => "one_hot"
  }
}

///|
/// Number of tensor operands consumed by the operator.
pub fn OpKind::arity(self : OpKind) -> Int32 {
  match self {
    Add
    | Sub
    | Mul
    | Div
    | MatMul
    | CrossEntropy
    | Embedding
    | Stack
    | Concat
    | Einsum
    | Gather
    | TakeRows
    | IndexSelect
    | MaskedFill
    | EqualMask
    | Less
    | Greater
    | LessEqual
    | GreaterEqual => 2
    Neg
    | Relu
    | Sigmoid
    | Tanh
    | Softmax
    | Sum
    | Max
    | Min
    | ArgMax
    | DimMean
    | DimSum
    | Reshape
    | Transpose
    | MaxPool2d
    | Clamp
    | Permute
    | Narrow
    | AvgPool2d
    | Silu
    | Pad
    | TopK
    | TopKIndex
    | Exp
    | Log
    | Abs
    | Sqrt
    | Repeat
    | Gelu
    | LeakyRelu
    | LogSoftmax
    | Tril
    | Sort
    | Argsort
    | Cumsum
    | OneHot => 1
    Conv2d | BatchNorm | Linear | LayerNorm | Select | Sdpa | IndexAdd => 3
  }
}

///|
/// True when the operator is defined element by element and is cheap to fuse.
pub fn OpKind::is_elementwise(self : OpKind) -> Bool {
  match self {
    Add
    | Sub
    | Mul
    | Div
    | Neg
    | Relu
    | Sigmoid
    | Tanh
    | Clamp
    | Silu
    | Exp
    | Log
    | Abs
    | Sqrt
    | MaskedFill
    | Gelu
    | LeakyRelu
    | EqualMask
    | Less
    | Greater
    | LessEqual
    | GreaterEqual
    | Select => true
    _ => false
  }
}

///|
/// True when the operator is compute heavy and worth offloading to an accelerator.
pub fn OpKind::is_compute_heavy(self : OpKind) -> Bool {
  match self {
    MatMul | Conv2d | Linear | Sdpa => true
    _ => false
  }
}

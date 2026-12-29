///|
/// S166：三个「op 分类」函数的契约。
///
/// `OpKind` 上有四个分类函数——`to_str` / `parse` / `arity` / `is_elementwise` /
/// `is_compute_heavy`——它们是同一张表的不同投影，却各写各的 `match`。
/// `moon coverage analyze` 显示 `is_elementwise` 的两行**从来没被执行过**：
/// 它是一个 `pub` 函数，零调用、零测试。分类错了不会有人发现，直到某个下游
/// 拿它做融合或切分决定。
///
/// 这里不测「集合里有哪些 op」（那只是把同一张表抄第二遍），测三条**定义级**判据：
///
/// 1. `parse ∘ to_str` 是恒等：41 个 op 全部往返一次，字符串必须逐字相同。
///    `to_str` 里有 `Sum => "reduce_sum"` 这种不对齐词形的别名，手写 match 极易漏一项，
///    漏掉的表现不是报错而是 `parse` 抛 `unknown op`——图反序列化在运行时才炸。
/// 2. `is_elementwise` 为真的 op，`infer_shape` 必须把输出形状算成**广播后的输入形状**：
///    rank 不变、不 reduce、不扩张。这正是 elementwise 的定义。
///    若哪天有人把一个归约 op 标进这个集合，第 2 条会立刻红。
/// 3. `is_elementwise` 与 `is_compute_heavy` 互斥：一个 op 不可能既逐元素又计算密集。
test "s166 op kind tables agree with each other" {
  let all : Array[OpKind] = [
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    MatMul,
    Relu,
    Sigmoid,
    Tanh,
    Softmax,
    Sum,
    Max,
    Min,
    ArgMax,
    DimMean,
    DimSum,
    Reshape,
    Transpose,
    Conv2d,
    MaxPool2d,
    LayerNorm,
    BatchNorm,
    Linear,
    CrossEntropy,
    Embedding,
    Clamp,
    Permute,
    Narrow,
    Stack,
    AvgPool2d,
    Silu,
    Pad,
    Concat,
    TopK,
    Select,
    Sdpa,
    TopKIndex,
    Einsum,
    Gather,
    TakeRows,
    Exp,
    Log,
    Abs,
    Sqrt,
    MaskedFill,
    Repeat,
    Gelu,
    LeakyRelu,
    LogSoftmax,
    Tril,
    IndexAdd,
  ]
  // 判据 1：parse ∘ to_str 是恒等。用字符串比而不是值比，避免给枚举加 derive。
  for op in all {
    let name = op.to_str()
    let back = OpKind::parse(name)
    assert_eq(back.to_str(), name)
  }
  // 判据 1 的反面：未登记的名字必须被拒，而不是静默落成某个默认 op。
  let rejected = try {
    OpKind::parse("definitely_not_an_op") |> ignore
    false
  } catch {
    @core.InvalidArgument(_) => true
    _ => false
  }
  assert_true(rejected)
  // 判据 2：elementwise 的输出形状 = 广播后的输入形状。
  // 用 [2, 3] 与 [1, 3] 这对可广播形状：若误判，输出要么被 reduce 成 [3] 或 [2]，
  // 要么被扩成更高 rank。
  let a : Array[Int32] = [2, 3]
  let b : Array[Int32] = [1, 3]
  let elementwise : Array[OpKind] = []
  for op in all {
    if op.is_elementwise() {
      elementwise.push(op)
    }
  }
  // 集合本身不能是空的，否则下面的循环什么都没验。
  assert_true(elementwise.length() > 0)
  for op in elementwise {
    let arity = op.arity()
    let inputs : Array[Array[Int32]] = []
    for i in 0..<arity {
      inputs.push(if i == 0 { a } else { b })
    }
    let out = op.infer_shape(inputs, [])
    assert_eq(out, a)
  }
  // 判据 3：两个分类互斥。
  for op in all {
    assert_false(op.is_elementwise() && op.is_compute_heavy())
  }
  // 判据 4：arity 与 infer_shape 的入参个数检查一致——给少一个必须被拒。
  for op in all {
    let arity = op.arity()
    if arity > 0 {
      let short : Array[Array[Int32]] = []
      for _ in 0..<(arity - 1) {
        short.push(a)
      }
      let rejected_short = try {
        op.infer_shape(short, []) |> ignore
        false
      } catch {
        @core.InvalidArgument(_) => true
        _ => false
      }
      assert_true(rejected_short)
    }
  }
}

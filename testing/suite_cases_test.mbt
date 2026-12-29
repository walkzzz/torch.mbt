///|
/// MTorch 的 mtest 表驱动用例（28 条）。
///
/// 与主模块内建 `test` 块的分工：
/// - 内建块守单点契约（某个函数给出某个值），已有一千多例；
/// - 本套件用 mtest 的「表 → 逐行一条用例」形态守跨入口的性质：
///   逐元素算子的数据表、conv2d 的 (stride, padding, kernel) 组合表、
///   三个优化器在同一回归问题上的下降表。
///
/// 全部只走公开 API（@tensor / @ops / @nn / @optim / @core），不碰内部实现，
/// 库侧重构不会让这套测试失效（只会在行为变化时失败）。

///|
fn check(cond : Bool, message : String) -> Unit raise {
  if !cond {
    fail(message)
  }
}

///|
fn near(
  actual : Double,
  want : Double,
  tol : Double,
  label : String,
) -> Unit raise {
  if (actual - want).abs() > tol {
    fail("\{label}: got \{actual}, want \{want} (tol \{tol})")
  }
}

///|
/// 逐元素二元算子表：`(op, a, b, want)`，每个算子一行一条 mtest 用例。
fn register_elementwise_binary(registry : @mtest.TestRegistry) -> Unit {
  let rows : Array[(String, Array[Double], Array[Double], Array[Double])] = [
    (
      "add",
      [1.0, 2.0, 3.0, 4.0],
      [10.0, 20.0, 30.0, 40.0],
      [11.0, 22.0, 33.0, 44.0],
    ),
    ("add-neg", [-1.0, 0.5], [1.0, -0.5], [0.0, 0.0]),
    ("sub", [5.0, 7.0, -2.0], [2.0, 3.0, -5.0], [3.0, 4.0, 3.0]),
    ("mul", [2.0, 3.0, -4.0], [4.0, 5.0, 0.5], [8.0, 15.0, -2.0]),
    ("div", [8.0, 4.0, -9.0], [2.0, 2.0, 3.0], [4.0, 2.0, -3.0]),
  ]
  for row in rows {
    let op_name = row.0
    let a = row.1
    let b = row.2
    let want = row.3
    registry.add_case(
      @mtest.CaseMeta::new("ops/elementwise/" + op_name)
      .with_suite("ops")
      .with_tags(["table", "elementwise"]),
      () => {
        let ta = @tensor.Tensor::from_data(a, [a.length()])
        let tb = @tensor.Tensor::from_data(b, [b.length()])
        let out = if op_name == "add" || op_name == "add-neg" {
          @ops.add(ta, tb)
        } else if op_name == "sub" {
          @ops.sub(ta, tb)
        } else if op_name == "mul" {
          @ops.mul(ta, tb)
        } else {
          @ops.div(ta, tb)
        }
        @mtest.assert_shape_eq(out.shape, ta.shape)
        @mtest.assert_close_array(out.data, want, rel=1.0e-6, abs=1.0e-9)
      },
    )
  }
}

///|
/// 逐元素一元算子表：`(op, x, want)`。浮点超越函数的期望值取 9 位有效数字，
/// 容差 1e-5 对应 f32 存储的精度量级。
fn register_elementwise_unary(registry : @mtest.TestRegistry) -> Unit {
  let rows : Array[(String, Array[Double], Array[Double])] = [
    ("abs", [-2.0, 0.0, 3.0], [2.0, 0.0, 3.0]),
    ("neg", [-2.0, 0.0, 3.0], [2.0, 0.0, -3.0]),
    ("exp", [0.0, 1.0], [1.0, 2.718281828]),
    ("log", [1.0, 2.718281828], [0.0, 1.0]),
    ("sqrt", [4.0, 9.0], [2.0, 3.0]),
    ("tanh", [0.0, -1.0], [0.0, -0.761594156]),
    ("sigmoid", [0.0, 1.0], [0.5, 0.731058579]),
    ("relu", [-1.0, 0.0, 2.5], [0.0, 0.0, 2.5]),
  ]
  for row in rows {
    let op_name = row.0
    let x = row.1
    let want = row.2
    registry.add_case(
      @mtest.CaseMeta::new("ops/elementwise/" + op_name)
      .with_suite("ops")
      .with_tags(["table", "elementwise"]),
      () => {
        let tx = @tensor.Tensor::from_data(x, [x.length()])
        let out = if op_name == "abs" {
          @ops.abs(tx)
        } else if op_name == "neg" {
          @ops.neg(tx)
        } else if op_name == "exp" {
          @ops.exp(tx)
        } else if op_name == "log" {
          @ops.log(tx)
        } else if op_name == "sqrt" {
          @ops.sqrt(tx)
        } else if op_name == "tanh" {
          @ops.tanh(tx)
        } else if op_name == "sigmoid" {
          @ops.sigmoid(tx)
        } else {
          @ops.relu(tx)
        }
        @mtest.assert_shape_eq(out.shape, tx.shape)
        @mtest.assert_close_array(out.data, want, rel=1.0e-5, abs=1.0e-5)
      },
    )
  }
}

///|
fn register_matmul(registry : @mtest.TestRegistry) -> Unit {
  registry.add_case(
    @mtest.CaseMeta::new("ops/matmul-hand-computed")
    .with_suite("ops")
    .with_tags(["contract"]),
    () => {
      let a = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
      let b = @tensor.Tensor::from_data([5.0, 6.0, 7.0, 8.0], [2, 2])
      let eye = @tensor.eye(2)
      @mtest.assert_close_array(
        @ops.matmul(a, eye).data,
        a.data,
        rel=1.0e-9,
        abs=1.0e-9,
      )
      let y = @ops.matmul(a, b)
      @mtest.assert_shape_eq(y.shape, [2, 2])
      @mtest.assert_close_array(
        y.data,
        [19.0, 22.0, 43.0, 50.0],
        rel=1.0e-9,
        abs=1.0e-9,
      )
    },
  )
}

///|
/// conv2d 组合表：`(label, x, x_shape, w, w_shape, stride, padding, want, want_shape)`。
/// 三行分别是 1x1 核、带 padding 的 2x2 核、stride=2 的 2x2 核 —— 覆盖三种索引边界。
fn register_conv2d_table(registry : @mtest.TestRegistry) -> Unit {
  let rows : Array[
    (
      String,
      Array[Double],
      Array[Int32],
      Array[Double],
      Array[Int32],
      Int32,
      Int32,
      Array[Double],
      Array[Int32],
    ),
  ] = [
    (
      "1x1-kernel",
      [1.0, 2.0, 3.0, 4.0],
      [1, 1, 2, 2],
      [2.0],
      [1, 1, 1, 1],
      1,
      0,
      [2.0, 4.0, 6.0, 8.0],
      [1, 1, 2, 2],
    ),
    (
      "pad1-2x2-ones",
      [1.0, 2.0, 3.0, 4.0],
      [1, 1, 2, 2],
      [1.0, 1.0, 1.0, 1.0],
      [1, 1, 2, 2],
      1,
      1,
      [1.0, 3.0, 2.0, 4.0, 10.0, 6.0, 3.0, 7.0, 4.0],
      [1, 1, 3, 3],
    ),
    (
      "stride2-2x2-ones",
      [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
        15.0, 16.0,
      ],
      [1, 1, 4, 4],
      [1.0, 1.0, 1.0, 1.0],
      [1, 1, 2, 2],
      2,
      0,
      [14.0, 22.0, 46.0, 54.0],
      [1, 1, 2, 2],
    ),
  ]
  for row in rows {
    let label = row.0
    let x = row.1
    let x_shape = row.2
    let w = row.3
    let w_shape = row.4
    let stride = row.5
    let padding = row.6
    let want = row.7
    let want_shape = row.8
    registry.add_case(
      @mtest.CaseMeta::new("ops/conv2d/" + label)
      .with_suite("ops")
      .with_tags(["table", "conv2d"]),
      () => {
        let tx = @tensor.Tensor::from_data(x, x_shape)
        let tw = @tensor.Tensor::from_data(w, w_shape)
        let y = @ops.conv2d(tx, tw, None, stride~, padding~)
        @mtest.assert_shape_eq(y.shape, want_shape)
        @mtest.assert_close_array(y.data, want, rel=1.0e-6, abs=1.0e-9)
      },
    )
  }
}

///|
fn register_reductions(registry : @mtest.TestRegistry) -> Unit {
  registry.add_case(
    @mtest.CaseMeta::new("ops/reductions-hand-computed")
    .with_suite("ops")
    .with_tags(["contract"]),
    () => {
      let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
      @mtest.assert_close_array(
        @ops.sum(x).data,
        [10.0],
        rel=1.0e-9,
        abs=1.0e-9,
      )
      @mtest.assert_close_array(
        @ops.mean(x).data,
        [2.5],
        rel=1.0e-9,
        abs=1.0e-9,
      )
      @mtest.assert_close_array(@ops.max(x).data, [4.0], rel=1.0e-9, abs=1.0e-9)
      let idx = @ops.argmax(x)
      check(idx.dtype == @core.I32, "argmax 的结果 dtype 必须是 I32")
      @mtest.assert_close_array(idx.data, [3.0], rel=1.0e-9, abs=1.0e-9)
    },
  )
}

///|
fn register_softmax(registry : @mtest.TestRegistry) -> Unit {
  registry.add_case(
    @mtest.CaseMeta::new("ops/softmax-rows-sum-to-one")
    .with_suite("ops")
    .with_tags(["property", "normalization"]),
    () => {
      // 第一行严格递增 → 概率严格递增；第二行全相等 → 均匀分布 1/3。
      let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0, 0.0, 0.0, 0.0], [2, 3])
      let y = @ops.softmax(x, dim=-1)
      @mtest.assert_shape_eq(y.shape, [2, 3])
      near(y.data[0] + y.data[1] + y.data[2], 1.0, 1.0e-5, "row0 sum")
      near(y.data[3] + y.data[4] + y.data[5], 1.0, 1.0e-5, "row1 sum")
      check(
        y.data[0] < y.data[1] && y.data[1] < y.data[2],
        "递增输入必须给出递增概率",
      )
      for i in 3..<6 {
        near(y.data[i], 1.0 / 3.0, 1.0e-5, "uniform row")
      }
    },
  )
}

///|
fn register_norms(registry : @mtest.TestRegistry) -> Unit {
  registry.add_case(
    @mtest.CaseMeta::new("ops/layer_norm-zero-mean-unit-var")
    .with_suite("ops")
    .with_tags(["property", "normalization"]),
    () => {
      let x = @tensor.Tensor::from_data(
        [1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0],
        [2, 4],
      )
      let gamma = @tensor.ones([4])
      let beta = @tensor.zeros([4])
      let y = @ops.layer_norm(x, gamma, beta, eps=0.0)
      @mtest.assert_shape_eq(y.shape, [2, 4])
      // 两行都是 [-1.5, -0.5, 0.5, 1.5] / sqrt(1.25)。
      let want = [-1.341640786, -0.447213595, 0.447213595, 1.341640786]
      @mtest.assert_close_array(y.data, want + want, rel=1.0e-5, abs=1.0e-5)
    },
  )
  registry.add_case(
    @mtest.CaseMeta::new("ops/batch_norm-affine-and-beta")
    .with_suite("ops")
    .with_tags(["contract", "normalization"]),
    () => {
      let x = @tensor.Tensor::from_data([1.0, 2.0, 6.0, 0.0, -4.0, -2.0], [
        1, 2, 3, 1,
      ])
      let gamma = @tensor.Tensor::from_data([2.0, -0.5], [2])
      let beta = @tensor.Tensor::from_data([0.5, 1.25], [2])
      let y = @ops.batch_norm(x, gamma, beta, eps=0.0)
      let want = [-1.3516402, -0.4258201, 3.2774603, 0.6376276, 1.8623724, 1.25]
      @mtest.assert_shape_eq(y.shape, [1, 2, 3, 1])
      @mtest.assert_close_array(y.data, want, rel=1.0e-5, abs=1.0e-5)
    },
  )
}

///|
fn register_autograd(registry : @mtest.TestRegistry) -> Unit {
  registry.add_case(
    @mtest.CaseMeta::new("autograd/linear-backward-by-hand")
    .with_suite("autograd")
    .with_tags(["contract", "grad"]),
    () => {
      // y = x @ w, loss = sum(y)；x = [1, 2]，w = [[2, 3], [4, 5]]。
      // y = [1*2 + 2*4, 1*3 + 2*5] = [10, 13]；
      // dL/dx = [w00 + w01, w10 + w11] = [2 + 3, 4 + 5] = [5, 9]；
      // dL/dw = x^T @ ones = [[1, 1], [2, 2]]。
      let x = @tensor.Tensor::from_data([1.0, 2.0], [1, 2], requires_grad=true)
      let w = @tensor.Tensor::from_data(
        [2.0, 3.0, 4.0, 5.0],
        [2, 2],
        requires_grad=true,
      )
      let y = @ops.matmul(x, w)
      @mtest.assert_close_array(y.data, [10.0, 13.0], rel=1.0e-9, abs=1.0e-9)
      let loss = @ops.sum(y)
      loss.backward()
      @mtest.assert_close_array(
        x.grad.unwrap(),
        [5.0, 9.0],
        rel=1.0e-9,
        abs=1.0e-9,
      )
      @mtest.assert_close_array(
        w.grad.unwrap(),
        [1.0, 1.0, 2.0, 2.0],
        rel=1.0e-9,
        abs=1.0e-9,
      )
    },
  )
  registry.add_case(
    @mtest.CaseMeta::new("autograd/leaf-grad-accumulates")
    .with_suite("autograd")
    .with_tags(["property", "grad"]),
    () => {
      // 两张图各做一次 backward：叶子梯度必须相加（d sum(x^2)/dx = 2x，x = [1, 2]）。
      let x = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
      @ops.sum(@ops.mul(x, x)).backward()
      @mtest.assert_close_array(
        x.grad.unwrap(),
        [2.0, 4.0],
        rel=1.0e-6,
        abs=1.0e-6,
      )
      @ops.sum(@ops.mul(x, x)).backward()
      @mtest.assert_close_array(
        x.grad.unwrap(),
        [4.0, 8.0],
        rel=1.0e-6,
        abs=1.0e-6,
      )
    },
  )
  registry.add_case(
    @mtest.CaseMeta::new("autograd/no-grad-blocks-recording")
    .with_suite("autograd")
    .with_tags(["contract", "grad"]),
    () => {
      let x = @tensor.Tensor::from_data([1.0, 2.0], [2], requires_grad=true)
      let quiet = @core.no_grad(() => {
        check(
          !@core.is_grad_enabled(),
          "no_grad 闭包内 is_grad_enabled 必须为 false",
        )
        @ops.mul(x, x)
      })
      check(
        !quiet.requires_grad,
        "no_grad 下算出的张量不得带 requires_grad",
      )
      @mtest.assert_close_array(quiet.data, [1.0, 4.0], rel=1.0e-9, abs=1.0e-9)
      check(
        @core.is_grad_enabled(),
        "no_grad 闭包返回后必须恢复梯度模式",
      )
    },
  )
}

///|
fn register_nn(registry : @mtest.TestRegistry) -> Unit {
  registry.add_case(
    @mtest.CaseMeta::new("nn/linear-sequential-shapes")
    .with_suite("nn")
    .with_tags(["contract", "shape"]),
    () => {
      let layer = @nn.Linear::new(4, 3, seed=1)
      let x = @tensor.ones([2, 4])
      let y = layer.apply(x)
      @mtest.assert_shape_eq(y.shape, [2, 3])
      // 同一个 seed 两次构造必须给出同一层（确定性初始化）。
      let same = @nn.Linear::new(4, 3, seed=1).apply(x)
      @mtest.assert_close_array(same.data, y.data, rel=1.0e-9, abs=1.0e-9)
      let model = @nn.Sequential::new([
        @nn.Linear::new(4, 8, seed=1),
        @nn.ReLU::new(),
        @nn.Linear::new(8, 2, seed=2),
      ])
      check(
        model.params().length() == 4,
        "Sequential 应暴露 2 个权重 + 2 个偏置",
      )
      @mtest.assert_shape_eq(model.apply(x).shape, [2, 2])
      let ln = @nn.LayerNorm::new(4)
      @mtest.assert_shape_eq(ln.apply(x).shape, [2, 4])
      let sm : &@nn.Module = @nn.SoftmaxLayer::new()
      @mtest.assert_shape_eq(sm.forward(@tensor.randn([2, 3], seed=7)).shape, [
        2, 3,
      ])
    },
  )
}

///|
/// 优化器下降表：SGD / Adam / AdamW 在同一回归问题（w * x ≈ [2, 4, 6]，x = [1, 2, 3]，
/// 从 w = 0 出发）上各跑 200 步，损失必须严格下降且落到 1e-4 以下。
///
/// AdamW 显式取 `weight_decay=0.0`：它默认的退耦权重衰减会把 w 持续拉向 0，
/// 破坏「w = [2, 2, 2] 是精确极小点」这个判据；这里测的是下降能力不是正则项。
fn register_optim_table(registry : @mtest.TestRegistry) -> Unit {
  for name in ["sgd", "adam", "adamw"] {
    registry.add_case(
      @mtest.CaseMeta::new("optim/descent/" + name)
      .with_suite("optim")
      .with_tags(["table", "training"]),
      () => {
        let param = @tensor.full([3], 0.0, requires_grad=true)
        let x = @tensor.Tensor::from_data([1.0, 2.0, 3.0], [3])
        let target = @tensor.Tensor::from_data([2.0, 4.0, 6.0], [3])
        let opt : &@optim.Optimizer = if name == "sgd" {
          (@optim.SGD::new([param], 0.2) : &@optim.Optimizer)
        } else if name == "adam" {
          (@optim.Adam::new([param], lr=0.2) : &@optim.Optimizer)
        } else {
          (@optim.adamw([param], lr=0.2, weight_decay=0.0) : &@optim.Optimizer)
        }
        let first = @ops.mse_loss(@ops.mul(param, x), target).data[0]
        for _ in 0..<200 {
          param.zero_grad()
          let loss = @ops.mse_loss(@ops.mul(param, x), target)
          loss.backward()
          opt.step()
        }
        let last = @ops.mse_loss(@ops.mul(param, x), target).data[0]
        check(
          last < first,
          "\{name}: loss 必须下降（\{first} -> \{last}）",
        )
        check(
          last < 1.0e-4,
          "\{name}: 200 步后 loss = \{last}，未降到 1e-4 以下",
        )
        for i in 0..<3 {
          near(
            param.data[i],
            target.data[i] / x.data[i],
            1.0e-2,
            "\{name} w[\{i}]",
          )
        }
      },
    )
  }
}

///|
/// 注册全部 28 条用例；`suite_test.mbt` 的 `moon test` 入口调用它。
pub fn register_torch_suite(
  registry : @mtest.TestRegistry,
  _fixtures : @mtest.FixtureRegistry,
) -> Unit {
  register_elementwise_binary(registry)
  register_elementwise_unary(registry)
  register_matmul(registry)
  register_conv2d_table(registry)
  register_reductions(registry)
  register_softmax(registry)
  register_norms(registry)
  register_autograd(registry)
  register_nn(registry)
  register_optim_table(registry)
}

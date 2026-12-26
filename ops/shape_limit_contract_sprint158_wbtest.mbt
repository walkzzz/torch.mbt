///|
/// S158：把「形状越限时 ops 一律给 `TorchError`、绝不 `PanicError`」做成回归矩阵。
///
/// 前四轮（0.1.310–0.1.313）修的都是同一件事的不同面孔：`Int32` 里算尺寸，
/// 算完直接进 `Array::make`。每次都是先在某个入口撞上 `PanicError` 才知道——
/// 因为**没有任何测试走过这些护栏**（它们在覆盖率报告里就是未覆盖行）。
///
/// 这个文件换一种写法：把一个越限输入依次喂给每个会「放大形状」的入口，
/// 要求每个都落在「正常返回」或「`TorchError`」两种结局里。
/// `PanicError` 会让整个测试进程退出，所以**这个文件能跑完本身就是断言**。
///
/// 每个入口另外检查返回值：若它选择「正常返回」，形状必须自洽（`numel` 不越限）。
/// 这条防的是「静默返回一个形状说四十亿、缓冲为空的张量」——`cat` 在 0.1.311
/// 之前就是这样。
fn outcome(f : () -> @tensor.Tensor raise) -> String {
  try {
    let t = f()
    // 正常返回时形状必须自洽：`numel()` 自己也会拒越限形状。
    let n = t.numel()
    if n < 0 {
      "returned a negative numel"
    } else if t.data.length() != n {
      "returned \{n} elements under a buffer of \{t.data.length()}"
    } else {
      "ok"
    }
  } catch {
    _ => "error"
  }
}

///|
test "s158 ops never panic on an over-limit shape" {
  // 每个都是「合法输入 + 离谱参数」：空张量的 `numel` 为 0，构造是免费的。
  let big_row = @tensor.zeros([1073741824, 0])
  let probe_broadcast = outcome(fn() raise {
    add(@tensor.zeros([1, 65536]), @tensor.zeros([65536, 1]))
  })
  let probe_pad = outcome(fn() raise {
    pad(@tensor.zeros([1, 1, 1]), [2147483647, 0, 0, 0])
  })
  let probe_pad_multi = outcome(fn() raise {
    pad(@tensor.zeros([1, 1, 1]), [32767, 32768, 32767, 32768])
  })
  let probe_cat = outcome(fn() raise {
    @tensor.cat([big_row, big_row, big_row, big_row])
  })
  let probe_concat = outcome(fn() raise { concat(big_row, big_row, dim=0) })
  let probe_conv = outcome(fn() raise {
    conv2d(
      @tensor.zeros([1, 1, 1, 1]),
      @tensor.zeros([1, 1, 1, 1]),
      None,
      padding=1073741823,
    )
  })
  let probe_conv_max = outcome(fn() raise {
    conv2d(
      @tensor.zeros([1, 1, 1, 1]),
      @tensor.zeros([1, 1, 1, 1]),
      None,
      padding=2147483647,
    )
  })
  let probe_stack = outcome(fn() raise {
    stack([@tensor.zeros([65536, 65536]), @tensor.zeros([65536, 65536])], dim=0)
  })
  // 「ok」与「error」都算合格；任何别的字符串说明它返回了一个不自洽的张量。
  for
    (name, r) in [
      ("broadcast", probe_broadcast),
      ("pad", probe_pad),
      ("pad_multi", probe_pad_multi),
      ("cat", probe_cat),
      ("concat", probe_concat),
      ("conv", probe_conv),
      ("conv_max", probe_conv_max),
      ("stack", probe_stack),
    ] {
    assert_true(
      "\{name}: \{r}" == "\{name}: ok" || "\{name}: \{r}" == "\{name}: error",
    )
  }
}

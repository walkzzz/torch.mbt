///|
/// S73: 梯度裁剪在它唯一该起作用的地方失灵。
///
/// 反向溢出时梯度里会出现 `inf`。此时全局范数是 `inf`，`max_norm / (inf + 1e-6)`
/// 是 `0`，于是 `inf * 0 = NaN`——而被缩放的同一个张量里**有限的元素也被一起抹成 0**
/// （`1.0 * 0 = 0`）。裁剪存在的理由是"把爆炸的一步救回来"，但它恰在爆炸时既没把范数
/// 压进 `max_norm`，又毁掉了同一批梯度里还好的部分。`clip_grad_norm_per_param` 更糟：
/// 它把这一项的范数按 `max_norm` 记账，于是返回值声称"已经裁到 1"，实际梯度全是 `NaN`。
///
/// 修法：非有限范数不是"很大的范数"，任何有限倍数都拉不回来，所以**不缩放、原样返回**
/// 实际范数，由调用方决定丢步、清零还是终止。`NaN` 梯度本来就原样穿过（`NaN > max_norm`
/// 为假），这条测试同时把这个对照钉住。
fn clip_param(values : Array[Double]) -> @tensor.Tensor raise @core.TorchError {
  let p = @tensor.Tensor::from_data(
    values,
    [values.length()],
    requires_grad=true,
  )
  match p.grad {
    Some(_) => ()
    None => {
      let loss = @ops.mul(p, p)
      loss.backward_with(@tensor.ones(loss.shape))
    }
  }
  p
}

///|
test "clip_grad_norm leaves an infinite gradient alone instead of NaN-ing the tensor" {
  let w = clip_param([1.0, 2.0])
  match w.grad {
    Some(g) => {
      g[0] = 1.0 / 0.0
      g[1] = 1.0
    }
    None => fail("gradient missing")
  }
  let norm = clip_grad_norm([w], 1.0)
  // 范数如实报告：inf 还是 inf，不谎称裁到了 1。
  assert_true(norm.is_inf())
  match w.grad {
    Some(g) => {
      // inf 原样留着（裁剪拉不回来），有限的那个元素不许被抹成 0。
      assert_true(g[0].is_inf())
      assert_true(g[1] == 1.0)
    }
    None => fail("gradient missing")
  }
}

///|
test "clip_grad_norm_per_param does not report a clip it did not perform" {
  let bad = clip_param([1.0, 2.0])
  match bad.grad {
    Some(g) => {
      g[0] = 1.0 / 0.0
      g[1] = 1.0
    }
    None => fail("gradient missing")
  }
  // 同一批里还有一个正常爆炸的参数：它必须照常被裁到 1，不能被邻居的 inf 带坏。
  let big = clip_param([3.0, 4.0])
  match big.grad {
    Some(g) => {
      g[0] = 6.0
      g[1] = 8.0
    }
    None => fail("gradient missing")
  }
  let reported = clip_grad_norm_per_param([bad, big], 1.0)
  // 两项各 1：非有限的那项按实际 inf 记账 → 合计 inf；谎报成 max_norm 会得到 sqrt(2)。
  assert_true(reported.is_inf())
  match bad.grad {
    Some(g) => {
      assert_true(g[0].is_inf())
      assert_true(g[1] == 1.0)
    }
    None => fail("gradient missing")
  }
  match big.grad {
    Some(g) => {
      // 6/8 的范数是 10，裁到 1 之后是 0.6/0.8。
      assert_true((g[0] - 0.6).abs() < 1.0e-6)
      assert_true((g[1] - 0.8).abs() < 1.0e-6)
    }
    None => fail("gradient missing")
  }
}

///|
test "a NaN gradient still passes through untouched, and the norm says so" {
  let w = clip_param([1.0, 2.0])
  match w.grad {
    Some(g) => {
      g[0] = 0.0 / 0.0
      g[1] = 1.0
    }
    None => fail("gradient missing")
  }
  let norm = clip_grad_norm([w], 1.0)
  assert_true(norm.is_nan())
  match w.grad {
    Some(g) => {
      assert_true(g[0].is_nan())
      assert_true(g[1] == 1.0)
    }
    None => fail("gradient missing")
  }
}

///|
/// 对照：能裁的照旧裁。这条不是新行为，而是把"非有限不动"与"有限照裁"钉在同一处，
/// 避免修完之后连正常路径也一起放过。
test "finite gradients are still clipped to the budget" {
  let w = clip_param([3.0, 4.0])
  match w.grad {
    Some(g) => {
      g[0] = 6.0
      g[1] = 8.0
    }
    None => fail("gradient missing")
  }
  let norm = clip_grad_norm([w], 1.0)
  assert_true(norm > 10.0 - 1.0e-6)
  match w.grad {
    Some(g) => {
      let mut total = 0.0
      for v in g {
        total = total + v * v
      }
      assert_true(total.sqrt() <= 1.0 + 1.0e-6)
      assert_true(g[0] > 0.0)
    }
    None => fail("gradient missing")
  }
}

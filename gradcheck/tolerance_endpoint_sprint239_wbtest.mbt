///|
/// S239: 容差预算的**等号那一侧**（`gradcheck/gradcheck.mbt:108`、
/// `gradcheck/module_check.mbt:47` 的 `<=`）。
///
/// ```text
/// ok = worst_abs <= atol + rtol * 1.0 || worst_rel <= rtol
/// ```
///
/// `<=` 改成 `<` 之后存活：既有用例都是「差远小于预算」（`atol=1e-3` 抓
/// `1e-6` 量级的差）或「差明显超出」（`atol=0` 读一个错的梯度），
/// `worst_abs` 恰好**等于**预算的那一格从没被构造过。
///
/// 这一格可以自校准地构造：先用 `atol = 0` 跑一次拿到 `max_abs_error`，
/// 再把同一个数当第二次的 `atol` —— 同一次计算、同一组位，等号两边精确相等。
/// 同时把 `rtol` 压到 `0`，让判据只剩绝对值这一支。

///|
test "the absolute budget includes its own endpoint (op-level check)" {
  let x = @tensor.Tensor::from_data([1.0, 2.0, -0.5], [3], requires_grad=true)
  let f = x => @ops.sum(@ops.mul(x, x))
  // 第一趟只测量，不判定。
  let probe = check(f, x, atol=0.0, rtol=0.0)
  let d = probe.max_abs_error
  assert_true(d > 0.0, msg="the numeric gradient matched bit for bit")
  assert_true(!probe.ok, msg="a zero budget must not pass a non-zero error")
  // 第二趟把测量值本身当预算：worst_abs == atol + 0 * 1.0 恰好成立。
  let at_endpoint = check(f, x, atol=d, rtol=0.0)
  assert_true(
    at_endpoint.max_abs_error == d,
    msg="the second run measured \{at_endpoint.max_abs_error}, first measured \{d}",
  )
  assert_true(at_endpoint.ok, msg="worst_abs == atol was refused by the budget")
  // 预算低一格就必须拒：这是等号另一侧的对照。
  let below = check(f, x, atol=d * 0.5, rtol=0.0)
  assert_true(!below.ok, msg="half the budget still passed")
}

///|
test "the absolute budget includes its own endpoint (module-level compare)" {
  // `compare_gradients` 是 module 级检查的判定核，直接喂两个数就能构造这一格：
  // 解析梯度 1.0、数值梯度 0.999，差值与预算用同一个表达式算出来。
  let d = 1.0 - 0.999
  let at_endpoint = compare_gradients([1.0], [0.999], d, 0.0)
  assert_true(
    at_endpoint.max_abs_error == d,
    msg="measured \{at_endpoint.max_abs_error}, budget \{d}",
  )
  assert_true(at_endpoint.ok, msg="worst_abs == atol was refused")
  let below = compare_gradients([1.0], [0.999], d * 0.5, 0.0)
  assert_true(!below.ok, msg="half the budget still passed")
  // 相对支路同理：worst_rel == rtol 的那一格也必须过。
  let rel = compare_gradients([1.0], [0.999], 0.0, d)
  assert_true(
    rel.max_rel_error == d,
    msg="measured rel \{rel.max_rel_error}, budget \{d}",
  )
  assert_true(rel.ok, msg="worst_rel == rtol was refused")
}

///|
/// S224：`transpose` 的越界守卫是一句四连判断
/// `a0 < 0 || a0 >= rank || a1 < 0 || a1 >= rank`，而两条既有用例分别试的是
/// **`a0 < 0`**（`-3` 在 rank 2 上归一成 `-1`）与 **`a1 >= rank`**（`transpose(0, 2)`）。
/// 两个轴共用同一句话，但各自只被验过一侧 —— 于是「第一个轴恰好等于 rank」这个格子
/// 从来没有被访问过。把 `a0 >= rank` 放宽成 `a0 > rank`，`transpose(2, 0)` 会直接拿
/// `shape[2]` 去写 `out_shape`，越界读成 PanicError，而报错面上它应该是一句
/// `InvalidArgument`。
///
/// 用例把四个格子逐一走一遍，并把两个轴的边界都钉在同一份判据上：无论越界发生在
/// 第一个轴还是第二个轴，报的都必须是同一句 `transpose dimension out of range`。
test "transpose 的两个轴各自都要在恰好等于 rank 处拒绝" {
  let m = Tensor::from_data([1.0, 2.0, 3.0, 4.0], [2, 2])
  let cases : Array[(Int32, Int32)] = [(2, 0), (0, 2), (2, 2)]
  for pair in cases {
    let (d0, d1) = pair
    let message = try {
      ignore(m.transpose(d0, d1))
      "no error"
    } catch {
      e => e.to_str()
    }
    if message != "InvalidArgument: transpose dimension out of range" {
      fail("transpose(\{d0}, \{d1}) 在 rank 2 上报的是 \{message}")
    }
  }
  // 负端同理：`-3` 归一成 `-1`、`-2` 归一成 `0`，只有后者合法。
  let ok = m.transpose(-2, -1)
  assert_eq(ok.shape, [2, 2])
  assert_eq(ok.data, [1.0, 3.0, 2.0, 4.0])
}

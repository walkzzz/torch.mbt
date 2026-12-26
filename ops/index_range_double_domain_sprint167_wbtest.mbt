///|
/// S167：索引的范围判据写在 `Double` 域，而不是 `to_int` 之后。
///
/// `gather` 与 `embedding_gather` 的索引存在 `Tensor` 里，也就是 `Double`。
/// 原来的写法是先 `raw.to_int()` 再判 `row < 0 || row >= limit`：
///
/// - `to_int` 不是检查型转换，它**饱和**：`2^32` 变成 `2147483647`，
///   `-1e10` 变成 `-2147483648`。判据因此测的是饱和器，不是用户给的索引。
///   这一版恰好还是拒了（饱和值落在范围外），所以没暴露成 panic——但正确性
///   寄存在一个没有任何文档承诺的转换行为上。
/// - 消息报的是转换后的值。用户写 `4294967296`，被告知「index 2147483647
///   outside [0, 3)」——一个他们从未写过的数字。`ops/embed_index_wbtest.mbt`
///   甚至把这个饱和值当契约钉住了。
///
/// 改成在 `Double` 域判：`raw < 0.0 || raw >= limit.to_double()`。
/// 判据只看用户的输入，消息原样回引，`inf` 也在这一步落网
/// （它的 `floor` 等于它自己，前一步的整数性检查拦不住它）。
test "s167 gather judges index range before the cast" {
  let t = @tensor.Tensor::from_data([0.0, 1.0, 2.0], [3])
  // 超出 Int32 的正索引：消息必须原样回引用户给的数，而不是饱和后的 2147483647。
  assert_eq(
    ops_guard_message(() => {
      ignore(gather(t, 0, @tensor.Tensor::from_data([4294967296.0], [1])))
    }),
    "IndexOutOfBounds: gather index 4294967296 outside [0, 3) on axis 0",
  )
  // `2^31` 饱和成 `-2147483648`（负），旧写法靠「负数被拒」才碰巧拦住。
  assert_eq(
    ops_guard_message(() => {
      ignore(gather(t, 0, @tensor.Tensor::from_data([2147483648.0], [1])))
    }),
    "IndexOutOfBounds: gather index 2147483648 outside [0, 3) on axis 0",
  )
  // 超出 Int32 的负索引。
  assert_eq(
    ops_guard_message(() => {
      ignore(gather(t, 0, @tensor.Tensor::from_data([-10000000000.0], [1])))
    }),
    "IndexOutOfBounds: gather index -10000000000 outside [0, 3) on axis 0",
  )
  // `inf`：`floor` 是它自己，整数性检查放行，必须由范围检查拦住。
  assert_eq(
    ops_guard_message(() => {
      ignore(gather(t, 0, @tensor.Tensor::from_data([1.0 / 0.0], [1])))
    }),
    "IndexOutOfBounds: gather index Infinity outside [0, 3) on axis 0",
  )
  // 刚好越界一位，以及它的负数版本，仍然是范围问题。
  assert_eq(
    ops_guard_message(() => {
      ignore(gather(t, 0, @tensor.Tensor::from_data([3.0], [1])))
    }),
    "IndexOutOfBounds: gather index 3 outside [0, 3) on axis 0",
  )
  assert_eq(
    ops_guard_message(() => {
      ignore(gather(t, 0, @tensor.Tensor::from_data([-1.0], [1])))
    }),
    "IndexOutOfBounds: gather index -1 outside [0, 3) on axis 0",
  )
  // 非整数走的是另一条判据，不能和范围混为一谈。
  assert_eq(
    ops_guard_message(() => {
      ignore(gather(t, 0, @tensor.Tensor::from_data([1.5], [1])))
    }),
    "InvalidArgument: gather index 1.5 is not an integer",
  )
  assert_eq(
    ops_guard_message(() => {
      ignore(gather(t, 0, @tensor.Tensor::from_data([0.0 / 0.0], [1])))
    }),
    "InvalidArgument: gather index NaN is not an integer",
  )
  // 对照：范围内的索引照常读值。范围判据收窄了，合法路径不能跟着变。
  let y = gather(t, 0, @tensor.Tensor::from_data([2.0], [1]))
  assert_eq(y.data[0], 2.0)
}

///|
/// 同一处判据在 `embedding_gather` 上的镜像。
///
/// 两张表各写一遍同样的范围检查，是这一族里最容易分叉的地方：`gather` 取了
/// `limit`，`embedding_gather` 取的是 `rows`，名字不同、义务相同。
test "s167 embedding_gather judges index range before the cast" {
  let table = @tensor.Tensor::from_data([0.0, 1.0, 2.0, 3.0], [2, 2])
  assert_eq(
    ops_guard_message(() => {
      ignore(
        embedding_gather(table, @tensor.Tensor::from_data([4294967296.0], [1])),
      )
    }),
    "IndexOutOfBounds: embedding index 4294967296 outside [0, 2)",
  )
  assert_eq(
    ops_guard_message(() => {
      ignore(
        embedding_gather(
          table,
          @tensor.Tensor::from_data([-10000000000.0], [1]),
        ),
      )
    }),
    "IndexOutOfBounds: embedding index -10000000000 outside [0, 2)",
  )
  assert_eq(
    ops_guard_message(() => {
      ignore(
        embedding_gather(table, @tensor.Tensor::from_data([1.0 / 0.0], [1])),
      )
    }),
    "IndexOutOfBounds: embedding index Infinity outside [0, 2)",
  )
  // 合法路径不变：第 1 行照常读出来。
  let y = embedding_gather(table, @tensor.Tensor::from_data([1.0], [1]))
  assert_eq(y.data, [2.0, 3.0])
}

///|
/// S238: `format_bytes` 的两格 —— 除数是 `1024 * 1024` 而不是 `1024`，且
/// `mib >= 1.0` 的等号那一侧就是「1 MiB」这一格。
///
/// `sysinfo/sysinfo.mbt`
///
/// ```text
/// :33  let mib = bytes.to_double() / (1024.0 * 1024.0)
/// :34  if mib >= 1.0
/// ```
///
/// 这个文件此前**没有任何用例**（`sysinfo` 只支持 native，测试也就没人写），
/// 于是两个变异都活了下来：`:33` 的 `*` 改成 `/`（除数变成 1，字节数直接当 MiB），
/// `:34` 的 `>=` 改成 `>`（恰好 1 MiB 掉进 KiB 分支，输出 `1024 KiB`）。
///
/// 判据只能是闭式字符串：`format_bytes` 的**全部输出**就是它的契约，
/// 输出给的是给人看的数字与单位，单位错了就是错。

///|
test "one mebibyte is one MiB, and one byte less is still KiB" {
  // 恰好 1 MiB 落在 `>= 1.0` 的等号上；`>` 会把它推进 KiB 分支。
  assert_eq(format_bytes(1048576), "1 MiB")
  // 比 1 MiB 少一个字节：仍是 KiB 分支，且四舍五入到 1024.0 KiB。
  assert_eq(format_bytes(1048575), "1024 KiB")
  // 倍数的 MiB 与带小数的 KiB。
  assert_eq(format_bytes(5 * 1048576), "5 MiB")
  assert_eq(format_bytes(1536), "1.5 KiB")
  assert_eq(format_bytes(0), "0 KiB")
  // 负数是「查不到」，不是零。
  assert_eq(format_bytes(-1), "n/a")
}

///|
/// S237: `einsum` 的标签集合边界与「尺寸为 0 的标签」。
///
/// `ir/einsum.mbt`
///
/// ```text
/// :39   (code >= 65 && code <= 90) || (code >= 97 && code <= 122)   // A-Z / a-z
/// :193  if dims[code] >= 0        // 第一个操作数里这个标签已经绑过
/// :212  if seen >= 0 && label_in(b_labels, code, j)                 // 第二个操作数里又重复
/// ```
///
/// 既有用例（`ir/einsum_refusals_sprint186_wbtest.mbt`）的 spec 全用小写字母、
/// 维度全是 2/3。于是两格没人构造过：
///
/// 1. **字母表的端点** —— `'A'`（65）、`'Z'`（90）、`'a'`（97）、`'z'`（122）。
///    `:39` 的 `>=` 改成 `>` 之后 `'A'` 从「字母」变成「非字母」，spec 直接被拒。
/// 2. **维度为 0 的标签** —— `dims` 的初值是 `-1`，而一个尺寸为 0 的标签写进去就是 `0`；
///    `:193` / `:212` 的 `>= 0` 改成 `> 0` 之后，「已经绑过」被判成「没绑过」，
///    对角形（同一操作数里重复标签）于是被放过。这是「边界不是越界，是那一格」的
///    又一次出现：`-1` 是未绑定哨兵，`0` 是合法维度，两者只差一格。

///|
fn s237_err(f : () -> Unit raise @core.TorchError) -> String {
  try {
    f()
    "no error"
  } catch {
    @core.InvalidArgument(m) => "InvalidArgument: " + m
    @core.ShapeMismatch(m) => "ShapeMismatch: " + m
    _ => "other error"
  }
}

///|
test "the ends of the letter table are labels: A, Z, a, z" {
  // 'A' 与 'Z' 是两个端点；'I' 'J' 'K' 在中间，从来测不出边界。
  let upper = einsum_attrs("AZ,ZA->AZ")
  assert_eq(einsum_spec(upper), "AZ,ZA->AZ")
  let shape = einsum_infer_shape(upper, [2, 3], [3, 2])
  assert_eq(shape[0], 2)
  assert_eq(shape[1], 3)
  // 小写端的两个端点同样要是字母。
  let lower = einsum_attrs("az,za->az")
  assert_eq(einsum_spec(lower), "az,za->az")
  let shape2 = einsum_infer_shape(lower, [4, 5], [5, 4])
  assert_eq(shape2[0], 4)
  assert_eq(shape2[1], 5)
  // 对照：真正的非字母仍然被拒，否则上面两条只是在压「什么都收」。
  assert_eq(
    s237_err(() => ignore(einsum_attrs("a_,_a->a"))),
    "InvalidArgument: einsum spec a_,_a->a holds a non-letter label",
  )
}

///|
test "a label whose dimension is zero is still a bound label" {
  // 第一个操作数里重复、且维度是 0：`dims[code]` 从 `-1` 变成 `0`。
  assert_eq(
    s237_err(() => {
      ignore(einsum_infer_shape(einsum_attrs("ii,j->j"), [0, 0], [3]))
    }),
    "InvalidArgument: einsum operand repeats a label; diagonal form is not supported",
  )
  // 第二个操作数里重复、且第一个操作数把它绑成 0：`seen` 就是 0。
  assert_eq(
    s237_err(() => {
      ignore(einsum_infer_shape(einsum_attrs("ij,jj->i"), [2, 0], [0, 0]))
    }),
    "InvalidArgument: einsum operand repeats a label; diagonal form is not supported",
  )
  // 对照：零维标签的**合法**收缩不能被连坐。a=[2,0]、b=[0,3] -> [2,3]。
  let ok = einsum_infer_shape(einsum_attrs("ij,jk->ik"), [2, 0], [0, 3])
  assert_eq(ok[0], 2)
  assert_eq(ok[1], 3)
}

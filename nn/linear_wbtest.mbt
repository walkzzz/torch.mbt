///|
test "a biasless linear is a pure matmul" {
  let lin = Linear::new(3, 2, bias=false, seed=21)
  let m : &Module = lin
  // One learned tensor: a bias tensor here would be allocated and ignored.
  assert_eq(m.parameters().length(), 1)
  let mut has_bias = true
  match lin.bias_tensor() {
    None => has_bias = false
    Some(_) => ()
  }
  assert_true(!has_bias)
  assert_eq(lin.weight().shape, [2, 3])
  let y = lin.apply(@tensor.randn([4, 3], seed=22))
  assert_eq(y.shape, [4, 2])
}

///|
test "a linear rejects a mismatched last dimension and says which" {
  let lin = Linear::new(3, 2, seed=23)
  let mut kind_is_shape = false
  let mut message = ""
  // The error must name the expected width and the shape actually given, so a
  // shape bug can be traced without stepping through matmul.
  ignore(lin.apply(@tensor.randn([4, 5], seed=24))) catch {
    @core.ShapeMismatch(m) => {
      kind_is_shape = true
      message = m
    }
    _ => ()
  }
  assert_true(kind_is_shape)
  assert_true(message == "Linear expects last dim 3, got [4, 5]")
}

///|
test "a linear keeps every leading dimension" {
  // Flattening to [-1, in] is only safe if the leading dims are put back.
  let lin = Linear::new(3, 2, seed=25)
  let y = lin.apply(@tensor.randn([2, 5, 3], seed=26))
  assert_eq(y.shape, [2, 5, 2])
}

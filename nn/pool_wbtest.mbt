///|
test "max pooling refuses a kernel it cannot place" {
  let mut kernel_message = ""
  let mut kernel_kind = false
  ignore(MaxPool2d::new(0)) catch {
    @core.InvalidArgument(m) => {
      kernel_kind = true
      kernel_message = m
    }
    _ => ()
  }
  assert_true(kernel_kind)
  assert_true(kernel_message == "MaxPool2d kernel must be positive")
  // A negative stride is a silent crop instead of a walk; refuse it too.
  let mut stride_message = ""
  ignore(MaxPool2d::new(2, stride=-1)) catch {
    @core.InvalidArgument(m) => stride_message = m
    _ => ()
  }
  assert_true(stride_message == "MaxPool2d stride must be non-negative")
}

///|
test "average pooling applies the same two refusals" {
  let mut kernel_message = ""
  ignore(AvgPool2d::new(-2)) catch {
    @core.InvalidArgument(m) => kernel_message = m
    _ => ()
  }
  assert_true(kernel_message == "AvgPool2d kernel must be positive")
  let mut stride_message = ""
  ignore(AvgPool2d::new(2, stride=-3)) catch {
    @core.InvalidArgument(m) => stride_message = m
    _ => ()
  }
  assert_true(stride_message == "AvgPool2d stride must be non-negative")
}

///|
test "pooling owns no weights and defaults its stride to the kernel" {
  let max = MaxPool2d::new(2)
  let avg = AvgPool2d::new(2)
  let mm : &Module = max
  let am : &Module = avg
  assert_eq(mm.parameters().length(), 0)
  assert_eq(am.parameters().length(), 0)
  // stride 0 means "same as kernel", and the name has to resolve it for the
  // reader rather than print the sentinel.
  assert_true(mm.name() == "MaxPool2d(k=2, s=2)")
  assert_true(am.name() == "AvgPool2d(k=2, s=2)")
  let explicit = MaxPool2d::new(3, stride=1)
  let em : &Module = explicit
  assert_true(em.name() == "MaxPool2d(k=3, s=1)")
}

///|
test "pooling halves a four by four field and ignores the training flag" {
  let x = @tensor.randn([1, 1, 4, 4], seed=31)
  let max = MaxPool2d::new(2)
  let avg = AvgPool2d::new(2)
  assert_eq(max.apply(x).shape, [1, 1, 2, 2])
  assert_eq(avg.apply(x).shape, [1, 1, 2, 2])
  // Neither layer keeps state, so the flag must not move the output.
  let mm : &Module = max
  let am : &Module = avg
  let max_before = max.apply(x)
  let avg_before = avg.apply(x)
  mm.set_training(false)
  am.set_training(false)
  assert_true(max.apply(x).allclose(max_before))
  assert_true(avg.apply(x).allclose(avg_before))
  // Max pooling picks the largest of each window; the average can never be
  // larger, which is the one ordering fact these two layers must satisfy.
  let total_max = @ops.sum(max_before).data[0]
  let total_avg = @ops.sum(avg_before).data[0]
  assert_true(total_max >= total_avg)
}

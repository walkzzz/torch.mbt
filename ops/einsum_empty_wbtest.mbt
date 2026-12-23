///|
/// `einsum` resolves every output label's size by looking it up in the operands,
/// and used `0` as the "absent" sentinel. A zero-sized label therefore read as
/// missing: `einsum("ij,jk->ik", [0, 3], [3, 4])` complained that output label
/// `i` was "not in any operand" even though it plainly was. The distinction is
/// now carried explicitly, so an empty contraction produces an empty result and
/// the orphan-label error keeps its own meaning.
fn einsum_text(f : () -> @tensor.Tensor raise @core.TorchError) -> String {
  try {
    let t = f()
    "ok shape=\{@core.shape_to_str(t.shape)} numel=\{t.numel()}"
  } catch {
    e => "err \{e.to_str()}"
  }
}

///|
test "a zero-sized contraction produces an empty result" {
  assert_eq(
    einsum_text(() => {
      einsum("ij,jk->ik", @tensor.zeros([0, 3]), @tensor.zeros([3, 4]))
    }),
    "ok shape=[0, 4] numel=0",
  )
  assert_eq(
    einsum_text(() => {
      einsum("ij,jk->ik", @tensor.zeros([2, 3]), @tensor.zeros([3, 0]))
    }),
    "ok shape=[2, 0] numel=0",
  )
  // Zero in the *contracted* axis is the sum over nothing, which is the
  // additive identity: the free axes survive and every entry is 0. That is the
  // same rule `sum` follows on an empty tensor, and what PyTorch returns.
  let contracted = einsum(
    "ij,jk->ik",
    @tensor.zeros([2, 0]),
    @tensor.zeros([0, 4]),
  )
  assert_eq(@core.shape_to_str(contracted.shape), "[2, 4]")
  for v in contracted.data {
    assert_eq(v, 0.0)
  }
}

///|
/// The orphan check has to keep reporting a label that is genuinely absent, which
/// is the regression a sentinel change is most likely to introduce.
test "a label that appears in no operand is still reported" {
  assert_eq(
    einsum_text(() => {
      einsum("ij,jk->iz", @tensor.zeros([2, 3]), @tensor.zeros([3, 4]))
    }),
    "err InvalidArgument: einsum output label 'z' is not in any operand",
  )
}

///|
/// Sprint 193: `Dropout::new` built its stream with `@random.Rand::chacha8()` and
/// no seed. `chacha8()` starts every instance at the same point, and the struct's
/// own comment explains why the stream is a field rather than a local -- but it
/// only covered "per forward pass", not "per layer". Two `Dropout(0.5)` layers
/// built the same way therefore dropped *exactly* the same positions: a net with
/// two dropout layers had one dropout layer, applied twice, with the variance of
/// neither. Independence is the whole point of the regulariser.
///
/// `new` now takes `seed~ : Int32 = -1` on the same convention as `Linear::new`:
/// negative derives a fresh stream per instance (independent layers), non-negative
/// reproduces a given mask sequence (rebuildable model). The derived key lives in
/// the negative half so it can never collide with a caller's explicit seed.
fn s193_equal(a : Array[Double], b : Array[Double]) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i in 0..<a.length() {
    if a[i] != b[i] {
      return false
    }
  }
  true
}

///|
test "two dropout layers built the same way must not share a mask" {
  let x = @tensor.ones([64], requires_grad=false)
  let first = Dropout::new(0.5)
  let second = Dropout::new(0.5)
  let a = first.apply(x)
  let b = second.apply(x)
  assert_false(
    s193_equal(a.data, b.data),
    msg="two Dropout(0.5) layers dropped the same 32 positions",
  )
}

///|
/// Ten layers, not two: a single pair could differ by luck. Every layer must have
/// its own stream, so the masks must form ten distinct rows.
test "ten layers draw ten distinct masks" {
  let x = @tensor.ones([32], requires_grad=false)
  let masks : Array[Array[Double]] = []
  for _ in 0..<10 {
    masks.push(Dropout::new(0.5).apply(x).data)
  }
  for i in 0..<masks.length() {
    for j in 0..<masks.length() {
      if i != j {
        assert_false(
          s193_equal(masks[i], masks[j]),
          msg="layers \{i} and \{j} drew the same mask",
        )
      }
    }
  }
}

///|
/// The other half of the convention: an explicit seed reproduces. Two layers built
/// with `seed=3` must agree mask for mask, otherwise "seeded" would only mean
/// "deterministic per instance" and a rebuilt model could not match a saved one.
test "an explicit seed reproduces the mask sequence" {
  let x = @tensor.ones([64], requires_grad=false)
  let a = Dropout::new(0.5, seed=3).apply(x)
  let b = Dropout::new(0.5, seed=3).apply(x)
  assert_true(s193_equal(a.data, b.data), msg="seed=3 did not reproduce")
  // And two different seeds separate.
  let c = Dropout::new(0.5, seed=4).apply(x)
  assert_false(s193_equal(a.data, c.data), msg="seed=3 and seed=4 collided")
}

///|
/// A stateful layer advances: the second forward pass of one layer must not repeat
/// the first, which was already true before S193 and would be lost if the fix had
/// re-seeded per call instead of per instance.
test "one layer advances between calls" {
  let x = @tensor.ones([64], requires_grad=false)
  let layer = Dropout::new(0.5)
  let a = layer.apply(x)
  let b = layer.apply(x)
  assert_false(s193_equal(a.data, b.data), msg="a layer repeated its mask")
}

///|
/// `p = 0` is the identity and `p` outside `[0, 1)` is still rejected -- the new
/// parameter must not have opened a hole in the existing guard.
test "the probability guard still holds" {
  let x = @tensor.ones([8], requires_grad=false)
  assert_true(s193_equal(Dropout::new(0.0).apply(x).data, x.data))
  let nan = 0.0 / 0.0
  let bad = try {
    ignore(Dropout::new(nan))
    "accepted"
  } catch {
    e => e.to_str()
  }
  assert_true(
    bad.contains("dropout probability must be in [0, 1)"),
    msg="NaN was accepted: \{bad}",
  )
}

///|
fn seen_all_once(indices : Array[Int32], n : Int32) -> Bool {
  let seen : Array[Bool] = []
  for _ in 0..<n {
    seen.push(false)
  }
  for i in indices {
    if i < 0 || i >= n || seen[i] {
      return false
    }
    seen[i] = true
  }
  true
}

///|
test "shuffled indices are a permutation" {
  let order = shuffled_indices(20, seed=7)
  assert_eq(order.length(), 20)
  assert_true(seen_all_once(order, 20))
  let identity = shuffled_indices(20, seed=0)
  assert_true(seen_all_once(identity, 20))
  // Fisher-Yates has to move something; 20! is far too large for the identity
  // to come back by accident on two independent seeds.
  let moved = shuffled_indices(20, seed=7)
  assert_true(moved != identity)
}

///|
test "shuffling is reproducible per seed" {
  assert_eq(shuffled_indices(16, seed=11), shuffled_indices(16, seed=11))
  assert_true(shuffled_indices(16, seed=11) != shuffled_indices(16, seed=12))
}

///|
test "epoch batches cover every sample exactly once" {
  let batches = epoch_batches(10, batch_size=4, seed=3)
  let flat : Array[Int32] = []
  for batch in batches {
    for i in batch {
      flat.push(i)
    }
  }
  assert_eq(flat.length(), 10)
  assert_true(seen_all_once(flat, 10))
}

///|
test "epoch batch sizes and drop_last" {
  let kept = epoch_batches(10, batch_size=4, seed=3)
  assert_eq(kept.length(), 3)
  assert_eq(kept[0].length(), 4)
  assert_eq(kept[1].length(), 4)
  assert_eq(kept[2].length(), 2)
  let dropped = epoch_batches(10, batch_size=4, seed=3, drop_last=true)
  assert_eq(dropped.length(), 2)
  assert_eq(dropped[0].length(), 4)
  assert_eq(dropped[1].length(), 4)
}

///|
test "exact division leaves no short tail" {
  let batches = epoch_batches(12, batch_size=4, seed=5, drop_last=true)
  assert_eq(batches.length(), 3)
  for batch in batches {
    assert_eq(batch.length(), 4)
  }
}

///|
test "batches_per_epoch agrees with the produced batches" {
  for n in [0, 1, 5, 10, 12] {
    for bs in [1, 3, 4, 5, 12] {
      let full = epoch_batches(n, batch_size=bs, seed=9)
      assert_eq(batches_per_epoch(n, batch_size=bs), full.length())
      let trimmed = epoch_batches(n, batch_size=bs, seed=9, drop_last=true)
      assert_eq(
        batches_per_epoch(n, batch_size=bs, drop_last=true),
        trimmed.length(),
      )
    }
  }
}

///|
test "batching rejects degenerate arguments" {
  let mut bad_batch = false
  ignore(epoch_batches(10, batch_size=0)) catch {
    _ => bad_batch = true
  }
  assert_true(bad_batch)
  let mut bad_n = false
  ignore(shuffled_indices(-1)) catch {
    _ => bad_n = true
  }
  assert_true(bad_n)
  let mut bad_count = false
  ignore(batches_per_epoch(10, batch_size=0)) catch {
    _ => bad_count = true
  }
  assert_true(bad_count)
}

///|
test "empty epoch yields no batches" {
  assert_eq(epoch_batches(0, batch_size=4).length(), 0)
  assert_eq(batches_per_epoch(0, batch_size=4), 0)
}

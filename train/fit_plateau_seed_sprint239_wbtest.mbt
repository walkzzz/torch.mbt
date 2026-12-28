///|
/// S239: `fit_plateau_accum` 的 `seed` 是 `base + 轮次`
/// （`train/fit_plateau_accum.mbt:61`）。
///
/// ```text
/// seed=base + index
/// ```
///
/// `+` 改成 `-` 之后存活：既有两条用例都不传 `seed`，`seed? : Int32` 的分支
/// 整个没被执行过，于是 `base + index` 与 `base - index` 对它们完全一样 ——
/// 与 S233 记录的是同一族「合成出来的量没有观察者」。
///
/// 这一轮换了观察方式：不再要求「看进 shuffle 内部」，而是**把驱动拆开重跑**。
/// 第 `i` 轮的 seed 若是 `base + i`，那么 `fit_plateau_accum` 报出的第 `i` 轮
/// loss 必须等于用 `train_epoch_accum(seed=base + i, epoch=i)` 单独跑出来的 loss。
/// 这条等式不看内部，只看输出，却把「加还是减」钉死在一格上。

///|
test "the per-epoch seed of the plateau driver is base + epoch" {
  let (inputs, targets) = accum_dataset()
  let driven = accum_model(31)
  let manual = accum_model(31)
  let d : &@nn.Module = driven
  let m : &@nn.Module = manual
  let d_opt : &@optim.Optimizer = @optim.SGD::new(d.parameters(), 0.3)
  let m_opt : &@optim.Optimizer = @optim.SGD::new(m.parameters(), 0.3)
  // patience 放到 5：三轮里不会触发降速，手动循环的学习率才能恒为 base_rate。
  let r = fit_plateau_accum(
    d,
    d_opt,
    inputs,
    targets,
    epochs=3,
    base_rate=0.3,
    micro_batch=5,
    batch_size=5,
    patience=5,
    seed=31,
  )
  assert_eq(r.reductions(), 0)
  assert_eq(r.epochs_run(), 3)
  // 同种子同数据：两个模型从同一组参数出发，逐轮复现。
  for index in 0..<3 {
    let rep = train_epoch_accum(
      m,
      m_opt,
      inputs,
      targets,
      batch_size=5,
      micro_batch=5,
      seed=31 + index,
      epoch=index,
    )
    assert_eq(
      rep.loss(),
      r.history().loss_at(index),
      msg="epoch \{index}: driven \{r.history().loss_at(index)}, manual \{rep.loss()}",
    )
  }
  // 两侧都到位：驱动用完的模型参数必须和手动循环的一致。
  assert_true(
    accum_param_gap(d.parameters(), m.parameters()) == 0.0,
    msg="the driven and manual models diverged",
  )
}

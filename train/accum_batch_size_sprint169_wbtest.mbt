///|
/// 临时探针（S169 选题，定稿前删）。
test "probe accum batch_size guard" {
  let (inputs, targets) = accum_dataset()
  let model = accum_model(7)
  let opt : &@optim.Optimizer = @optim.SGD::new(
    @nn.Module::parameters(model),
    0.1,
  )
  let probe = fn(bs : Int32, mb : Int32) -> String {
    try {
      ignore(
        train_epoch_accum(
          model,
          opt,
          inputs,
          targets,
          batch_size=bs,
          micro_batch=mb,
        ),
      )
      "<accepted>"
    } catch {
      e => e.to_str()
    }
  }
  println("batch_size=0  micro=8  -> \{probe(0, 8)}")
  println("batch_size=-5 micro=8  -> \{probe(-5, 8)}")
  println("batch_size=0  micro=0  -> \{probe(0, 0)}")
  println("batch_size=4  micro=8  -> \{probe(4, 8)}")
  println("batch_size=4  micro=2  -> \{probe(4, 2)}")
}

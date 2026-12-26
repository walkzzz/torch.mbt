///|
/// S166：`model_from_json_string` 的拒绝面。
///
/// `moon coverage analyze` 把这几个分支标成未覆盖：解析失败、顶层不是对象、
/// 没有 format 标签、格式标签不匹配、没有 graph。**未被执行的判据等于没有判据**——
/// 它可能拒得对，也可能因为一个 `match` 的兜底分支写错而静默接受半截文档。
///
/// 所以这里把每一类坏文档都真喂一遍，断言它**抛 `IoError` 且消息点明原因**：
/// 不允许「抛了但说得含糊」，更不允许「不抛」。
test "s166 model loader rejects every malformed document shape" {
  let rejects = fn(text : String, expect : String) -> Unit raise {
    let msg = try {
      model_from_json_string(text) |> ignore
      "<accepted>"
    } catch {
      @core.IoError(m) => m
      @core.InvalidArgument(m) => "<InvalidArgument>" + m
      @core.ShapeMismatch(m) => "<ShapeMismatch>" + m
      _ => "<other>"
    }
    if not(msg.contains(expect)) {
      fail("expected an error containing \{expect}, got \{msg}")
    }
  }
  // 1. 根本不是 JSON。
  rejects("{not json", "invalid model json")
  // 2. 合法 JSON，但不是对象。
  rejects("[]", "must be a json object")
  rejects("42", "must be a json object")
  // 3. 对象但没有 format 标签，或者标签不是字符串。
  rejects("{}", "no format tag")
  rejects("{\"format\": 1}", "no format tag")
  // 4. 标签不是本版本认的格式——这条最要紧：认错的格式会读进结构不同的文档。
  rejects("{\"format\": \"mtorch-model/2\"}", "is not")
  // 5. 格式对，但没有 graph。
  rejects("{\"format\": \"mtorch-model/1\"}", "no graph")
  // 6. 对照：格式标签必须是字符串，`"mtorch-model/1"` 这个字面量本身被认。
  let accepted_tag_ok = try {
    model_from_json_string(
      "{\"format\": \"mtorch-model/1\", \"graph\": {}, \"weights\": []}",
    )
    |> ignore
    // graph 是空对象，能在这一步通过说明格式判定确实认了这个标签。
    true
  } catch {
    @core.IoError(m) => not(m.contains("is not") || m.contains("no graph"))
    _ => false
  }
  assert_true(accepted_tag_ok)
}

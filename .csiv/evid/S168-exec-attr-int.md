# S168 证据：图属性的整数转换也不该走过饱和器

## 线索来源

S167 在 `ops/gather.mbt` 修了「先 `to_int` 再判范围」的错，收尾时在 deferred 里记了一条：

> `ir/exec.mbt` 有二十余处 `attr(n.attrs, i, d).to_int()`，把图属性（`Double`）转成 `Int32`
> 交给 ops；`ir/serialize.mbt::ints_of` 在读图时判过整数性与范围，但 `exec` 自己的转换没有
> 第二道判据——属性由程序直接构造（不经 JSON）时同一条饱和路径还在。

## 为什么第一道判据不算数

`ints_of` 只在 `graph_from_json` 里跑。程序代码直接 `add_node` 造图不经过它：

```moonbit
let g = Graph::new(1)
ignore(g.add_node(Softmax, [0], [3], attrs=[10000000000.0]))
execute(g, [x])
```

原来会走到 `resolve_dim`，用户看到：

```
InvalidArgument: dimension 2147483647 out of range for rank 1
```

`2147483647` 是 `10000000000.0` 饱和后的值。**判据拒得对，理由错，消息里的数字用户从未写过。**
这与 S167 在 `gather` 修的是同一件事，只是那条路径已经修了、这条还漏着。

## 覆盖面

`ir/exec.mbt` 两类通道：

**属性通道**（20 处 `.to_int()`）：softmax dim、mean_dim/sum_dim dim、reshape target、
transpose dim0/dim1、conv2d stride/padding、max_pool2d kernel/stride、
avg_pool2d kernel/stride、narrow dim/start/length、stack dim、concat dim、pad widths、
permute dims、topk k、topk index k、gather dim。

**数据通道**（1 处）：`int_values` 处理 `take_rows` 的索引张量——它们存在 `Tensor.data`
里，也是 `Double`。

## 修复

```moonbit
fn int_attr_value(v : Double, what : String) -> Int32 raise @core.TorchError {
  if v != v.floor() {
    raise @core.InvalidArgument("\{what} must be an integer, got \{v}")
  }
  if v < -2147483648.0 || v > 2147483647.0 {
    raise @core.InvalidArgument("\{what} \{v} is outside the Int32 range")
  }
  v.to_int()
}

fn attr_int(attrs, index, fallback, what) -> Int32 raise @core.TorchError {
  int_attr_value(attr(attrs, index, fallback), what)
}
```

两类消息各自点名：`softmax dim 10000000000 is outside the Int32 range`、
`transpose dim0 must be an integer, got 0.5`。二十余处调用点全部换过来，
`what` 逐个按上下文取（`conv2d stride` / `max_pool2d kernel` / `narrow length` /
`topk index k` / `pad width` …），这样报错时能直接定位是哪个属性。

`int_values` 里那份范围判据与整数判据并排，消息回引 `v` 而不是下游看到的饱和值。

`inf` 在两个通道里都由范围判据落网：它的 `floor` 是它自己，整数检查放行。

## 测试

`ir/exec_attr_int_sprint168_wbtest.mbt` 2 条：

- 属性通道：softmax dim `1e10` / `1.5` / `inf` / `NaN`；conv2d stride `1e10`（走三操作数
  节点）；transpose dim0 `0.5`（多属性时点名第一个坏的那个）；reshape target `1e10`；
  合法 softmax 输出和为 1。
- 数据通道：`take_rows` 索引 `2^32` 报 `take_rows index 4294967296 is outside the Int32 range`；
  合法索引照常取行。

## 踩坑

`Conv2d` 的 `arity()` 是 3（input / weight / bias），测试里只传一个输入会先撞
`graph expects 3 inputs, got 1`，看不到属性判据。

## 门禁与发布

- `moon test --target all` 1257/1257（新增 2 条）
- `docs/errors.md` 新增两行，`check_errors --since=HEAD` 首次红、登记后 rc=0
- `quality_gate -QualityOnly` 29/29
- `check_release_tags` `ok: true`
- `moon publish` `Server status: 200 OK`，tag `v0.1.324`，next 0.1.325

///|
/// Graph persistence.
///
/// A graph is the part of a model that is worth shipping separately from the
/// weights: it is small, it is hand-editable, and it is the only thing a
/// deployment target has to agree on. Keeping it in a tagged document means a
/// trained model can be exported once and re-executed by a reader that never saw
/// the code that built it.
///
/// The load path re-runs shape inference against the shapes recorded in the
/// document. A file whose declared shapes disagree with what the operators imply
/// is a corrupt file — typically hand-edited or written by an older operator
/// definition — and silently executing it would produce garbage of the right
/// length instead of an error.
/// The document version this writer produces. Version 2 adds an optional `text`
/// field per node, which is where a symbolic operator parameter belongs;
/// version-1 documents are still accepted on the read path.
let graph_format : String = "mtorch-graph/2"

///|
/// Versions this reader accepts. Rejecting anything else keeps a future format
/// from being half-understood: a reader that guesses at unknown fields is how
/// silently wrong numbers get shipped.
let graph_formats : Array[String] = ["mtorch-graph/2", "mtorch-graph/1"]

///|
/// Parses the stable operator spelling used in the document.
///
/// This is the inverse of `OpKind::to_str` and is kept beside the serialiser so a
/// new operator shows up in both at once.
pub fn OpKind::parse(name : String) -> OpKind raise @core.TorchError {
  match name {
    "add" => Add
    "sub" => Sub
    "mul" => Mul
    "div" => Div
    "neg" => Neg
    "matmul" => MatMul
    "relu" => Relu
    "sigmoid" => Sigmoid
    "tanh" => Tanh
    "softmax" => Softmax
    "reduce_sum" => Sum
    "reduce_max" => Max
    "reduce_min" => Min
    "argmax" => ArgMax
    "reduce_mean" => DimMean
    "reduce_sum_dim" => DimSum
    "reshape" => Reshape
    "transpose" => Transpose
    "conv2d" => Conv2d
    "max_pool2d" => MaxPool2d
    "layer_norm" => LayerNorm
    "batch_norm" => BatchNorm
    "linear" => Linear
    "cross_entropy" => CrossEntropy
    "embedding" => Embedding
    "clamp" => Clamp
    "permute" => Permute
    "narrow" => Narrow
    "stack" => Stack
    "avg_pool2d" => AvgPool2d
    "silu" => Silu
    "concat" => Concat
    "pad" => Pad
    "topk" => TopK
    "select" => Select
    "scaled_dot_product_attention" => Sdpa
    "topk_indices" => TopKIndex
    "einsum" => Einsum
    "gather" => Gather
    "take_rows" => TakeRows
    "exp" => Exp
    "log" => Log
    "abs" => Abs
    "sqrt" => Sqrt
    "masked_fill" => MaskedFill
    "repeat" => Repeat
    "gelu" => Gelu
    "leaky_relu" => LeakyRelu
    "log_softmax" => LogSoftmax
    "tril" => Tril
    "index_add" => IndexAdd
    "index_select" => IndexSelect
    "sort" => Sort
    "argsort" => Argsort
    "equal_mask" => EqualMask
    "less" => Less
    "greater" => Greater
    "less_equal" => LessEqual
    "greater_equal" => GreaterEqual
    "cumsum" => Cumsum
    "one_hot" => OneHot
    other => raise @core.InvalidArgument("unknown op \{other}")
  }
}

///|
fn ints_json(values : Array[Int32]) -> @json.Json {
  let cells : Array[@json.Json] = []
  for v in values {
    cells.push(@json.Json::number(v.to_double()))
  }
  @json.Json::array(cells)
}

///|
fn doubles_json(values : Array[Double]) -> @json.Json {
  let cells : Array[@json.Json] = []
  for v in values {
    cells.push(@json.Json::number(v))
  }
  @json.Json::array(cells)
}

///|
fn shape_matrix_json(shapes : Array[Array[Int32]]) -> @json.Json {
  let rows : Array[@json.Json] = []
  for s in shapes {
    rows.push(ints_json(s))
  }
  @json.Json::array(rows)
}

///|
/// Serialises the graph, refusing to write one whose node shapes contradict its
/// operators. The input shapes travel inside the document so the reader can
/// re-verify without being told what the inputs are.
pub fn Graph::to_json(
  self : Graph,
  input_shapes~ : Array[Array[Int32]],
) -> @json.Json raise @core.TorchError {
  ignore(self.verify(input_shapes))
  let nodes : Array[@json.Json] = []
  for n in self.nodes {
    let obj : Map[String, @json.Json] = Map([])
    obj.set("op", @json.Json::string(n.op.to_str()))
    obj.set("inputs", ints_json(n.inputs))
    obj.set("shape", ints_json(n.shape))
    obj.set("attrs", doubles_json(n.attrs))
    if n.text.length() > 0 {
      obj.set("text", @json.Json::string(n.text))
    }
    nodes.push(@json.Json::object(obj))
  }
  let obj : Map[String, @json.Json] = Map([])
  obj.set("format", @json.Json::string(graph_format))
  obj.set("inputs", shape_matrix_json(input_shapes))
  obj.set("nodes", @json.Json::array(nodes))
  obj.set("outputs", ints_json(self.outputs))
  @json.Json::object(obj)
}

///|
pub fn Graph::to_json_string(
  self : Graph,
  input_shapes~ : Array[Array[Int32]],
) -> String raise @core.TorchError {
  self.to_json(input_shapes~).stringify()
}

///|
fn tagged_object(
  value : @json.Json,
) -> Map[String, @json.Json] raise @core.TorchError {
  let obj = if value is Object(fields) {
    fields
  } else {
    raise @core.IoError("graph document must be a json object")
  }
  let tag = if obj.get("format") is Some(@json.Json::String(s)) {
    s
  } else {
    raise @core.IoError("graph document has no format tag")
  }
  if !graph_formats.contains(tag) {
    raise @core.IoError("graph format \{tag} is not supported")
  }
  obj
}

///|
fn doc_array(
  obj : Map[String, @json.Json],
  key : String,
) -> Array[@json.Json] raise @core.TorchError {
  if obj.get(key) is Some(@json.Json::Array(xs)) {
    xs
  } else {
    raise @core.IoError("graph document has no array field \{key}")
  }
}

///|
fn ints_of(
  items : Array[@json.Json],
  at : String,
) -> Array[Int32] raise @core.TorchError {
  let out : Array[Int32] = []
  for cell in items {
    if cell is Number(n, ..) {
      if n != n.floor() || n > 2147483647.0 || n < -2147483648.0 {
        raise @core.IoError("\{at} holds a non-integer")
      }
      out.push(n.to_int())
    } else {
      raise @core.IoError("\{at} holds a non-number")
    }
  }
  out
}

///|
fn doubles_of(
  items : Array[@json.Json],
  at : String,
) -> Array[Double] raise @core.TorchError {
  let out : Array[Double] = []
  for cell in items {
    if cell is Number(n, ..) {
      out.push(n)
    } else {
      raise @core.IoError("\{at} holds a non-number")
    }
  }
  out
}

///|
/// The graph document's `inputs` array, read as shapes.
///
/// S183: this used to exist twice. `graph_from_json` read it to size the graph, and
/// `model_from_json_string` read it again to check weights against the slots they
/// claim — with its own four `raise` sentences (`model graph input shape is not
/// numeric` and friends). Those four could never fire: the model reader calls
/// `graph_from_json` first (model.mbt:170), so a bad `inputs` array is rejected by
/// *this* copy, under these sentences, before the model copy runs. Two readers, two
/// vocabularies, one of them unreachable — so there is now one reader.
pub fn input_shapes_of(
  value : @json.Json,
) -> Array[Array[Int32]] raise @core.TorchError {
  let obj = tagged_object(value)
  let input_shapes : Array[Array[Int32]] = []
  for row in doc_array(obj, "inputs") {
    if row is Array(cells) {
      input_shapes.push(ints_of(cells, "graph input shape"))
    } else {
      raise @core.IoError("graph inputs must be an array of shapes")
    }
  }
  if input_shapes.length() == 0 {
    raise @core.IoError("graph document has no inputs")
  }
  input_shapes
}

///|
/// Rebuilds a graph from its document and verifies it before returning.
pub fn graph_from_json(value : @json.Json) -> Graph raise @core.TorchError {
  let obj = tagged_object(value)
  let input_shapes = input_shapes_of(value)
  let graph = Graph::new(input_shapes.length().to_int())
  for raw in doc_array(obj, "nodes") {
    let fields = if raw is Object(entries) {
      entries
    } else {
      raise @core.IoError("graph node must be a json object")
    }
    let op_name = if fields.get("op") is Some(@json.Json::String(s)) {
      s
    } else {
      raise @core.IoError("graph node has no op name")
    }
    let op = OpKind::parse(op_name)
    let attrs = match fields.get("attrs") {
      Some(@json.Json::Array(cells)) => doubles_of(cells, "node attrs")
      Some(_) => raise @core.IoError("node attrs must be an array")
      None => []
    }
    let text = match fields.get("text") {
      Some(@json.Json::String(s)) => s
      Some(_) => raise @core.IoError("node text must be a string")
      None => ""
    }
    let shape = match fields.get("shape") {
      Some(@json.Json::Array(cells)) => ints_of(cells, "node shape")
      Some(_) => raise @core.IoError("node shape must be an array")
      None => raise @core.IoError("graph node has no shape")
    }
    let inputs = match fields.get("inputs") {
      Some(@json.Json::Array(cells)) => ints_of(cells, "node inputs")
      Some(_) => raise @core.IoError("node inputs must be an array")
      None => raise @core.IoError("graph node has no inputs")
    }
    ignore(graph.add_node(op, inputs, shape, attrs~, text~))
  }
  let outputs = ints_of(doc_array(obj, "outputs"), "graph outputs")
  graph.set_outputs(outputs)
  ignore(graph.verify(input_shapes))
  graph
}

///|
pub fn graph_from_json_string(text : String) -> Graph raise @core.TorchError {
  let parsed = @json.parse(text) catch {
    e => raise @core.IoError("invalid graph json: \{e.to_string()}")
  }
  graph_from_json(parsed)
}

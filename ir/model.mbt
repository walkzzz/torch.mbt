///|
/// A deployable model: a graph plus the weights that occupy some of its inputs.
///
/// The graph document from `serialize.mbt` deliberately carries no weights, so a
/// runtime that only knows the IR still needs a second file. This bundles the two
/// into one `mtorch-model/1` document, which is what actually ships: the reader
/// needs no knowledge of how the model was built, and `forward` is the only entry
/// point.
///
/// Input slots are split by role. Slots listed in `weight_slots` are filled from
/// the bundle, every other slot is a data input that `forward` takes in
/// ascending slot order. Keeping the split explicit, rather than inferring it
/// from position, is what makes a bundle self-checking: a weight in the wrong
/// slot would otherwise load silently and produce plausible garbage.
let model_format : String = "mtorch-model/1"

///|
pub struct Model {
  graph : Graph
  input_shapes : Array[Array[Int32]]
  weight_slots : Array[Int32]
  weights : Array[@tensor.Tensor]
}

///|
pub fn Model::new(
  graph : Graph,
  input_shapes~ : Array[Array[Int32]],
  weight_slots~ : Array[Int32],
  weights~ : Array[@tensor.Tensor],
) -> Model raise @core.TorchError {
  if weight_slots.length() != weights.length() {
    raise @core.InvalidArgument(
      "model takes \{weight_slots.length()} weight slots but \{weights.length()} weights",
    )
  }
  if input_shapes.length() != graph.input_count() {
    raise @core.InvalidArgument(
      "model graph has \{graph.input_count()} inputs, got \{input_shapes.length()} shapes",
    )
  }
  for i, slot in weight_slots {
    if slot < 0 || slot >= graph.input_count() {
      raise @core.InvalidArgument("weight slot \{slot} is not a graph input")
    }
    for j in 0..<i {
      if weight_slots[j] == slot {
        raise @core.InvalidArgument("weight slot \{slot} is bound twice")
      }
    }
    let shape = weights[i].shape
    let expected = input_shapes[slot]
    if shape.length() != expected.length() {
      raise @core.ShapeMismatch(
        "weight for slot \{slot} has rank \{shape.length()}, input shape is \{@core.shape_to_str(expected)}",
      )
    }
    for d in 0..<shape.length() {
      if shape[d] != expected[d] {
        raise @core.ShapeMismatch(
          "weight for slot \{slot} has shape \{@core.shape_to_str(shape)}, input shape is \{@core.shape_to_str(expected)}",
        )
      }
    }
  }
  ignore(graph.verify(input_shapes))
  { graph, input_shapes, weight_slots, weights, }
}

///|
pub fn Model::graph(self : Model) -> Graph {
  self.graph
}

///|
pub fn Model::weights(self : Model) -> Array[@tensor.Tensor] {
  self.weights
}

///|
pub fn Model::weight_count(self : Model) -> Int32 {
  self.weights.length()
}

///|
/// Number of inputs the caller has to supply to `forward`.
pub fn Model::data_input_count(self : Model) -> Int32 {
  self.graph.input_count() - self.weights.length()
}

///|
/// Runs the bundled graph. `inputs` fills the non-weight slots in ascending slot
/// order.
pub fn Model::forward(
  self : Model,
  inputs : Array[@tensor.Tensor],
) -> Array[@tensor.Tensor] raise @core.TorchError {
  let expected = self.data_input_count()
  if inputs.length() != expected {
    raise @core.InvalidArgument(
      "model takes \{expected} data inputs, got \{inputs.length()}",
    )
  }
  let values : Array[@tensor.Tensor] = []
  let mut taken = 0
  for slot in 0..<self.graph.input_count() {
    let bound = find_slot(self.weight_slots, slot)
    if bound >= 0 {
      values.push(self.weights[bound])
    } else {
      values.push(inputs[taken])
      taken = taken + 1
    }
  }
  execute(self.graph, values)
}

///|
fn find_slot(slots : Array[Int32], slot : Int32) -> Int32 {
  for i, s in slots {
    if s == slot {
      return i
    }
  }
  -1
}

///|
/// Serialises graph, shapes and weights into one document.
pub fn Model::to_json_string(self : Model) -> String raise @core.TorchError {
  let graph_json = self.graph.to_json(input_shapes=self.input_shapes)
  let rows : Array[@json.Json] = []
  for i, slot in self.weight_slots {
    let obj : Map[String, @json.Json] = Map([])
    obj.set("slot", @json.Json::number(slot.to_double()))
    obj.set("tensor", self.weights[i].to_json())
    rows.push(@json.Json::object(obj))
  }
  let obj : Map[String, @json.Json] = Map([])
  obj.set("format", @json.Json::string(model_format))
  obj.set("graph", graph_json)
  obj.set("weights", @json.Json::array(rows))
  @json.Json::object(obj).stringify()
}

///|
/// Loads a bundle and rebuilds the same `Model`, rejecting a document whose
/// weights do not fit the graph it names.
pub fn model_from_json_string(text : String) -> Model raise @core.TorchError {
  let parsed = @json.parse(text) catch {
    e => raise @core.IoError("invalid model json: \{e.to_string()}")
  }
  let obj = if parsed is Object(fields) {
    fields
  } else {
    raise @core.IoError("model document must be a json object")
  }
  let tag = if obj.get("format") is Some(@json.Json::String(s)) {
    s
  } else {
    raise @core.IoError("model document has no format tag")
  }
  if tag != model_format {
    raise @core.IoError("model format \{tag} is not \{model_format}")
  }
  let graph_json = match obj.get("graph") {
    Some(v) => v
    None => raise @core.IoError("model document has no graph")
  }
  let graph = graph_from_json(graph_json)
  let rows = match obj.get("weights") {
    Some(@json.Json::Array(xs)) => xs
    _ => raise @core.IoError("model document has no weights array")
  }
  let slots : Array[Int32] = []
  let weights : Array[@tensor.Tensor] = []
  for row in rows {
    let fields = if row is Object(entries) {
      entries
    } else {
      raise @core.IoError("model weight entry must be a json object")
    }
    // The slot is judged as an integer *before* the conversion, the way
    // `ir/serialize.mbt::ints_of` judges the graph document's integer fields:
    // `to_int` truncates, so `0.5` and `-0.5` would both arrive as slot 0 and a
    // weight could bind to an input this document never names.
    let slot = match fields.get("slot") {
      Some(Number(n, ..)) => {
        if n != n.floor() || n > 2147483647.0 || n < -2147483648.0 {
          raise @core.IoError("model weight entry slot \{n} is not an integer")
        }
        n.to_int()
      }
      _ => raise @core.IoError("model weight entry has no slot")
    }
    let tensor_json = match fields.get("tensor") {
      Some(v) => v
      None => raise @core.IoError("model weight entry has no tensor")
    }
    slots.push(slot)
    weights.push(@tensor.deserialize(tensor_json.stringify()))
  }
  // The graph document carries the input shapes, so the constructor can check
  // every weight against the slot it claims.
  let shapes = match graph_json {
    Object(g) =>
      match g.get("inputs") {
        Some(@json.Json::Array(rows)) => {
          let out : Array[Array[Int32]] = []
          for row in rows {
            match row {
              Array(cells) => {
                let dims : Array[Int32] = []
                for cell in cells {
                  match cell {
                    Number(n, ..) => dims.push(n.to_int())
                    _ =>
                      raise @core.IoError(
                        "model graph input shape is not numeric",
                      )
                  }
                }
                out.push(dims)
              }
              _ =>
                raise @core.IoError("model graph input shape is not an array")
            }
          }
          out
        }
        _ => raise @core.IoError("model graph has no inputs")
      }
    _ => raise @core.IoError("model graph must be a json object")
  }
  Model::new(graph, input_shapes=shapes, weight_slots=slots, weights~)
}

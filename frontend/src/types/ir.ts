// Unified JSON Graph IR -- TypeScript mirror of backend/schemas/ir.py.
// Keep both files in sync. ir.py documents the conventions in full:
// - edges connect leaf nodes across the whole tree, one edge per tensor argument slot;
// - source_ref is a module path ("stage1.body") or "line:<n>" for ops;
// - inputs: one io node per forward argument (ids input, input_1, ...; label = param name);
// - in-place arithmetic is recorded out-of-place; y[i] = v is operator.setitem whose output
//   is the mutated y;
// - params: module/primitive {class, class_path, init, attrs, num_params, call},
//   op {op, call}, output {call}; values in init/call use "$"-tagged objects such as
//   {"$input": "0.1"} (slot filled by the edge whose target_arg is "0.1"), {"$tuple": [...]},
//   {"$slice": [a, b, c]}, {"$py": "torch.float32"}, {"$module": "stem.0"}, {"$repr": "..."}.

export type NodeType = 'primitive' | 'module' | 'op' | 'io'

export interface IRNode {
  id: string
  label: string
  type: NodeType
  params: Record<string, unknown>
  input_shapes: number[][]
  output_shapes: number[][]
  collapsed: boolean
  children: IRNode[]
  source_ref: string | null
}

export interface IREdge {
  id: string
  source: string
  target: string
  /** Index into the source node's output_shapes (e.g. nn.LSTM -> [out, h, c]). */
  source_output: number
  /** Path into the target's call args: "0", "0.1" (inside a list), or a kwarg name. */
  target_arg: string | null
  /** Always source.output_shapes[source_output]. */
  tensor_shape: number[] | null
}

export type DType = 'float32' | 'float16' | 'bfloat16' | 'float64' | 'int64' | 'int32' | 'bool'

/** One forward argument of the traced model (name = forward parameter name). */
export interface GraphInput {
  name: string
  shape: number[]
  dtype: DType
}

export interface GraphIR {
  model_name: string
  inputs: GraphInput[]
  /** Root constructor call, {args, kwargs} with "$"-encoded values. */
  model_init: { args: unknown[]; kwargs: Record<string, unknown> } | null
  nodes: IRNode[]
  edges: IREdge[]
  /** Optional diagnostics: { method, device, depth, warnings }. */
  trace_info?: Record<string, unknown>
}

export interface InputSpec {
  shape: number[]
  dtype: DType
}

export interface CodeToGraphRequest {
  code: string
  class_name: string
  /** One spec per forward argument, in order. */
  inputs: InputSpec[]
  /** Constructor call arguments as Python text, e.g. "num_classes=10". */
  init_args: string
  depth: number
}

/** Body of an HTTP 400 from /api/code-to-graph (under `detail`). */
export interface CodeToGraphErrorDetail {
  stage: 'syntax' | 'load' | 'instantiate' | 'trace' | 'timeout' | 'crash' | 'internal'
  error: string
  traceback: string | null
}

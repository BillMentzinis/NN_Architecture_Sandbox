// Unified JSON Graph IR -- TypeScript mirror of backend/schemas/ir.py.
// Keep both files in sync. See ir.py for the conventions (edges connect leaf
// nodes across the whole tree; source_ref is a module path or "line:<n>").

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
  tensor_shape: number[] | null
}

export interface GraphIR {
  model_name: string
  input_shape: number[]
  nodes: IRNode[]
  edges: IREdge[]
  /** Optional diagnostics: { method, device, depth, warnings }. */
  trace_info?: Record<string, unknown>
}

export interface CodeToGraphRequest {
  code: string
  class_name: string
  input_shape: number[]
  depth: number
}

/** Body of an HTTP 400 from /api/code-to-graph (under `detail`). */
export interface CodeToGraphErrorDetail {
  stage: 'syntax' | 'load' | 'instantiate' | 'trace'
  error: string
  traceback: string | null
}

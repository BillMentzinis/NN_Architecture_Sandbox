import type {
  CodeToGraphErrorDetail,
  CodeToGraphRequest,
  DType,
  GeneratedCode,
  GraphIR,
  InputSpec,
  ValidationReport,
} from '../types/ir'

export class ApiError extends Error {
  readonly detail: CodeToGraphErrorDetail | null

  constructor(message: string, detail: CodeToGraphErrorDetail | null = null) {
    super(message)
    this.detail = detail
  }
}

async function postJson<T>(url: string, payload: unknown): Promise<T> {
  let resp: Response
  try {
    resp = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
  } catch {
    throw new ApiError('Backend not reachable. Is uvicorn running on port 8000?')
  }
  if (resp.ok) return (await resp.json()) as T

  const body = await resp.json().catch(() => null)
  if (resp.status === 400 && body?.detail?.stage) {
    const detail = body.detail as CodeToGraphErrorDetail
    throw new ApiError(`[${detail.stage}] ${detail.error}`, detail)
  }
  if (resp.status === 422 && Array.isArray(body?.detail)) {
    const msgs = body.detail.map(
      (d: { loc?: unknown[]; msg?: string }) => `${(d.loc ?? []).slice(1).join('.')}: ${d.msg}`,
    )
    throw new ApiError(`Invalid request - ${msgs.join('; ')}`)
  }
  throw new ApiError(`Request failed (HTTP ${resp.status})`)
}

export const codeToGraph = (req: CodeToGraphRequest) => postJson<GraphIR>('/api/code-to-graph', req)
export const graphToCode = (graph: GraphIR) => postJson<GeneratedCode>('/api/graph-to-code', graph)
export const validateShapes = (graph: GraphIR) => postJson<ValidationReport>('/api/validate-shapes', graph)

export const DTYPES: readonly DType[] = ['float32', 'float16', 'bfloat16', 'float64', 'int64', 'int32', 'bool']

/**
 * Parse the inputs field: one `shape[:dtype]` per forward argument, separated by ';'.
 * Examples: "1, 3, 32, 32" -> one float32 input; "2, 16 : int64 ; 2, 16 : bool" -> two inputs.
 */
export function parseInputs(text: string): { inputs: InputSpec[] } | { error: string } {
  const parts = text.split(';').map((p) => p.trim())
  if (parts.length > 8) return { error: 'At most 8 inputs are supported.' }
  const inputs: InputSpec[] = []
  for (const [i, part] of parts.entries()) {
    const label = parts.length > 1 ? `Input ${i + 1}` : 'Input'
    const [shapeText, dtypeText, ...rest] = part.split(':').map((p) => p.trim())
    if (rest.length) return { error: `${label}: use "shape : dtype" (one ':').` }
    const dims = shapeText.split(/[\s,]+/).filter(Boolean).map(Number)
    if (dims.length === 0 || dims.length > 8 || !dims.every((d) => Number.isInteger(d) && d > 0)) {
      return { error: `${label}: shape must be 1-8 positive integers, e.g. "1, 3, 32, 32".` }
    }
    const dtype = (dtypeText || 'float32') as DType
    if (!DTYPES.includes(dtype)) return { error: `${label}: dtype must be one of ${DTYPES.join(', ')}.` }
    inputs.push({ shape: dims, dtype })
  }
  return { inputs }
}

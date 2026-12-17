import type { CodeToGraphErrorDetail, CodeToGraphRequest, GraphIR } from '../types/ir'

export class ApiError extends Error {
  readonly detail: CodeToGraphErrorDetail | null

  constructor(message: string, detail: CodeToGraphErrorDetail | null = null) {
    super(message)
    this.detail = detail
  }
}

export async function codeToGraph(req: CodeToGraphRequest): Promise<GraphIR> {
  let resp: Response
  try {
    resp = await fetch('/api/code-to-graph', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    })
  } catch {
    throw new ApiError('Backend not reachable. Is uvicorn running on port 8000?')
  }
  if (resp.ok) return (await resp.json()) as GraphIR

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

/** Parse "1, 3, 32, 32" (commas and/or spaces) into positive integers. */
export function parseShape(text: string): number[] | null {
  const parts = text.split(/[\s,]+/).filter(Boolean)
  if (parts.length === 0 || parts.length > 8) return null
  const dims = parts.map((p) => Number(p))
  return dims.every((d) => Number.isInteger(d) && d > 0) ? dims : null
}

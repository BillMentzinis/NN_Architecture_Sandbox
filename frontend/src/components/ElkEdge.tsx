import { memo } from 'react'
import { BaseEdge, EdgeLabelRenderer, type Edge, type EdgeProps } from '@xyflow/react'
import type { EdgeRoute, XY } from '../lib/graphView'

export interface ElkEdgeData extends Record<string, unknown> {
  route?: EdgeRoute
  text: string
}

export type ElkFlowEdge = Edge<ElkEdgeData, 'elk'>

const CORNER = 6

/** Orthogonal polyline with slightly rounded corners. */
function roundedPath(points: XY[]): string {
  if (points.length < 2) return ''
  let d = `M ${points[0].x} ${points[0].y}`
  for (let i = 1; i < points.length - 1; i++) {
    const [prev, cur, next] = [points[i - 1], points[i], points[i + 1]]
    const r = Math.min(
      CORNER,
      Math.hypot(cur.x - prev.x, cur.y - prev.y) / 2,
      Math.hypot(next.x - cur.x, next.y - cur.y) / 2,
    )
    const inDir = { x: Math.sign(cur.x - prev.x), y: Math.sign(cur.y - prev.y) }
    const outDir = { x: Math.sign(next.x - cur.x), y: Math.sign(next.y - cur.y) }
    d += ` L ${cur.x - inDir.x * r} ${cur.y - inDir.y * r}`
    d += ` Q ${cur.x} ${cur.y} ${cur.x + outDir.x * r} ${cur.y + outDir.y * r}`
  }
  const last = points[points.length - 1]
  return `${d} L ${last.x} ${last.y}`
}

/** Draws the route ELK computed (routes around nodes); falls back to a straight line. */
export const ElkEdge = memo(function ElkEdge(props: EdgeProps<ElkFlowEdge>) {
  const { data, sourceX, sourceY, targetX, targetY, markerEnd, style, selected } = props
  const points = data?.route?.points
  const path =
    points && points.length >= 2 ? roundedPath(points) : `M ${sourceX} ${sourceY} L ${targetX} ${targetY}`
  const label = data?.route?.label
  return (
    <>
      <BaseEdge path={path} markerEnd={markerEnd} style={style} />
      {data?.text && label && (
        <EdgeLabelRenderer>
          <div
            className={`edge-label${selected ? ' selected' : ''}`}
            style={{ transform: `translate(${label.x}px, ${label.y}px)` }}
          >
            {data.text}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  )
})
